// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

//! Scalar sparse linear solvers, including the column-streamed Schur path.

use crate::backend::{
    DenseMatrix, DenseVector, Dynamic, LinearSolverMethod, Matrix, solve, zeros_vector,
};
use crate::options::{LinearSolverOptions, PcgPreconditioner};
use crate::real::Real;
use crate::sparse::additive_schwarz::AdditiveSchwarz;
use crate::sparse::block_jacobi::BlockJacobi;
use crate::sparse::ic::{IncompleteCholesky, symmetric_mul_vec_into};
use crate::sparse::ldlt::SimplicialLdl;
use crate::sparse::matrix::SparseMatrix;
#[cfg(feature = "suitesparse")]
use crate::sparse::suitesparse::CholmodSolver;
use crate::sparse::two_level_schwarz::TwoLevelAdditiveSchwarz;

/// Termination reason for the most recent PCG solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcgTermination {
    /// The relative residual reached the configured tolerance.
    Converged,
    /// The iteration limit was reached before convergence.
    IterationLimit,
    /// PCG could not continue because its state or curvature was invalid.
    Breakdown,
}

/// Sparse linear solver with optional Schur-complement partitioning.
///
/// Mirrors tinyopt's `SparseLinearSolvers`: the reduced block is the **head**
/// of the parameter vector (`0..num_reduced`) and the eliminated block is the
/// sparse tail.
#[derive(Clone, Debug)]
pub struct SparseLinearSolvers<S> {
    options: LinearSolverOptions,
    ldlt: SimplicialLdl<S>,
    /// Lower triangle of the eliminated block, reused across iterations.
    eliminated: SparseMatrix<S>,
    /// Whether the lower triangle is complete, so values can be refreshed
    /// without rebuilding the pattern.
    refresh_ok: bool,
    /// Incomplete-Cholesky preconditioner for PCG.
    ic: IncompleteCholesky<S>,
    block_jacobi: BlockJacobi<S>,
    schur_jacobi: BlockJacobi<S>,
    additive_schwarz: AdditiveSchwarz<S>,
    two_level_additive_schwarz: TwoLevelAdditiveSchwarz<S>,
    pcg_reduced_block_sizes: Vec<usize>,
    pcg_block_sizes: Vec<usize>,
    pcg_r: Vec<S>,
    pcg_z: Vec<S>,
    pcg_p: Vec<S>,
    pcg_ap: Vec<S>,
    last_pcg_termination: Option<PcgTermination>,
    analyzed: bool,
    computed: bool,
    num_reduced: usize,
    #[cfg(feature = "suitesparse")]
    cholmod: Option<CholmodSolver<S>>,
}

impl<S: Real> Default for SparseLinearSolvers<S> {
    fn default() -> Self {
        Self::new(LinearSolverOptions::default())
    }
}

/// Symbolic-analysis cache for sparse solves.
///
/// The optimizer calls `solve_into` on every iteration with the same sparsity
/// pattern: keep the analyzed factorization and only refactor the values.
#[derive(Clone, Debug)]
pub struct SparseSolverCache<S> {
    solver: SparseLinearSolvers<S>,
    pattern: Option<SparsePattern>,
}

#[derive(Clone, Debug)]
struct SparsePattern {
    col_ptrs: Vec<usize>,
    row_indices: Vec<usize>,
    reduced: usize,
    options: LinearSolverOptions,
    block_sizes: Option<Vec<usize>>,
    block_type_sizes: Option<Vec<usize>>,
    block_counts: Option<Vec<usize>>,
}

struct PcgPreconditioners<'a, S: Real> {
    matrix: &'a SparseMatrix<S>,
    ic: &'a IncompleteCholesky<S>,
    block_jacobi: &'a BlockJacobi<S>,
    additive_schwarz: &'a mut AdditiveSchwarz<S>,
    two_level_additive_schwarz: &'a mut TwoLevelAdditiveSchwarz<S>,
}

#[derive(Clone, Copy)]
struct BlockLayout<'a> {
    sizes: Option<&'a [usize]>,
    type_sizes: Option<&'a [usize]>,
    counts: Option<&'a [usize]>,
}

impl<S: Real> Default for SparseSolverCache<S> {
    fn default() -> Self {
        Self {
            solver: SparseLinearSolvers::default(),
            pattern: None,
        }
    }
}

impl<S: Real> SparseSolverCache<S> {
    /// Solve with symbolic reuse when the pattern and options are unchanged.
    pub fn solve_into(
        &mut self,
        h: &SparseMatrix<S>,
        options: &LinearSolverOptions,
        rhs: &[S],
        num_reduced: usize,
        out: &mut [S],
    ) -> bool {
        self.solve_into_with_layout(
            h,
            options,
            rhs,
            num_reduced,
            BlockLayout {
                sizes: None,
                type_sizes: None,
                counts: None,
            },
            out,
        )
    }

    /// Solve with block sizes supplied by a block-sparse Hessian.
    pub fn solve_into_with_block_sizes(
        &mut self,
        h: &SparseMatrix<S>,
        options: &LinearSolverOptions,
        rhs: &[S],
        num_reduced: usize,
        block_sizes: Option<&[usize]>,
        out: &mut [S],
    ) -> bool {
        self.solve_into_with_layout(
            h,
            options,
            rhs,
            num_reduced,
            BlockLayout {
                sizes: block_sizes,
                type_sizes: None,
                counts: None,
            },
            out,
        )
    }

    /// Solve using the block-type sizes and counts of a block-sparse Hessian.
    pub fn solve_into_with_block_layout(
        &mut self,
        h: &SparseMatrix<S>,
        options: &LinearSolverOptions,
        rhs: &[S],
        num_reduced: usize,
        block_layout: (&[usize], &[usize]),
        out: &mut [S],
    ) -> bool {
        self.solve_into_with_layout(
            h,
            options,
            rhs,
            num_reduced,
            BlockLayout {
                sizes: None,
                type_sizes: Some(block_layout.0),
                counts: Some(block_layout.1),
            },
            out,
        )
    }

    fn solve_into_with_layout(
        &mut self,
        h: &SparseMatrix<S>,
        options: &LinearSolverOptions,
        rhs: &[S],
        num_reduced: usize,
        block_layout: BlockLayout<'_>,
        out: &mut [S],
    ) -> bool {
        let BlockLayout {
            sizes: block_sizes,
            type_sizes: block_type_sizes,
            counts: block_counts,
        } = block_layout;
        let reusable = options.reuse_symbolic
            && self.pattern.as_ref().is_some_and(|pattern| {
                pattern.reduced == num_reduced
                    && pattern.options == *options
                    && pattern.block_sizes.as_deref() == block_sizes
                    && pattern.block_type_sizes.as_deref() == block_type_sizes
                    && pattern.block_counts.as_deref() == block_counts
                    && pattern.col_ptrs.as_slice() == h.col_ptrs()
                    && pattern.row_indices.as_slice() == h.row_indices()
            });
        if !reusable {
            self.solver = SparseLinearSolvers::new(options.clone());
            let expanded_block_sizes =
                if let (Some(sizes), Some(counts)) = (block_type_sizes, block_counts) {
                    if sizes.len() != counts.len() || sizes.contains(&0) {
                        self.pattern = None;
                        return false;
                    }
                    let Some(total_size) = sizes
                        .iter()
                        .zip(counts)
                        .try_fold(0usize, |sum, (&size, &count)| {
                            size.checked_mul(count)?.checked_add(sum)
                        })
                    else {
                        self.pattern = None;
                        return false;
                    };
                    if total_size != h.nrows() {
                        self.pattern = None;
                        return false;
                    }
                    let Some(num_blocks) = counts
                        .iter()
                        .try_fold(0usize, |sum, &count| sum.checked_add(count))
                    else {
                        self.pattern = None;
                        return false;
                    };
                    let mut expanded = Vec::with_capacity(num_blocks);
                    for (&size, &count) in sizes.iter().zip(counts) {
                        expanded.extend(core::iter::repeat_n(size, count));
                    }
                    Some(expanded)
                } else {
                    block_sizes.map(<[usize]>::to_vec)
                };
            let analyzed = match expanded_block_sizes.as_deref() {
                Some(sizes) => self.solver.analyze_with_block_sizes(h, num_reduced, sizes),
                None => self.solver.analyze(h, num_reduced),
            };
            if !analyzed {
                self.pattern = None;
                return false;
            }
            self.pattern = Some(SparsePattern {
                col_ptrs: h.col_ptrs().to_vec(),
                row_indices: h.row_indices().to_vec(),
                reduced: num_reduced,
                options: options.clone(),
                block_sizes: block_sizes.map(<[usize]>::to_vec),
                block_type_sizes: block_type_sizes.map(<[usize]>::to_vec),
                block_counts: block_counts.map(<[usize]>::to_vec),
            });
        }
        if !self.solver.compute(h) {
            return false;
        }
        match self.solver.solve(h, rhs) {
            Some(x) => {
                out.copy_from_slice(&x);
                true
            }
            None => false,
        }
    }
}

impl<S: Real> SparseLinearSolvers<S> {
    /// Create a solver with the given options.
    pub fn new(options: LinearSolverOptions) -> Self {
        Self {
            options,
            ldlt: SimplicialLdl::new(),
            eliminated: SparseMatrix::new(0, 0),
            refresh_ok: false,
            ic: IncompleteCholesky::new(),
            block_jacobi: BlockJacobi::default(),
            schur_jacobi: BlockJacobi::default(),
            additive_schwarz: AdditiveSchwarz::default(),
            two_level_additive_schwarz: TwoLevelAdditiveSchwarz::default(),
            pcg_reduced_block_sizes: Vec::new(),
            pcg_block_sizes: Vec::new(),
            pcg_r: Vec::new(),
            pcg_z: Vec::new(),
            pcg_p: Vec::new(),
            pcg_ap: Vec::new(),
            last_pcg_termination: None,
            analyzed: false,
            computed: false,
            num_reduced: 0,
            #[cfg(feature = "suitesparse")]
            cholmod: None,
        }
    }

    /// Whether the selected method uses preconditioned conjugate gradients.
    fn uses_pcg(&self) -> bool {
        matches!(
            self.options.method,
            LinearSolverMethod::IncompleteCholesky | LinearSolverMethod::Pcg
        )
    }

    fn pcg_preconditioner(&self) -> PcgPreconditioner {
        if self.options.method == LinearSolverMethod::IncompleteCholesky || self.uses_schur_jacobi()
        {
            PcgPreconditioner::IncompleteCholesky { fill_level: 0 }
        } else {
            self.options.pcg_preconditioner.clone()
        }
    }

    fn uses_schur_jacobi(&self) -> bool {
        self.options.method == LinearSolverMethod::Pcg
            && matches!(
                self.options.pcg_preconditioner,
                PcgPreconditioner::SchurJacobi
            )
    }

    /// Whether the configured method factorizes the dense conversion instead
    /// of the sparse LDLᵀ (LU, QR and SVD are dense-only, as in Eigen).
    fn uses_dense(&self) -> bool {
        matches!(
            self.options.method,
            LinearSolverMethod::Lu | LinearSolverMethod::Qr | LinearSolverMethod::Svd
        )
    }

    /// Whether CHOLMOD handles this system. Like the C++ dispatch it also
    /// factorizes the eliminated bottom-right block of a Schur partition.
    #[cfg(feature = "suitesparse")]
    fn uses_cholmod(&self) -> bool {
        matches!(self.options.method, LinearSolverMethod::SuiteSparse)
    }

    /// Solve the eliminated block into `out`, reusing the caller's buffer.
    fn solve_eliminated_into(&mut self, rhs: &[S], out: &mut [S]) -> bool {
        if self.uses_pcg() {
            let termination = self.solve_pcg(rhs, out);
            self.last_pcg_termination = Some(termination);
            return termination == PcgTermination::Converged;
        }
        #[cfg(feature = "suitesparse")]
        if self.uses_cholmod() {
            let Some(cholmod) = self.cholmod.as_ref() else {
                return false;
            };
            return cholmod.solve(rhs, out);
        }
        self.ldlt.solve_into(rhs, out)
    }

    /// Preconditioned conjugate gradient with the configured preconditioner.
    fn solve_pcg(&mut self, rhs: &[S], out: &mut [S]) -> PcgTermination {
        let n = rhs.len();
        if out.len() != n {
            return PcgTermination::Breakdown;
        }
        out.fill(S::zero());
        let rhs_norm2 = dot(rhs, rhs);
        if rhs_norm2 == S::zero() {
            return PcgTermination::Converged;
        }
        if !self.options.pcg_tolerance.is_finite() || self.options.pcg_tolerance < 0.0 {
            return PcgTermination::Breakdown;
        }
        let Some(tolerance) = S::from_f64(self.options.pcg_tolerance) else {
            return PcgTermination::Breakdown;
        };
        let stop = tolerance * tolerance * rhs_norm2;
        let max_iters = self.options.pcg_max_iters as usize;

        self.pcg_r.clear();
        self.pcg_r.extend_from_slice(rhs);
        self.pcg_z.resize(n, S::zero());
        self.pcg_p.resize(n, S::zero());
        self.pcg_ap.resize(n, S::zero());
        let preconditioner = self.pcg_preconditioner();
        if !Self::apply_pcg_preconditioner(
            &preconditioner,
            &mut PcgPreconditioners {
                matrix: &self.eliminated,
                ic: &self.ic,
                block_jacobi: &self.block_jacobi,
                additive_schwarz: &mut self.additive_schwarz,
                two_level_additive_schwarz: &mut self.two_level_additive_schwarz,
            },
            &self.pcg_r,
            &mut self.pcg_z,
        ) {
            return PcgTermination::Breakdown;
        }
        self.pcg_p.copy_from_slice(&self.pcg_z);
        let mut rz = dot(&self.pcg_r, &self.pcg_z);

        for _ in 0..max_iters {
            symmetric_mul_vec_into(&self.eliminated, &self.pcg_p, &mut self.pcg_ap);
            let pap = dot(&self.pcg_p, &self.pcg_ap);
            if pap <= S::zero() || !pap.is_finite() {
                return PcgTermination::Breakdown;
            }
            let alpha = rz / pap;
            for (x, p) in out.iter_mut().zip(&self.pcg_p) {
                *x += alpha * *p;
            }
            for (r, ap) in self.pcg_r.iter_mut().zip(&self.pcg_ap) {
                *r -= alpha * *ap;
            }
            if dot(&self.pcg_r, &self.pcg_r) <= stop {
                return PcgTermination::Converged;
            }
            if !Self::apply_pcg_preconditioner(
                &preconditioner,
                &mut PcgPreconditioners {
                    matrix: &self.eliminated,
                    ic: &self.ic,
                    block_jacobi: &self.block_jacobi,
                    additive_schwarz: &mut self.additive_schwarz,
                    two_level_additive_schwarz: &mut self.two_level_additive_schwarz,
                },
                &self.pcg_r,
                &mut self.pcg_z,
            ) {
                return PcgTermination::Breakdown;
            }
            let rz_new = dot(&self.pcg_r, &self.pcg_z);
            if rz_new <= S::zero() || !rz_new.is_finite() {
                return PcgTermination::Breakdown;
            }
            let beta = rz_new / rz;
            for (p, z) in self.pcg_p.iter_mut().zip(&self.pcg_z) {
                *p = *z + beta * *p;
            }
            rz = rz_new;
        }
        PcgTermination::IterationLimit
    }

    fn solve_schur_pcg(
        &mut self,
        a: &Matrix<S, Dynamic>,
        rhs: &[S],
        out: &mut [S],
    ) -> PcgTermination {
        let n = rhs.len();
        if a.nrows() != n || a.ncols() != n || out.len() != n {
            return PcgTermination::Breakdown;
        }
        if !self
            .schur_jacobi
            .compute_dense(a, &self.pcg_reduced_block_sizes)
        {
            return PcgTermination::Breakdown;
        }

        out.fill(S::zero());
        let rhs_norm2 = dot(rhs, rhs);
        if rhs_norm2 == S::zero() {
            return PcgTermination::Converged;
        }
        if !self.options.pcg_tolerance.is_finite() || self.options.pcg_tolerance < 0.0 {
            return PcgTermination::Breakdown;
        }
        let Some(tolerance) = S::from_f64(self.options.pcg_tolerance) else {
            return PcgTermination::Breakdown;
        };
        let stop = tolerance * tolerance * rhs_norm2;
        let max_iters = self.options.pcg_max_iters as usize;

        self.pcg_r.clear();
        self.pcg_r.extend_from_slice(rhs);
        self.pcg_z.resize(n, S::zero());
        self.pcg_p.resize(n, S::zero());
        self.pcg_ap.resize(n, S::zero());
        if !self.schur_jacobi.apply(&self.pcg_r, &mut self.pcg_z) {
            return PcgTermination::Breakdown;
        }
        self.pcg_p.copy_from_slice(&self.pcg_z);
        let mut rz = dot(&self.pcg_r, &self.pcg_z);
        if rz <= S::zero() || !rz.is_finite() {
            return PcgTermination::Breakdown;
        }

        for _ in 0..max_iters {
            symmetric_dense_mul_vec_into(a, &self.pcg_p, &mut self.pcg_ap);
            let pap = dot(&self.pcg_p, &self.pcg_ap);
            if pap <= S::zero() || !pap.is_finite() {
                return PcgTermination::Breakdown;
            }
            let alpha = rz / pap;
            for (x, p) in out.iter_mut().zip(&self.pcg_p) {
                *x += alpha * *p;
            }
            for (r, ap) in self.pcg_r.iter_mut().zip(&self.pcg_ap) {
                *r -= alpha * *ap;
            }
            if dot(&self.pcg_r, &self.pcg_r) <= stop {
                return PcgTermination::Converged;
            }
            if !self.schur_jacobi.apply(&self.pcg_r, &mut self.pcg_z) {
                return PcgTermination::Breakdown;
            }
            let rz_new = dot(&self.pcg_r, &self.pcg_z);
            if rz_new <= S::zero() || !rz_new.is_finite() {
                return PcgTermination::Breakdown;
            }
            let beta = rz_new / rz;
            for (p, z) in self.pcg_p.iter_mut().zip(&self.pcg_z) {
                *p = *z + beta * *p;
            }
            rz = rz_new;
        }
        PcgTermination::IterationLimit
    }

    fn apply_pcg_preconditioner(
        preconditioner: &PcgPreconditioner,
        preconditioners: &mut PcgPreconditioners<'_, S>,
        rhs: &[S],
        out: &mut [S],
    ) -> bool {
        match preconditioner {
            PcgPreconditioner::Diagonal => {
                if preconditioners.matrix.nrows() != rhs.len() || out.len() != rhs.len() {
                    return false;
                }
                for (i, (rhs, out)) in rhs.iter().zip(out.iter_mut()).enumerate() {
                    let diagonal = preconditioners.matrix.coeff(i, i);
                    if diagonal <= S::zero() || !diagonal.is_finite() {
                        return false;
                    }
                    *out = *rhs / diagonal;
                }
                true
            }
            PcgPreconditioner::UserProvided => false,
            PcgPreconditioner::BlockJacobi => preconditioners.block_jacobi.apply(rhs, out),
            PcgPreconditioner::AdditiveSchwarz => preconditioners.additive_schwarz.apply(rhs, out),
            PcgPreconditioner::TwoLevelAdditiveSchwarz => {
                preconditioners.two_level_additive_schwarz.apply(rhs, out)
            }
            _ if preconditioners.ic.is_computed() && preconditioners.ic.dims() == rhs.len() => {
                preconditioners.ic.apply(rhs, out);
                true
            }
            _ => false,
        }
    }

    /// Termination reason from the most recent solve, if it used PCG.
    pub fn last_pcg_termination(&self) -> Option<PcgTermination> {
        self.last_pcg_termination
    }

    /// Solve the eliminated block (full matrix when there is no Schur
    /// partition) through the configured sparse backend.
    fn solve_eliminated(&mut self, rhs: &[S]) -> Option<Vec<S>> {
        let mut x = vec![S::zero(); rhs.len()];
        if self.solve_eliminated_into(rhs, &mut x) {
            Some(x)
        } else {
            None
        }
    }

    fn analyze_eliminated(&mut self) -> bool {
        if self.uses_pcg() {
            match self.pcg_preconditioner() {
                PcgPreconditioner::AdditiveSchwarz => self
                    .additive_schwarz
                    .analyze(&self.eliminated, &self.pcg_block_sizes),
                PcgPreconditioner::TwoLevelAdditiveSchwarz => {
                    self.two_level_additive_schwarz.analyze(
                        &self.eliminated,
                        &self.pcg_block_sizes,
                        self.options.ordering,
                    )
                }
                _ => true,
            }
        } else {
            self.ldlt
                .analyze_pattern_with(&self.eliminated, self.options.ordering)
        }
    }

    /// Analyze the sparsity pattern of `h` with `num_reduced` head parameters.
    pub fn analyze(&mut self, h: &SparseMatrix<S>, num_reduced: usize) -> bool {
        self.analyze_with_optional_block_sizes(h, num_reduced, None)
    }

    /// Analyze the sparsity pattern, using scalar block sizes for
    /// block-based PCG preconditioning.
    pub fn analyze_with_block_sizes(
        &mut self,
        h: &SparseMatrix<S>,
        num_reduced: usize,
        block_sizes: &[usize],
    ) -> bool {
        self.analyze_with_optional_block_sizes(h, num_reduced, Some(block_sizes))
    }

    fn analyze_with_optional_block_sizes(
        &mut self,
        h: &SparseMatrix<S>,
        num_reduced: usize,
        block_sizes: Option<&[usize]>,
    ) -> bool {
        self.analyzed = false;
        self.computed = false;
        self.num_reduced = usize::MAX;
        self.pcg_reduced_block_sizes.clear();
        self.pcg_block_sizes.clear();
        if h.nrows() != h.ncols() || h.nrows() == 0 || num_reduced >= h.nrows() {
            return false;
        }
        if let Some(sizes) = block_sizes {
            let Some(total) = sizes
                .iter()
                .try_fold(0usize, |sum, &size| sum.checked_add(size))
            else {
                return false;
            };
            if sizes.is_empty() || sizes.contains(&0) || total != h.nrows() {
                return false;
            }
            let mut offset = 0;
            let mut split = None;
            for (index, &size) in sizes.iter().enumerate() {
                if offset == num_reduced {
                    split = Some(index);
                    break;
                }
                offset += size;
            }
            if split.is_none() && offset == num_reduced {
                split = Some(sizes.len());
            }
            let Some(split) = split else {
                return false;
            };
            self.pcg_reduced_block_sizes
                .extend_from_slice(&sizes[..split]);
            self.pcg_block_sizes.extend_from_slice(&sizes[split..]);
        }
        if self.uses_schur_jacobi() && (num_reduced == 0 || self.pcg_reduced_block_sizes.is_empty())
        {
            return false;
        }
        if self.uses_pcg()
            && matches!(
                self.pcg_preconditioner(),
                PcgPreconditioner::BlockJacobi
                    | PcgPreconditioner::AdditiveSchwarz
                    | PcgPreconditioner::TwoLevelAdditiveSchwarz
            )
            && self.pcg_block_sizes.is_empty()
        {
            return false;
        }
        if num_reduced > 0 && !self.options.allow_schur {
            return false;
        }
        self.num_reduced = num_reduced;
        #[cfg(feature = "suitesparse")]
        if self.uses_cholmod() {
            self.cholmod = CholmodSolver::new();
            let eliminated;
            let target = if num_reduced > 0 {
                eliminated = self.eliminated_block(h, num_reduced);
                &eliminated
            } else {
                h
            };
            let analyzed = match self.cholmod.as_mut() {
                Some(cholmod) => cholmod.analyze(target),
                None => false,
            };
            self.analyzed = analyzed;
            self.computed = false;
            return self.analyzed;
        }
        if self.uses_dense() {
            self.analyzed = true;
            self.computed = false;
            return true;
        }
        self.eliminated = self.eliminated_block(h, num_reduced).to_lower();
        // A complete lower triangle can be refreshed in place (`compute`).
        let n = h.nrows();
        let lower_count: usize = (num_reduced..n)
            .map(|j| h.column(j).filter(|&(i, _)| i >= j).count())
            .sum();
        self.refresh_ok = lower_count == self.eliminated.values().len();
        self.analyzed = self.analyze_eliminated();
        self.computed = false;
        self.analyzed
    }

    /// Numeric factorization of the analyzed pattern.
    pub fn compute(&mut self, h: &SparseMatrix<S>) -> bool {
        if !self.analyzed {
            return false;
        }
        #[cfg(feature = "suitesparse")]
        if self.uses_cholmod() {
            let eliminated;
            let target = if self.num_reduced > 0 {
                eliminated = self.eliminated_block(h, self.num_reduced);
                &eliminated
            } else {
                h
            };
            // A cloned solver starts with an empty CHOLMOD context: re-analyze
            // when the numeric factorization cannot reuse the symbolic one.
            self.computed = match self.cholmod.as_ref() {
                Some(cholmod) => cholmod.factorize(target),
                None => false,
            };
            if !self.computed {
                self.cholmod = CholmodSolver::new();
                self.computed = match self.cholmod.as_mut() {
                    Some(cholmod) => cholmod.analyze(target) && cholmod.factorize(target),
                    None => false,
                };
            }
            return self.computed;
        }
        if self.uses_dense() {
            self.computed = true;
            return true;
        }
        // Refresh the eliminated block in place; rebuild (and re-analyze) when
        // the pattern changed.
        let reused = self.refresh_ok
            && self
                .eliminated
                .refresh_lower_block_from(h, self.num_reduced);
        if !reused {
            self.eliminated = self.eliminated_block(h, self.num_reduced).to_lower();
            self.analyzed = self.analyze_eliminated();
        }
        if !self.analyzed {
            self.computed = false;
            return false;
        }
        self.computed = if self.uses_pcg() {
            match self.pcg_preconditioner() {
                PcgPreconditioner::Diagonal => true,
                PcgPreconditioner::BlockJacobi => self
                    .block_jacobi
                    .compute(&self.eliminated, &self.pcg_block_sizes),
                PcgPreconditioner::AdditiveSchwarz => {
                    self.additive_schwarz.compute(&self.eliminated)
                }
                PcgPreconditioner::TwoLevelAdditiveSchwarz => {
                    self.two_level_additive_schwarz.compute(&self.eliminated)
                }
                preconditioner => self
                    .ic
                    .compute_with_preconditioner(&self.eliminated, &preconditioner),
            }
        } else {
            self.analyzed && self.ldlt.factorize(&self.eliminated)
        };
        self.computed
    }

    /// Solve `H x = rhs` using the cached factorization.
    pub fn solve(&mut self, h: &SparseMatrix<S>, rhs: &[S]) -> Option<Vec<S>> {
        self.last_pcg_termination = None;
        if !self.computed || self.num_reduced == usize::MAX || rhs.len() != h.nrows() {
            return None;
        }
        let n = h.nrows();
        #[cfg(feature = "suitesparse")]
        if self.uses_cholmod() && self.num_reduced == 0 {
            return self.solve_eliminated(rhs);
        }
        if self.uses_dense() {
            let dense = h.to_dense();
            let mut b = crate::backend::zeros_vector::<S, Dynamic>(n);
            for (i, v) in rhs.iter().enumerate() {
                b.set_at(i, *v);
            }
            let x = crate::backend::solve::<S, Dynamic>(self.options.method, &dense, &b)?;
            return Some((0..n).map(|i| x.at(i)).collect());
        }
        let nr = self.num_reduced;
        if nr == 0 {
            return self.solve_eliminated(rhs);
        }

        let ne = n - nr;
        // Eliminated-block solve of the tail.
        let y = self.solve_eliminated(&rhs[nr..])?;

        // C = H[0..nr, nr..n], C^T built once for column access.
        let c = h.submatrix(0, nr, nr, n);
        let ct = c.transpose();

        // Dense reduced block H_rr.
        let h_rr = h.submatrix(0, nr, 0, nr);
        let mut reduced = h_rr.to_dense();

        // Schur complement S = H_rr - C A_e^{-1} C^T.
        let mut rhs_e = vec![S::zero(); ne];
        let mut w = vec![S::zero(); ne];
        for col in 0..nr {
            rhs_e.iter_mut().for_each(|v| *v = S::zero());
            for (e, v) in ct.column(col) {
                rhs_e[e] = v;
            }
            if !self.solve_eliminated_into(&rhs_e, &mut w) {
                return None;
            }
            let cw = c.mul_vec(&w);
            for (r, cw_r) in cw.iter().enumerate().take(nr) {
                let value = reduced.elem(r, col) - *cw_r;
                reduced.set_elem(r, col, value);
            }
        }

        // Reduced right-hand side and solve.
        let cy = c.mul_vec(&y);
        let mut reduced_rhs = zeros_vector::<S, Dynamic>(nr);
        for r in 0..nr {
            reduced_rhs.set_at(r, rhs[r] - cy[r]);
        }
        let xr = if self.uses_schur_jacobi() {
            let rhs: Vec<S> = (0..nr).map(|r| reduced_rhs.at(r)).collect();
            let mut solution = vec![S::zero(); nr];
            let termination = self.solve_schur_pcg(&reduced, &rhs, &mut solution);
            self.last_pcg_termination = Some(termination);
            if termination != PcgTermination::Converged {
                return None;
            }
            let mut vector = zeros_vector::<S, Dynamic>(nr);
            for (r, value) in solution.into_iter().enumerate() {
                vector.set_at(r, value);
            }
            vector
        } else {
            solve::<S, Dynamic>(LinearSolverMethod::Ldlt, &reduced, &reduced_rhs)?
        };

        // Back-substitution of the eliminated block.
        let mut ct_xr_rhs = zeros_vector::<S, Dynamic>(ne);
        for e in 0..ne {
            let mut acc = S::zero();
            for (r, v) in c.column(e) {
                acc += v * xr.at(r);
            }
            ct_xr_rhs.set_at(e, acc);
        }
        let correction = self.solve_eliminated(ct_xr_rhs.as_slice())?;

        let mut x = vec![S::zero(); n];
        for (r, xr_r) in (0..nr).map(|r| (r, xr.at(r))) {
            x[r] = xr_r;
        }
        for (e, correction_e) in correction.iter().enumerate().take(ne) {
            x[nr + e] = y[e] - *correction_e;
        }

        if x.iter().all(|v| v.is_finite()) {
            Some(x)
        } else {
            None
        }
    }

    /// Dense inverse of `h` (as a sparse matrix with a dense pattern).
    pub fn inverse(&mut self, h: &SparseMatrix<S>) -> Option<SparseMatrix<S>> {
        let n = h.nrows();
        let mut triplets = Vec::with_capacity(n * n);
        let mut e = vec![S::zero(); n];
        for j in 0..n {
            e.iter_mut().for_each(|v| *v = S::zero());
            e[j] = S::one();
            let column = self.solve(h, &e)?;
            for (i, v) in column.into_iter().enumerate() {
                triplets.push((i, j, v));
            }
        }
        Some(SparseMatrix::from_triplets(n, n, &triplets))
    }

    /// Number of reduced (head) parameters.
    pub fn num_reduced(&self) -> usize {
        self.num_reduced
    }

    /// Whether the pattern was analyzed.
    pub fn is_analyzed(&self) -> bool {
        self.analyzed
    }

    /// Whether the numeric factorization is available.
    pub fn is_computed(&self) -> bool {
        self.computed
    }

    /// Current linear solver options.
    pub fn options(&self) -> &LinearSolverOptions {
        &self.options
    }

    fn eliminated_block(&self, h: &SparseMatrix<S>, num_reduced: usize) -> SparseMatrix<S> {
        let n = h.nrows();
        h.submatrix(num_reduced, n, num_reduced, n)
    }
}

fn symmetric_dense_mul_vec_into<S: Real>(a: &Matrix<S, Dynamic>, x: &[S], out: &mut [S]) {
    out.fill(S::zero());
    for col in 0..x.len() {
        for row in col..x.len() {
            let value = a.elem(row, col);
            out[row] += value * x[col];
            if row != col {
                out[col] += value * x[row];
            }
        }
    }
}

/// Dot product of two slices.
fn dot<S: Real>(a: &[S], b: &[S]) -> S {
    a.iter().zip(b).fold(S::zero(), |acc, (x, y)| acc + *x * *y)
}
