// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

//! Incomplete Cholesky variants used by sparse preconditioned CG.

use crate::options::PcgPreconditioner;
use crate::real::Real;
use crate::sparse::matrix::SparseMatrix;

/// Incomplete Cholesky factorization with configurable symbolic fill and
/// threshold dropping.
///
/// The factor `L` satisfies `L Lᵀ ≈ A` and is used as a preconditioner for the
/// conjugate-gradient solve selected by `LinearSolverMethod::Pcg` or the
/// legacy `LinearSolverMethod::IncompleteCholesky`.
#[derive(Clone, Debug)]
pub struct IncompleteCholesky<S> {
    n: usize,
    /// Lower-triangular factor in CSR (row-major), including the diagonal.
    row_ptr: Vec<usize>,
    row_col: Vec<usize>,
    row_val: Vec<S>,
    /// Lower-triangular factor in CSC (column-major), including the diagonal.
    col_ptr: Vec<usize>,
    col_row: Vec<usize>,
    col_val: Vec<S>,
    computed: bool,
}

impl<S: Real> Default for IncompleteCholesky<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Real> IncompleteCholesky<S> {
    /// Create an empty factorization.
    pub fn new() -> Self {
        Self {
            n: 0,
            row_ptr: vec![0],
            row_col: Vec::new(),
            row_val: Vec::new(),
            col_ptr: vec![0],
            col_row: Vec::new(),
            col_val: Vec::new(),
            computed: false,
        }
    }

    /// Whether a factorization is available.
    pub fn is_computed(&self) -> bool {
        self.computed
    }

    /// Matrix dimension.
    pub fn dims(&self) -> usize {
        self.n
    }

    /// Build the IC(0) factor of the lower triangle of `a`.
    ///
    /// Returns false when a pivot is not positive (the system is not SPD, or
    /// the incomplete factor broke down).
    pub fn compute(&mut self, a: &SparseMatrix<S>) -> bool {
        self.compute_configured(a, 0, None, false)
    }

    /// Build IC(k), retaining symbolic fill through the requested level.
    pub fn compute_with_fill_level(&mut self, a: &SparseMatrix<S>, fill_level: u32) -> bool {
        self.compute_configured(a, fill_level, None, false)
    }

    /// Build modified IC(0), compensating omitted Schur-complement fill on
    /// the remaining diagonal entries.
    pub fn compute_modified(&mut self, a: &SparseMatrix<S>) -> bool {
        self.compute_configured(a, 0, None, true)
    }

    /// Build threshold IC with bounded symbolic fill and relative dropping.
    pub fn compute_threshold(
        &mut self,
        a: &SparseMatrix<S>,
        fill_level: u32,
        drop_tolerance: f64,
    ) -> bool {
        if !drop_tolerance.is_finite() || drop_tolerance < 0.0 {
            self.computed = false;
            return false;
        }
        let Some(drop_tolerance) = S::from_f64(drop_tolerance) else {
            self.computed = false;
            return false;
        };
        self.compute_configured(a, fill_level, Some(drop_tolerance), false)
    }

    pub(crate) fn compute_with_preconditioner(
        &mut self,
        a: &SparseMatrix<S>,
        preconditioner: &PcgPreconditioner,
    ) -> bool {
        match preconditioner {
            PcgPreconditioner::IncompleteCholesky { fill_level } => {
                self.compute_with_fill_level(a, *fill_level)
            }
            PcgPreconditioner::ModifiedIncompleteCholesky => self.compute_modified(a),
            PcgPreconditioner::ThresholdIncompleteCholesky {
                fill_level,
                drop_tolerance,
            } => self.compute_threshold(a, *fill_level, *drop_tolerance),
            PcgPreconditioner::BlockJacobi
            | PcgPreconditioner::SchurJacobi
            | PcgPreconditioner::AdditiveSchwarz
            | PcgPreconditioner::TwoLevelAdditiveSchwarz
            | PcgPreconditioner::Diagonal
            | PcgPreconditioner::UserProvided => {
                self.computed = false;
                false
            }
        }
    }

    fn compute_configured(
        &mut self,
        a: &SparseMatrix<S>,
        fill_level: u32,
        drop_tolerance: Option<S>,
        modified: bool,
    ) -> bool {
        self.computed = false;
        let n = a.nrows();
        if n == 0 || a.ncols() != n {
            return false;
        }
        self.n = n;

        let mut rows: Vec<Vec<(usize, u32, S)>> = (0..n).map(|_| Vec::new()).collect();
        for j in 0..n {
            for p in a.col_ptrs()[j]..a.col_ptrs()[j + 1] {
                let i = a.row_indices()[p];
                if i >= j {
                    rows[i].push((j, 0, a.values()[p]));
                }
            }
        }

        for (i, row) in rows.iter().enumerate() {
            if row.last().is_none_or(|entry| entry.0 != i) {
                return false;
            }
        }

        // Symbolic IC(k) fill through elimination pivots.
        if fill_level > 0 {
            let mut column_rows: Vec<Vec<usize>> = (0..n).map(|_| Vec::new()).collect();
            for (i, row) in rows.iter().enumerate() {
                for &(j, _, _) in row {
                    if j < i {
                        column_rows[j].push(i);
                    }
                }
            }
            for k in 0..n {
                let neighbors = column_rows[k].clone();
                for (index, &i) in neighbors.iter().enumerate() {
                    let level_ik = rows[i]
                        .binary_search_by_key(&k, |entry| entry.0)
                        .map_or(fill_level.saturating_add(1), |pos| rows[i][pos].1);
                    for &j in &neighbors[..index] {
                        let level_jk = rows[j]
                            .binary_search_by_key(&k, |entry| entry.0)
                            .map_or(fill_level.saturating_add(1), |pos| rows[j][pos].1);
                        let level = level_ik.saturating_add(level_jk).saturating_add(1);
                        if level > fill_level {
                            continue;
                        }
                        match rows[i].binary_search_by_key(&j, |entry| entry.0) {
                            Ok(pos) => rows[i][pos].1 = rows[i][pos].1.min(level),
                            Err(pos) => {
                                rows[i].insert(pos, (j, level, S::zero()));
                                let pos = column_rows[j].binary_search(&i).unwrap_err();
                                column_rows[j].insert(pos, i);
                            }
                        }
                    }
                }
            }
        }

        let mut column_rows: Vec<Vec<usize>> = (0..n).map(|_| Vec::new()).collect();
        for (i, row) in rows.iter().enumerate() {
            for &(j, _, _) in row {
                if j < i {
                    column_rows[j].push(i);
                }
            }
        }

        let mut diagonal_compensation = vec![S::zero(); n];
        for k in 0..n {
            let diag_pos = rows[k].len() - 1;
            let pivot = rows[k][diag_pos].2 + diagonal_compensation[k];
            if pivot <= S::zero() || !pivot.is_finite() {
                return false;
            }
            let diagonal = num_traits::Float::sqrt(pivot);
            rows[k][diag_pos].2 = diagonal;

            let mut active = Vec::with_capacity(column_rows[k].len());
            for &i in &column_rows[k] {
                let Ok(pos) = rows[i].binary_search_by_key(&k, |entry| entry.0) else {
                    return false;
                };
                let mut value = rows[i][pos].2 / diagonal;
                if let Some(tolerance) = drop_tolerance {
                    let scale = num_traits::Float::sqrt(num_traits::Float::abs(a.coeff(i, i)));
                    let threshold = tolerance * scale;
                    if num_traits::Float::abs(value) < threshold {
                        value = S::zero();
                    }
                }
                rows[i][pos].2 = value;
                if value != S::zero() {
                    active.push((i, value));
                }
            }

            for (index, &(i, l_ik)) in active.iter().enumerate() {
                for &(j, l_jk) in &active[..=index] {
                    let product = l_ik * l_jk;
                    if i == j {
                        let diag = rows[i].len() - 1;
                        rows[i][diag].2 -= product;
                        continue;
                    }
                    let (row, col) = if i > j { (i, j) } else { (j, i) };
                    match rows[row].binary_search_by_key(&col, |entry| entry.0) {
                        Ok(pos) => rows[row][pos].2 -= product,
                        Err(_) if modified => {
                            diagonal_compensation[i] -= product;
                            diagonal_compensation[j] -= product;
                        }
                        Err(_) => {}
                    }
                }
            }
        }

        self.row_ptr.clear();
        self.row_ptr.push(0);
        self.row_col.clear();
        self.row_val.clear();
        for (i, row) in rows.iter().enumerate() {
            for &(j, _, value) in row {
                if drop_tolerance.is_some() && i != j && value == S::zero() {
                    continue;
                }
                self.row_col.push(j);
                self.row_val.push(value);
            }
            self.row_ptr.push(self.row_col.len());
        }

        self.col_ptr.clear();
        self.col_ptr.resize(n + 1, 0);
        for &j in &self.row_col {
            self.col_ptr[j + 1] += 1;
        }
        for j in 0..n {
            self.col_ptr[j + 1] += self.col_ptr[j];
        }
        self.col_row.clear();
        self.col_row.resize(self.row_col.len(), 0);
        self.col_val.clear();
        self.col_val.resize(self.row_val.len(), S::zero());
        let mut col_pos = self.col_ptr.clone();
        for i in 0..n {
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.row_col[p];
                let q = col_pos[j];
                self.col_row[q] = i;
                self.col_val[q] = self.row_val[p];
                col_pos[j] += 1;
            }
        }

        self.computed = true;
        true
    }

    /// Apply the preconditioner: `out = (L Lᵀ)⁻¹ rhs`.
    pub fn apply(&self, rhs: &[S], out: &mut [S]) {
        debug_assert_eq!(rhs.len(), self.n);
        debug_assert_eq!(out.len(), self.n);
        // Forward substitution L y = rhs.
        for i in 0..self.n {
            let mut value = rhs[i];
            let (lo, hi) = (self.row_ptr[i], self.row_ptr[i + 1]);
            for p in lo..hi {
                let j = self.row_col[p];
                if j < i {
                    value -= self.row_val[p] * out[j];
                }
            }
            debug_assert!(hi > lo && self.row_col[hi - 1] == i);
            out[i] = value / self.row_val[hi - 1];
        }
        // Backward substitution Lᵀ x = y.
        for i in (0..self.n).rev() {
            let mut value = out[i];
            for p in self.col_ptr[i]..self.col_ptr[i + 1] {
                let j = self.col_row[p];
                if j > i {
                    value -= self.col_val[p] * out[j];
                }
            }
            let diagonal = self.col_val[self.col_ptr[i]];
            out[i] = value / diagonal;
        }
    }
}

/// Symmetric matrix-vector product from its lower-triangular CSC storage.
pub(crate) fn symmetric_mul_vec_into<S: Real>(lower: &SparseMatrix<S>, x: &[S], out: &mut [S]) {
    out.iter_mut().for_each(|v| *v = S::zero());
    let n = lower.ncols();
    for j in 0..n {
        for p in lower.col_ptrs()[j]..lower.col_ptrs()[j + 1] {
            let i = lower.row_indices()[p];
            let value = lower.values()[p];
            out[i] += value * x[j];
            if i != j {
                out[j] += value * x[i];
            }
        }
    }
}
