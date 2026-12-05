// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

//! Two-level additive Schwarz with a block-aggregated coarse correction.

use crate::options::Ordering;
use crate::real::Real;
use crate::sparse::additive_schwarz::{AdditiveSchwarz, block_adjacency};
use crate::sparse::ldlt::SimplicialLdl;
use crate::sparse::matrix::SparseMatrix;

#[derive(Clone, Copy, Debug)]
struct ProjectionEntry {
    source: usize,
    destination: usize,
    double: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct TwoLevelAdditiveSchwarz<S> {
    local: AdditiveSchwarz<S>,
    coarse_factor: SimplicialLdl<S>,
    coarse_matrix: SparseMatrix<S>,
    coarse_map: Vec<usize>,
    projection: Vec<ProjectionEntry>,
    coarse_rhs: Vec<S>,
    coarse_solution: Vec<S>,
    coarse_work: Vec<S>,
    dims: usize,
    computed: bool,
}

impl<S: Real> Default for TwoLevelAdditiveSchwarz<S> {
    fn default() -> Self {
        Self {
            local: AdditiveSchwarz::default(),
            coarse_factor: SimplicialLdl::new(),
            coarse_matrix: SparseMatrix::default(),
            coarse_map: Vec::new(),
            projection: Vec::new(),
            coarse_rhs: Vec::new(),
            coarse_solution: Vec::new(),
            coarse_work: Vec::new(),
            dims: 0,
            computed: false,
        }
    }
}

impl<S: Real> TwoLevelAdditiveSchwarz<S> {
    pub(crate) fn analyze(
        &mut self,
        a: &SparseMatrix<S>,
        block_sizes: &[usize],
        ordering: Ordering,
    ) -> bool {
        self.computed = false;
        self.coarse_map.clear();
        self.projection.clear();

        let Some((offsets, neighborhoods)) = block_adjacency(a, block_sizes) else {
            return false;
        };
        if !self.local.analyze(a, block_sizes) {
            return false;
        }

        let mut assigned = vec![false; block_sizes.len()];
        self.coarse_map.resize(a.nrows(), 0);
        let mut coarse_dims = 0usize;
        for block in 0..block_sizes.len() {
            if assigned[block] {
                continue;
            }
            let size = block_sizes[block];
            let neighbor = neighborhoods[block].iter().copied().find(|&candidate| {
                candidate != block && !assigned[candidate] && block_sizes[candidate] == size
            });
            let Some(next_coarse_dims) = coarse_dims.checked_add(size) else {
                return false;
            };
            for component in 0..size {
                self.coarse_map[offsets[block] + component] = coarse_dims + component;
            }
            assigned[block] = true;
            if let Some(neighbor) = neighbor {
                for component in 0..size {
                    self.coarse_map[offsets[neighbor] + component] = coarse_dims + component;
                }
                assigned[neighbor] = true;
            }
            coarse_dims = next_coarse_dims;
        }

        if coarse_dims >= a.nrows() {
            self.coarse_map.clear();
            return false;
        }

        let Some(triplet_capacity) = a.non_zeros().checked_add(coarse_dims) else {
            self.coarse_map.clear();
            return false;
        };
        let mut triplets = Vec::with_capacity(triplet_capacity);
        for coarse in 0..coarse_dims {
            triplets.push((coarse, coarse, S::zero()));
        }
        let mut source_entries = Vec::with_capacity(a.non_zeros());
        for col in 0..a.ncols() {
            for source in a.col_ptrs()[col]..a.col_ptrs()[col + 1] {
                let fine_row = a.row_indices()[source];
                let fine_col = col;
                let coarse_row = self.coarse_map[fine_row];
                let coarse_col = self.coarse_map[col];
                let (row, col) = if coarse_row >= coarse_col {
                    (coarse_row, coarse_col)
                } else {
                    (coarse_col, coarse_row)
                };
                triplets.push((row, col, S::zero()));
                source_entries.push((source, row, col, row == col && fine_row != fine_col));
            }
        }
        self.coarse_matrix = SparseMatrix::from_triplets(coarse_dims, coarse_dims, &triplets);
        self.projection.reserve(source_entries.len());
        for (source, row, col, double) in source_entries {
            let (start, end) = (
                self.coarse_matrix.col_ptrs()[col],
                self.coarse_matrix.col_ptrs()[col + 1],
            );
            let Ok(offset) = self.coarse_matrix.row_indices()[start..end].binary_search(&row)
            else {
                self.coarse_map.clear();
                self.projection.clear();
                return false;
            };
            self.projection.push(ProjectionEntry {
                source,
                destination: start + offset,
                double,
            });
        }

        if !self
            .coarse_factor
            .analyze_pattern_with(&self.coarse_matrix, ordering)
        {
            self.coarse_map.clear();
            self.projection.clear();
            return false;
        }
        self.coarse_rhs.resize(coarse_dims, S::zero());
        self.coarse_solution.resize(coarse_dims, S::zero());
        self.coarse_work.resize(coarse_dims, S::zero());
        self.dims = a.nrows();
        true
    }

    pub(crate) fn compute(&mut self, a: &SparseMatrix<S>) -> bool {
        self.computed = false;
        if a.nrows() != self.dims
            || a.ncols() != self.dims
            || a.non_zeros() != self.projection.len()
            || !self.local.compute(a)
        {
            return false;
        }

        self.coarse_matrix.values_mut().fill(S::zero());
        for entry in &self.projection {
            let value = a.values()[entry.source];
            self.coarse_matrix.values_mut()[entry.destination] +=
                if entry.double { value + value } else { value };
        }
        self.computed = self.coarse_factor.factorize(&self.coarse_matrix);
        self.computed
    }

    pub(crate) fn apply(&mut self, rhs: &[S], out: &mut [S]) -> bool {
        if !self.computed
            || rhs.len() != self.dims
            || out.len() != self.dims
            || !self.local.apply(rhs, out)
        {
            return false;
        }

        self.coarse_rhs.fill(S::zero());
        for (fine, &coarse) in self.coarse_map.iter().enumerate() {
            self.coarse_rhs[coarse] += rhs[fine];
        }
        if !self.coarse_factor.solve_into_with_workspace(
            &self.coarse_rhs,
            &mut self.coarse_solution,
            &mut self.coarse_work,
        ) {
            return false;
        }
        for (fine, &coarse) in self.coarse_map.iter().enumerate() {
            out[fine] += self.coarse_solution[coarse];
        }
        true
    }
}
