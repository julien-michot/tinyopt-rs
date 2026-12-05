// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

//! One-hop overlapping additive Schwarz preconditioner.

use num_traits::Float;

use crate::real::Real;
use crate::sparse::matrix::SparseMatrix;

pub(crate) fn block_adjacency(
    a: &SparseMatrix<impl Real>,
    block_sizes: &[usize],
) -> Option<(Vec<usize>, Vec<Vec<usize>>)> {
    let total_size = block_sizes
        .iter()
        .try_fold(0usize, |sum, &size| sum.checked_add(size))?;
    if a.nrows() == 0
        || a.nrows() != a.ncols()
        || block_sizes.is_empty()
        || block_sizes.contains(&0)
        || total_size != a.nrows()
    {
        return None;
    }

    let mut offsets = Vec::with_capacity(block_sizes.len() + 1);
    offsets.push(0);
    for &size in block_sizes {
        offsets.push(offsets.last().copied().unwrap_or(0) + size);
    }

    let mut scalar_blocks = vec![0usize; a.nrows()];
    for block in 0..block_sizes.len() {
        scalar_blocks[offsets[block]..offsets[block + 1]].fill(block);
    }

    let mut neighborhoods: Vec<Vec<usize>> =
        (0..block_sizes.len()).map(|block| vec![block]).collect();
    for col in 0..a.ncols() {
        for (row, _) in a.column(col) {
            if row == col {
                continue;
            }
            let row_block = scalar_blocks[row];
            let col_block = scalar_blocks[col];
            neighborhoods[row_block].push(col_block);
            neighborhoods[col_block].push(row_block);
        }
    }

    for neighborhood in &mut neighborhoods {
        neighborhood.sort_unstable();
        neighborhood.dedup();
    }
    Some((offsets, neighborhoods))
}

#[derive(Clone, Debug)]
struct LocalFactor<S> {
    indices: Vec<usize>,
    factor: Vec<S>,
}

#[derive(Clone, Debug)]
pub(crate) struct AdditiveSchwarz<S> {
    local_factors: Vec<LocalFactor<S>>,
    work: Vec<S>,
    dims: usize,
    computed: bool,
}

impl<S> Default for AdditiveSchwarz<S> {
    fn default() -> Self {
        Self {
            local_factors: Vec::new(),
            work: Vec::new(),
            dims: 0,
            computed: false,
        }
    }
}

impl<S: Real> AdditiveSchwarz<S> {
    pub(crate) fn analyze(&mut self, a: &SparseMatrix<S>, block_sizes: &[usize]) -> bool {
        self.computed = false;
        self.local_factors.clear();

        let Some((offsets, neighborhoods)) = block_adjacency(a, block_sizes) else {
            return false;
        };

        let mut max_local_size = 0;
        for neighborhood in neighborhoods {
            let local_size = neighborhood
                .iter()
                .map(|&block| block_sizes[block])
                .sum::<usize>();
            let Some(factor_len) = local_size.checked_mul(local_size) else {
                self.local_factors.clear();
                return false;
            };
            let mut indices = Vec::with_capacity(local_size);
            for &block in &neighborhood {
                indices.extend(offsets[block]..offsets[block + 1]);
            }
            max_local_size = max_local_size.max(local_size);
            self.local_factors.push(LocalFactor {
                indices,
                factor: vec![S::zero(); factor_len],
            });
        }

        self.work.resize(max_local_size, S::zero());
        self.dims = a.nrows();
        true
    }

    pub(crate) fn compute(&mut self, a: &SparseMatrix<S>) -> bool {
        self.computed = false;
        if a.nrows() != self.dims || a.ncols() != self.dims || self.local_factors.is_empty() {
            return false;
        }

        for local in &mut self.local_factors {
            let size = local.indices.len();
            local.factor.fill(S::zero());
            for row in 0..size {
                for col in 0..=row {
                    let mut value = a.coeff(local.indices[row], local.indices[col]);
                    for k in 0..col {
                        value -= local.factor[row * size + k] * local.factor[col * size + k];
                    }
                    if row == col {
                        if value <= S::zero() || !value.is_finite() {
                            return false;
                        }
                        local.factor[row * size + col] = Float::sqrt(value);
                    } else {
                        let diagonal = local.factor[col * size + col];
                        let entry = value / diagonal;
                        if !entry.is_finite() {
                            return false;
                        }
                        local.factor[row * size + col] = entry;
                    }
                }
            }
        }

        self.computed = true;
        true
    }

    pub(crate) fn apply(&mut self, rhs: &[S], out: &mut [S]) -> bool {
        if !self.computed || rhs.len() != self.dims || out.len() != self.dims {
            return false;
        }
        out.fill(S::zero());

        for local in &self.local_factors {
            let size = local.indices.len();
            let work = &mut self.work[..size];
            for (value, &index) in work.iter_mut().zip(&local.indices) {
                *value = rhs[index];
            }
            for row in 0..size {
                let mut value = work[row];
                for (col, &previous) in work[..row].iter().enumerate() {
                    value -= local.factor[row * size + col] * previous;
                }
                work[row] = value / local.factor[row * size + row];
            }
            for row in (0..size).rev() {
                let mut value = work[row];
                for (next_row, &next_value) in work.iter().enumerate().skip(row + 1) {
                    value -= local.factor[next_row * size + row] * next_value;
                }
                work[row] = value / local.factor[row * size + row];
            }
            for (&index, &value) in local.indices.iter().zip(work.iter()) {
                out[index] += value;
            }
        }
        true
    }
}
