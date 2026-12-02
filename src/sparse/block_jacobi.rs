// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

//! Block-diagonal Cholesky preconditioner.

use num_traits::Float;

use crate::real::Real;
use crate::sparse::matrix::SparseMatrix;

#[derive(Clone, Debug)]
pub(crate) struct BlockJacobi<S> {
    scalar_offsets: Vec<usize>,
    factor_offsets: Vec<usize>,
    factors: Vec<S>,
    computed: bool,
}

impl<S> Default for BlockJacobi<S> {
    fn default() -> Self {
        Self {
            scalar_offsets: Vec::new(),
            factor_offsets: Vec::new(),
            factors: Vec::new(),
            computed: false,
        }
    }
}

impl<S: Real> BlockJacobi<S> {
    pub(crate) fn compute(&mut self, a: &SparseMatrix<S>, block_sizes: &[usize]) -> bool {
        self.computed = false;
        let Some(total_size) = block_sizes
            .iter()
            .try_fold(0usize, |sum, &size| sum.checked_add(size))
        else {
            return false;
        };
        if a.nrows() == 0
            || a.nrows() != a.ncols()
            || block_sizes.is_empty()
            || block_sizes.contains(&0)
            || total_size != a.nrows()
        {
            return false;
        }

        self.scalar_offsets.clear();
        self.scalar_offsets.push(0);
        self.factor_offsets.clear();
        self.factor_offsets.push(0);
        self.factors.clear();

        let mut scalar_start = 0;
        for &size in block_sizes {
            let factor_start = self.factors.len();
            let Some(factor_len) = size.checked_mul(size) else {
                self.factors.clear();
                return false;
            };
            let Some(factor_end) = factor_start.checked_add(factor_len) else {
                self.factors.clear();
                return false;
            };
            self.factors.resize(factor_end, S::zero());
            for row in 0..size {
                for col in 0..=row {
                    let mut value = a.coeff(scalar_start + row, scalar_start + col);
                    for k in 0..col {
                        value -= self.factors[factor_start + row * size + k]
                            * self.factors[factor_start + col * size + k];
                    }
                    if row == col {
                        if value <= S::zero() || !value.is_finite() {
                            self.factors.clear();
                            return false;
                        }
                        self.factors[factor_start + row * size + col] = Float::sqrt(value);
                    } else {
                        let diagonal = self.factors[factor_start + col * size + col];
                        let factor = value / diagonal;
                        if !factor.is_finite() {
                            self.factors.clear();
                            return false;
                        }
                        self.factors[factor_start + row * size + col] = factor;
                    }
                }
            }
            scalar_start += size;
            self.scalar_offsets.push(scalar_start);
            self.factor_offsets.push(self.factors.len());
        }
        self.computed = true;
        true
    }

    pub(crate) fn apply(&self, rhs: &[S], out: &mut [S]) -> bool {
        if !self.computed
            || rhs.len() != *self.scalar_offsets.last().unwrap_or(&0)
            || out.len() != rhs.len()
        {
            return false;
        }
        out.copy_from_slice(rhs);
        for block in 0..self.scalar_offsets.len() - 1 {
            let scalar_start = self.scalar_offsets[block];
            let size = self.scalar_offsets[block + 1] - scalar_start;
            let factor_start = self.factor_offsets[block];
            for row in 0..size {
                let mut value = out[scalar_start + row];
                for col in 0..row {
                    value -=
                        self.factors[factor_start + row * size + col] * out[scalar_start + col];
                }
                out[scalar_start + row] = value / self.factors[factor_start + row * size + row];
            }
            for row in (0..size).rev() {
                let mut value = out[scalar_start + row];
                for next_row in row + 1..size {
                    value -= self.factors[factor_start + next_row * size + row]
                        * out[scalar_start + next_row];
                }
                out[scalar_start + row] = value / self.factors[factor_start + row * size + row];
            }
        }
        true
    }
}
