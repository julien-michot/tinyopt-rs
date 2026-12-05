// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

use approx::assert_relative_eq;
#[cfg(feature = "nalgebra")]
use tinyopt::backend::Static;
use tinyopt::backend::{DenseVector, Dynamic, Matrix, Vector};
use tinyopt::optimizers::AccumulationFn;
use tinyopt::{Cost, Options, PcgPreconditioner, Solver, StopReason, optimize};

type V = Vector<f64, Dynamic>;
type M = Matrix<f64, Dynamic>;

const A: [[f64; 3]; 3] = [[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]];
const DIAGONAL: [f64; 3] = [4.0, 3.0, 2.0];

#[derive(Clone, Copy)]
struct QuadraticOperator;

impl QuadraticOperator {
    fn matvec(input: &[f64], output: &mut [f64]) {
        for i in 0..3 {
            output[i] = (0..3).map(|j| A[i][j] * input[j]).sum();
        }
    }

    fn gradient_and_cost(x: &[f64], gradient: Option<&mut V>) -> Cost {
        let target = [1.0, -2.0, 3.5];
        let error = [x[0] - target[0], x[1] - target[1], x[2] - target[2]];
        let mut grad = [0.0; 3];
        Self::matvec(&error, &mut grad);
        if let Some(gradient) = gradient {
            for (i, value) in grad.iter().enumerate() {
                gradient.set_at(i, *value);
            }
        }
        let cost = 0.5 * error.iter().zip(grad).map(|(e, g)| e * g).sum::<f64>();
        Cost::with_num_residuals(cost, 3)
    }
}

impl AccumulationFn<f64, Dynamic> for QuadraticOperator {
    fn eval(&self, x: &[f64], grad: Option<&mut V>, h: Option<&mut M>) -> Cost {
        assert!(
            h.is_none(),
            "matrix-free mode must not request Hessian storage"
        );
        Self::gradient_and_cost(x, grad)
    }

    fn has_hessian_vector(&self) -> bool {
        true
    }

    // For bundle adjustment, eval can cache its per-observation Jacobian blocks
    // here in accumulator-owned state; hessian_vector can reuse them to sum
    // Jᵀ(Jv). This example has a constant Hessian, so it applies A directly.
    fn hessian_vector(&self, _x: &[f64], vector: &[f64], out: &mut [f64]) -> bool {
        Self::matvec(vector, out);
        true
    }

    fn hessian_diagonal(&self, _x: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&DIAGONAL);
        true
    }

    fn apply_preconditioner(&self, _x: &[f64], rhs: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(rhs);
        true
    }
}

fn initial_values() -> Vec<f64> {
    vec![0.0; 3]
}

fn lm_options(preconditioner: PcgPreconditioner) -> Options {
    let mut options = Options::new(Solver::LevenbergMarquardt);
    options.log.enable = false;
    options.linear.method = tinyopt::backend::LinearSolverMethod::Pcg;
    options.linear.pcg_preconditioner = preconditioner;
    options.linear.pcg_tolerance = 1e-12;
    options.stop.max_iters = 30;
    options
}

#[test]
fn matrix_free_lm_pcg_converges_with_diagonal_preconditioner() {
    let mut x = initial_values();
    let summary = optimize(
        &mut x,
        QuadraticOperator,
        &lm_options(PcgPreconditioner::Diagonal),
    );
    assert!(summary.succeeded(), "{:?}", summary.stop_reason);
    for (got, expected) in x.iter().zip([1.0, -2.0, 3.5]) {
        assert_relative_eq!(*got, expected, epsilon = 1e-6);
    }
}

#[test]
fn matrix_free_lm_pcg_uses_user_preconditioner() {
    let mut x = initial_values();
    let summary = optimize(
        &mut x,
        QuadraticOperator,
        &lm_options(PcgPreconditioner::UserProvided),
    );
    assert!(summary.succeeded(), "{:?}", summary.stop_reason);
    for (got, expected) in x.iter().zip([1.0, -2.0, 3.5]) {
        assert_relative_eq!(*got, expected, epsilon = 1e-6);
    }
}

#[test]
fn matrix_free_lm_rejects_matrix_dependent_preconditioners() {
    let mut x = initial_values();
    let summary = optimize(
        &mut x,
        QuadraticOperator,
        &lm_options(PcgPreconditioner::default()),
    );
    assert_eq!(summary.stop_reason, StopReason::SolverFailed);
    assert_eq!(x, initial_values());
}

#[test]
fn matrix_free_hessian_requires_a_compatible_solver() {
    let mut x = initial_values();
    let summary = optimize(
        &mut x,
        QuadraticOperator,
        &Options::new(Solver::GaussNewton),
    );
    assert_eq!(summary.stop_reason, StopReason::SolverFailed);
    assert_eq!(x, initial_values());
}

#[test]
fn matrix_free_steihaug_toint_converges() {
    let mut options = Options::new(Solver::SteihaugToint);
    options.log.enable = false;
    options.stop.max_iters = 30;
    options.stop.min_grad_max = 1e-9;
    let mut x = initial_values();
    let summary = optimize(&mut x, QuadraticOperator, &options);
    assert!(summary.succeeded(), "{:?}", summary.stop_reason);
    for (got, expected) in x.iter().zip([1.0, -2.0, 3.5]) {
        assert_relative_eq!(*got, expected, epsilon = 1e-6);
    }
}

#[test]
#[cfg(feature = "nalgebra")]
fn static_matrix_free_steihaug_toint_converges() {
    type V2 = Vector<f64, Static<2>>;
    type M2 = Matrix<f64, Static<2>>;

    struct StaticQuadratic;
    impl AccumulationFn<f64, Static<2>> for StaticQuadratic {
        fn eval(&self, x: &[f64], grad: Option<&mut V2>, h: Option<&mut M2>) -> Cost {
            assert!(h.is_none());
            if let Some(grad) = grad {
                grad.set_at(0, x[0] - 2.0);
                grad.set_at(1, x[1] + 1.0);
            }
            Cost::with_num_residuals(0.5 * ((x[0] - 2.0).powi(2) + (x[1] + 1.0).powi(2)), 2)
        }

        fn has_hessian_vector(&self) -> bool {
            true
        }

        fn hessian_vector(&self, _x: &[f64], vector: &[f64], out: &mut [f64]) -> bool {
            out.copy_from_slice(vector);
            true
        }
    }

    let mut options = Options::new(Solver::SteihaugToint);
    options.log.enable = false;
    options.stop.max_iters = 20;
    let mut x = <V2 as DenseVector<f64>>::zeros(2);
    let summary = optimize(&mut x, StaticQuadratic, &options);
    assert!(summary.succeeded(), "{:?}", summary.stop_reason);
    assert_relative_eq!(x.at(0), 2.0, epsilon = 1e-8);
    assert_relative_eq!(x.at(1), -1.0, epsilon = 1e-8);
}

#[test]
fn matrix_free_operator_matches_gradient_finite_difference() {
    let operator = QuadraticOperator;
    let x = [0.2, -0.5, 1.1];
    let direction = [0.3, -0.7, 0.2];
    let epsilon = 1e-6;
    let mut product = [0.0; 3];
    assert!(operator.hessian_vector(&x, &direction, &mut product));

    let mut plus = [0.0; 3];
    let mut minus = [0.0; 3];
    for i in 0..3 {
        plus[i] = x[i] + epsilon * direction[i];
        minus[i] = x[i] - epsilon * direction[i];
    }
    let mut grad_plus = <V as DenseVector<f64>>::zeros(3);
    let mut grad_minus = <V as DenseVector<f64>>::zeros(3);
    QuadraticOperator::gradient_and_cost(&plus, Some(&mut grad_plus));
    QuadraticOperator::gradient_and_cost(&minus, Some(&mut grad_minus));
    for (i, actual) in product.iter().enumerate() {
        let finite_difference = (grad_plus.at(i) - grad_minus.at(i)) / (2.0 * epsilon);
        assert_relative_eq!(*actual, finite_difference, epsilon = 1e-8);
    }
}
