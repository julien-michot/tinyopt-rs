// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

//! IC(0) factorization and preconditioned CG (`IncompleteCholesky` method).

use approx::assert_relative_eq;
use tinyopt::backend::{DenseVector, Dynamic, LinearSolverMethod, Matrix, zeros_vector};
use tinyopt::options::{LinearSolverOptions, PcgPreconditioner};
use tinyopt::sparse::{IncompleteCholesky, PcgTermination, SparseLinearSolvers, SparseMatrix};

fn chain_spd(n: usize) -> SparseMatrix<f64> {
    let mut triplets = Vec::new();
    for i in 0..n {
        triplets.push((i, i, 4.0));
        if i + 1 < n {
            triplets.push((i, i + 1, -1.0));
            triplets.push((i + 1, i, -1.0));
        }
    }
    SparseMatrix::from_triplets(n, n, &triplets)
}

fn grid_spd(n: usize) -> SparseMatrix<f64> {
    let mut triplets = Vec::new();
    for i in 0..n {
        for j in 0..n {
            let k = i * n + j;
            triplets.push((k, k, 4.0));
            if j + 1 < n {
                triplets.push((k, k + 1, -1.0));
                triplets.push((k + 1, k, -1.0));
            }
            if i + 1 < n {
                triplets.push((k, k + n, -1.0));
                triplets.push((k + n, k, -1.0));
            }
        }
    }
    SparseMatrix::from_triplets(n * n, n * n, &triplets)
}

fn fill_spd() -> SparseMatrix<f64> {
    SparseMatrix::from_triplets(
        3,
        3,
        &[
            (0, 0, 4.0),
            (1, 1, 4.0),
            (2, 2, 4.0),
            (1, 0, -1.0),
            (0, 1, -1.0),
            (2, 0, -1.0),
            (0, 2, -1.0),
        ],
    )
}

fn dense_solve(a: &SparseMatrix<f64>, b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let dense: Matrix<f64, Dynamic> = a.to_dense();
    let mut rhs = zeros_vector::<f64, Dynamic>(n);
    for (i, v) in b.iter().enumerate() {
        rhs.set_at(i, *v);
    }
    let x = tinyopt::backend::solve::<f64, Dynamic>(LinearSolverMethod::Ldlt, &dense, &rhs)
        .expect("dense solve");
    (0..n).map(|i| x.at(i)).collect()
}

#[test]
fn ic_is_exact_for_a_tridiagonal_matrix() {
    // A tridiagonal pattern has no fill, so IC(0) reproduces the full Cholesky.
    let n = 12;
    let a = chain_spd(n);
    let mut ic = IncompleteCholesky::<f64>::new();
    assert!(ic.compute(&a.to_lower()));
    assert!(ic.is_computed());

    let b: Vec<f64> = (0..n).map(|i| (i as f64) * 0.3 - 1.5).collect();
    let mut out = vec![0.0; n];
    ic.apply(&b, &mut out);
    let expected = dense_solve(&a, &b);
    for (got, want) in out.iter().zip(&expected) {
        assert_relative_eq!(*got, *want, epsilon = 1e-10);
    }
}

#[test]
fn ic_rejects_non_positive_pivots() {
    // Indefinite matrix (negative diagonal entry).
    let a = SparseMatrix::<f64>::from_triplets(2, 2, &[(0, 0, -1.0), (1, 1, 2.0)]);
    let mut ic = IncompleteCholesky::<f64>::new();
    assert!(!ic.compute(&a.to_lower()));
    assert!(!ic.is_computed());
}

#[test]
fn ic_with_fill_level_one_recovers_the_exact_cholesky_factor() {
    let a = fill_spd();
    let b = [1.0, -2.0, 3.0];
    let expected = dense_solve(&a, &b);
    let mut ic = IncompleteCholesky::<f64>::new();
    assert!(ic.compute_with_fill_level(&a, 1));
    let mut actual = vec![0.0; 3];
    ic.apply(&b, &mut actual);
    for (got, want) in actual.iter().zip(expected) {
        assert_relative_eq!(*got, want, epsilon = 1e-12);
    }
}

#[test]
fn modified_and_threshold_ic_build_positive_preconditioners() {
    let a = fill_spd();
    let b = [1.0, -2.0, 3.0];
    let mut modified = IncompleteCholesky::<f64>::new();
    assert!(modified.compute_modified(&a));
    let mut modified_result = vec![0.0; 3];
    modified.apply(&b, &mut modified_result);

    let mut threshold = IncompleteCholesky::<f64>::new();
    assert!(threshold.compute_threshold(&a, 1, 100.0));
    let mut threshold_result = vec![0.0; 3];
    threshold.apply(&b, &mut threshold_result);
    assert!(modified_result.iter().all(|value| value.is_finite()));
    assert!(threshold_result.iter().all(|value| value.is_finite()));
    assert_ne!(modified_result, threshold_result);
}

#[test]
fn pcg_uses_configured_ic_variants() {
    let a = fill_spd();
    let b = [1.0, -2.0, 3.0];
    let expected = dense_solve(&a, &b);
    let preconditioners = [
        PcgPreconditioner::Diagonal,
        PcgPreconditioner::IncompleteCholesky { fill_level: 1 },
        PcgPreconditioner::ModifiedIncompleteCholesky,
        PcgPreconditioner::ThresholdIncompleteCholesky {
            fill_level: 1,
            drop_tolerance: 0.1,
        },
    ];
    for pcg_preconditioner in preconditioners {
        let options = LinearSolverOptions {
            method: LinearSolverMethod::Pcg,
            pcg_preconditioner,
            ..Default::default()
        };
        let mut solver = SparseLinearSolvers::<f64>::new(options);
        assert!(solver.analyze(&a, 0));
        assert!(solver.compute(&a));
        let actual = solver.solve(&a, &b).expect("PCG solve");
        for (got, want) in actual.iter().zip(&expected) {
            assert_relative_eq!(*got, *want, epsilon = 1e-7);
        }
    }
}

#[test]
fn additive_schwarz_requires_block_layout_metadata() {
    let a = chain_spd(4);
    let options = LinearSolverOptions {
        method: LinearSolverMethod::Pcg,
        pcg_preconditioner: PcgPreconditioner::AdditiveSchwarz,
        ..Default::default()
    };
    let mut solver = SparseLinearSolvers::<f64>::new(options);
    assert!(!solver.analyze(&a, 0));
}

#[test]
fn two_level_additive_schwarz_requires_a_coarsenable_block_pair() {
    let a = chain_spd(3);
    let options = LinearSolverOptions {
        method: LinearSolverMethod::Pcg,
        pcg_preconditioner: PcgPreconditioner::TwoLevelAdditiveSchwarz,
        ..Default::default()
    };
    let mut solver = SparseLinearSolvers::<f64>::new(options);
    assert!(!solver.analyze_with_block_sizes(&a, 0, &[1, 2]));
}

#[test]
fn two_level_additive_schwarz_refreshes_coarse_values() {
    let mut full = chain_spd(4);
    let mut a = full.to_lower();
    let b = [1.0, -2.0, 3.0, 0.5];
    let options = LinearSolverOptions {
        method: LinearSolverMethod::Pcg,
        pcg_preconditioner: PcgPreconditioner::TwoLevelAdditiveSchwarz,
        pcg_tolerance: 1e-12,
        ..Default::default()
    };
    let mut solver = SparseLinearSolvers::<f64>::new(options);
    assert!(solver.analyze_with_block_sizes(&a, 0, &[1, 1, 1, 1]));
    assert!(solver.compute(&a));
    let actual = solver.solve(&a, &b).expect("initial two-level solve");
    let expected = dense_solve(&full, &b);
    for (got, want) in actual.iter().zip(&expected) {
        assert_relative_eq!(*got, *want, epsilon = 1e-10);
    }

    a.set_coeff(0, 0, 5.0);
    a.set_coeff(2, 2, 6.0);
    full.set_coeff(0, 0, 5.0);
    full.set_coeff(2, 2, 6.0);
    assert!(solver.compute(&a));
    let actual = solver.solve(&a, &b).expect("refreshed two-level solve");
    let expected = dense_solve(&full, &b);
    for (got, want) in actual.iter().zip(&expected) {
        assert_relative_eq!(*got, *want, epsilon = 1e-10);
    }
}

#[test]
fn preconditioned_cg_matches_ldlt_on_a_2d_laplacian() {
    let n = 20;
    let a = grid_spd(n);
    let dims = n * n;
    let b: Vec<f64> = (0..dims).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();
    let expected = dense_solve(&a, &b);

    let options = LinearSolverOptions {
        method: LinearSolverMethod::IncompleteCholesky,
        ..Default::default()
    };
    let mut solver = SparseLinearSolvers::<f64>::new(options);
    assert!(solver.analyze(&a, 0));
    assert!(solver.compute(&a));
    let x = solver.solve(&a, &b).expect("IC-PCG solve");
    assert_eq!(
        solver.last_pcg_termination(),
        Some(PcgTermination::Converged)
    );
    for (got, want) in x.iter().zip(&expected) {
        assert_relative_eq!(*got, *want, epsilon = 1e-7);
    }
}

#[test]
fn preconditioned_cg_handles_a_zero_right_hand_side() {
    let a = grid_spd(6);
    let options = LinearSolverOptions {
        method: LinearSolverMethod::IncompleteCholesky,
        ..Default::default()
    };
    let mut solver = SparseLinearSolvers::<f64>::new(options);
    assert!(solver.analyze(&a, 0));
    assert!(solver.compute(&a));
    let dims = a.nrows();
    let x = solver.solve(&a, &vec![0.0; dims]).expect("zero solve");
    assert_eq!(
        solver.last_pcg_termination(),
        Some(PcgTermination::Converged)
    );
    assert!(x.iter().all(|v| *v == 0.0));
}

#[test]
fn preconditioned_cg_reports_iteration_limit_without_convergence() {
    let a = grid_spd(5);
    let b: Vec<f64> = (0..a.nrows()).map(|i| (i as f64 * 0.7).sin()).collect();
    let options = LinearSolverOptions {
        method: LinearSolverMethod::IncompleteCholesky,
        pcg_tolerance: 1e-14,
        pcg_max_iters: 1,
        ..Default::default()
    };
    let mut solver = SparseLinearSolvers::<f64>::new(options);
    assert!(solver.analyze(&a, 0));
    assert!(solver.compute(&a));
    assert!(solver.solve(&a, &b).is_none());
    assert_eq!(
        solver.last_pcg_termination(),
        Some(PcgTermination::IterationLimit)
    );
}

#[test]
fn preconditioned_cg_with_a_schur_partition() {
    let a = grid_spd(10);
    let dims = a.nrows();
    let b: Vec<f64> = (0..dims).map(|i| (i as f64 * 0.25).sin()).collect();
    let expected = dense_solve(&a, &b);

    let options = LinearSolverOptions {
        method: LinearSolverMethod::IncompleteCholesky,
        ..Default::default()
    };
    let mut solver = SparseLinearSolvers::<f64>::new(options);
    assert!(solver.analyze(&a, 8));
    assert!(solver.compute(&a));
    let x = solver.solve(&a, &b).expect("Schur IC-PCG solve");
    for (got, want) in x.iter().zip(&expected) {
        assert_relative_eq!(*got, *want, epsilon = 1e-6);
    }
}

#[test]
fn schur_jacobi_pcg_preconditions_the_reduced_system() {
    let a = chain_spd(5);
    let b = [1.0, -2.0, 3.0, 0.5, 2.0];
    let expected = dense_solve(&a, &b);
    let options = LinearSolverOptions {
        method: LinearSolverMethod::Pcg,
        pcg_preconditioner: PcgPreconditioner::SchurJacobi,
        pcg_tolerance: 1e-12,
        ..Default::default()
    };
    let mut solver = SparseLinearSolvers::<f64>::new(options);

    assert!(!solver.analyze(&a, 2));
    assert!(!solver.analyze_with_block_sizes(&a, 0, &[2, 3]));
    assert!(solver.analyze_with_block_sizes(&a, 2, &[2, 3]));
    assert!(solver.compute(&a));
    let actual = solver.solve(&a, &b).expect("Schur-Jacobi PCG solve");

    assert_eq!(
        solver.last_pcg_termination(),
        Some(PcgTermination::Converged)
    );
    for (got, want) in actual.iter().zip(&expected) {
        assert_relative_eq!(*got, *want, epsilon = 1e-10);
    }
}
