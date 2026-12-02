// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

//! Mirrors tests/cpp/robust_norms.cpp (dense parts): values and Jacobian scales
//! of every M-estimator, verified against numerical differentiation.

use approx::assert_relative_eq;
use tinyopt::diff::{Method, estimate_num_jac};
use tinyopt::losses::{
    arctan, arctan_with_scale, blake_zisserman, blake_zisserman_with_scale, cauchy,
    cauchy_with_scale, fair, fair_with_scale, geman_mcclure, geman_mcclure_with_scale, hampel,
    hampel_with_scale, huber, huber_with_scale, huberized_l1_l2, huberized_l1_l2_loss,
    huberized_l1_l2_loss_with_scale, huberized_l1_l2_with_scale, log_cosh, log_cosh_with_scale,
    pseudo_huber, pseudo_huber_with_scale, squared_l2, truncated, truncated_huber,
    truncated_huber_loss, truncated_huber_loss_with_scale, truncated_huber_with_scale,
    truncated_with_scale, tukey, tukey_with_scale, welsch, welsch_with_scale,
};

fn num_grad(f: impl Fn(&[f64]) -> f64, x: &[f64]) -> Vec<f64> {
    estimate_num_jac(x, &|xx: &[f64]| vec![f(xx)], Method::Central, 1e-6)
}

type ScalarLoss = fn(f64, f64) -> f64;
type ScalarLossWithScale = fn(f64, f64) -> (f64, f64);

const LOSSES: &[(&str, ScalarLoss, ScalarLossWithScale)] = &[
    ("truncated", truncated, truncated_with_scale),
    ("huber", huber, huber_with_scale),
    ("tukey", tukey, tukey_with_scale),
    ("arctan", arctan, arctan_with_scale),
    ("cauchy", cauchy, cauchy_with_scale),
    ("geman_mcclure", geman_mcclure, geman_mcclure_with_scale),
    (
        "blake_zisserman",
        blake_zisserman,
        blake_zisserman_with_scale,
    ),
    ("welsch", welsch, welsch_with_scale),
    ("pseudo_huber", pseudo_huber, pseudo_huber_with_scale),
    ("fair", fair, fair_with_scale),
    ("hampel", hampel, hampel_with_scale),
    ("log_cosh", log_cosh, log_cosh_with_scale),
];

fn check_scalar(name: &str, loss: ScalarLoss, with_scale: ScalarLossWithScale, th2: f64, n2: f64) {
    let (l, scale) = with_scale(n2, th2);
    assert_relative_eq!(l, loss(n2, th2), epsilon = 1e-12);
    // The returned scale is d loss / d n2.
    let num = num_grad(|x| loss(x[0], th2), &[n2]);
    assert_relative_eq!(scale, num[0], epsilon = 1e-5);
    let _ = name;
}

#[test]
fn scalar_inlier_and_outlier() {
    let th2 = 1.3_f64 * 1.3;
    for (name, loss, with_scale) in LOSSES {
        check_scalar(name, *loss, *with_scale, th2, 0.3);
        check_scalar(name, *loss, *with_scale, th2, 2.3 * 2.3);
        check_scalar(name, *loss, *with_scale, th2, 0.5);
    }
}

#[test]
fn vector_scales_match_numeric_jacobian() {
    let x = [0.1_f64, -0.2, -0.3, 0.4];
    let n2 = squared_l2(&x);
    for (name, loss, with_scale) in LOSSES {
        for th2 in [1.3_f64 * 1.3, 0.03 * 0.03] {
            let (l, scale) = with_scale(n2, th2);
            assert_relative_eq!(l, loss(n2, th2), epsilon = 1e-12);
            // Vector-loss Jacobian: d/dx loss(||x||²) = scale * 2x.
            let num = num_grad(|xx| loss(squared_l2(xx), th2), &x);
            for (i, n) in num.iter().enumerate() {
                assert_relative_eq!(scale * 2.0 * x[i], *n, epsilon = 1e-5, epsilon = 1e-5);
            }
            let _ = name;
        }
    }
}

#[test]
fn inlier_and_outlier_branches() {
    // th2 = 4, th = 2.
    assert_relative_eq!(huber(1.0_f64, 4.0), 1.0);
    let (l, s) = huber_with_scale(1.0, 4.0);
    assert_relative_eq!(l, 1.0);
    assert_relative_eq!(s, 1.0);
    let (l, s) = huber_with_scale(25.0, 4.0);
    assert_relative_eq!(l, 2.0 * 2.0 * 5.0 - 4.0);
    assert_relative_eq!(s, 0.4);

    assert_eq!(truncated(25.0_f64, 4.0), 4.0);
    assert_eq!(truncated_with_scale(25.0, 4.0), (4.0, 0.0));

    assert_eq!(tukey(25.0_f64, 4.0), 4.0);
    assert_eq!(tukey_with_scale(25.0, 4.0), (4.0, 0.0));
}

#[test]
fn truncated_huber_matches_cpp_branches_and_jacobians() {
    let c1_squared = 1.3_f64 * 1.3;
    let c2_squared = 2.6_f64 * 2.6;
    let c1 = 1.3_f64;
    let c2 = 2.6_f64;

    for n2 in [0.5_f64, 2.0, 10.0, 30.0] {
        let n = n2.sqrt();
        let (expected, expected_scale) = if n <= c1 {
            (n2, 1.0)
        } else if n <= c2 {
            (2.0 * c1 * n - c1_squared, c1 / n)
        } else {
            (2.0 * c1 * c2 - c1_squared, 0.0)
        };
        let (loss, scale) = huberized_l1_l2_with_scale(n2, c1_squared, c2_squared);
        assert_relative_eq!(loss, expected, epsilon = 1e-12);
        assert_relative_eq!(
            truncated_huber(n2, c1_squared, c2_squared),
            expected,
            epsilon = 1e-12
        );
        assert_relative_eq!(scale, expected_scale, epsilon = 1e-12);
        assert_relative_eq!(
            truncated_huber_with_scale(n2, c1_squared, c2_squared).1,
            expected_scale,
            epsilon = 1e-12
        );
        let numerical = num_grad(
            |value| huberized_l1_l2(value[0], c1_squared, c2_squared),
            &[n2],
        );
        assert_relative_eq!(scale, numerical[0], epsilon = 1e-5);
    }

    let x = [0.7_f64, 1.9];
    let (loss, scale) = huberized_l1_l2_loss_with_scale(&x, c1_squared, c2_squared);
    assert_relative_eq!(
        huberized_l1_l2_loss(&x, c1_squared, c2_squared),
        loss,
        epsilon = 1e-12
    );
    assert_relative_eq!(
        truncated_huber_loss(&x, c1_squared, c2_squared),
        loss,
        epsilon = 1e-12
    );
    assert_relative_eq!(
        truncated_huber_loss_with_scale(&x, c1_squared, c2_squared).0,
        loss,
        epsilon = 1e-12
    );
    let numerical = num_grad(
        |residual| huberized_l1_l2(squared_l2(residual), c1_squared, c2_squared),
        &x,
    );
    for (i, derivative) in numerical.iter().enumerate() {
        assert_relative_eq!(2.0 * scale * x[i], *derivative, epsilon = 1e-5);
    }
}
