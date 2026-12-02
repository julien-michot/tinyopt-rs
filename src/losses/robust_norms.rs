// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

//! Robust M-estimators, mirroring `tinyopt::losses::robust_norms`.
//!
//! Every loss is a function of the **squared** norm `n2` and of the **squared**
//! threshold `th2`. The `*_with_scale` variants additionally return the scale
//! to apply to the residual Jacobian, exactly like the C++ functions returning
//! `(loss, scale)` when passed `true`.

use crate::losses::norms::squared_l2;
use crate::math::sqrt;
use crate::real::Real;

/// Huber weight: `1` inside the threshold, `delta / ||x||` outside.
pub fn huber_weight<S: Real>(n2: S, delta: S) -> S {
    let delta2 = delta * delta;
    if n2 <= delta2 {
        S::one()
    } else {
        let floor = S::min_positive_value();
        delta / num_traits::Float::sqrt(if n2 > floor { n2 } else { floor })
    }
}

/// Huber loss value for a squared norm and a threshold `delta`.
pub fn huber_loss_value<S: Real>(n2: S, delta: S) -> S {
    let delta2 = delta * delta;
    if n2 <= delta2 {
        n2
    } else {
        let floor = S::min_positive_value();
        S::from_f64(2.0).expect("2 fits")
            * delta
            * num_traits::Float::sqrt(if n2 > floor { n2 } else { floor })
            - delta2
    }
}

/// Hard truncation: the loss is clipped at `th2`, the scale is `{0, 1}`.
pub fn truncated<S: Real>(n2: S, th2: S) -> S {
    if n2 <= th2 { n2 } else { th2 }
}

/// Hard truncation with its Jacobian scale.
pub fn truncated_with_scale<S: Real>(n2: S, th2: S) -> (S, S) {
    if n2 <= th2 {
        (n2, S::one())
    } else {
        (th2, S::zero())
    }
}

/// Huber loss on the squared norm.
pub fn huber<S: Real>(n2: S, th2: S) -> S {
    huber_with_scale(n2, th2).0
}

/// Huber loss and its Jacobian scale.
pub fn huber_with_scale<S: Real>(n2: S, th2: S) -> (S, S) {
    if n2 <= th2 {
        (n2, S::one())
    } else {
        let th = sqrt(th2);
        let n = sqrt(num_traits::Float::max(n2, S::zero()));
        let scale = num_traits::Float::max(S::min_positive_value(), th / n);
        (S::from_f64(2.0).expect("2 fits") * th * n - th2, scale)
    }
}

/// Tukey biweight loss (without the C++ `/6` factor, as in tinyopt).
pub fn tukey<S: Real>(n2: S, th2: S) -> S {
    tukey_with_scale(n2, th2).0
}

/// Tukey biweight loss and its Jacobian scale.
pub fn tukey_with_scale<S: Real>(n2: S, th2: S) -> (S, S) {
    if n2 <= th2 {
        let s = S::one() - n2 / th2;
        let l = th2 * (S::one() - s * s * s);
        let diff = th2 - n2;
        let scale = S::from_f64(3.0).expect("3 fits") * diff * diff / (th2 * th2);
        (l, scale)
    } else {
        (th2, S::zero())
    }
}

/// Arctan loss: `sqrt(th2) * atan(n2 / sqrt(th2))`.
pub fn arctan<S: Real>(n2: S, th2: S) -> S {
    arctan_with_scale(n2, th2).0
}

/// Arctan loss and its Jacobian scale.
pub fn arctan_with_scale<S: Real>(n2: S, th2: S) -> (S, S) {
    let th = sqrt(th2);
    let l = th * num_traits::Float::atan(n2 / th);
    let tmp = n2 * n2 / th2;
    let scale = num_traits::Float::max(S::min_positive_value(), S::one() / (tmp + S::one()));
    (l, scale)
}

/// Cauchy loss: `th2 * ln(1 + n2 / th2)`.
pub fn cauchy<S: Real>(n2: S, th2: S) -> S {
    cauchy_with_scale(n2, th2).0
}

/// Cauchy loss and its Jacobian scale.
pub fn cauchy_with_scale<S: Real>(n2: S, th2: S) -> (S, S) {
    let s = S::one() + n2 / th2;
    let l = th2 * num_traits::Float::ln(s);
    let scale = num_traits::Float::max(S::min_positive_value(), S::one() / s);
    (l, scale)
}

/// Geman-McClure loss: `n2 / (n2 + th2)`.
pub fn geman_mcclure<S: Real>(n2: S, th2: S) -> S {
    geman_mcclure_with_scale(n2, th2).0
}

/// Geman-McClure loss and its Jacobian scale.
pub fn geman_mcclure_with_scale<S: Real>(n2: S, th2: S) -> (S, S) {
    let e2 = n2 + th2;
    let l = n2 / e2;
    let scale = th2 / (e2 * e2);
    (l, scale)
}

/// Blake-Zisserman loss: `-ln(exp(-n2) + exp(-th2))`.
pub fn blake_zisserman<S: Real>(n2: S, th2: S) -> S {
    blake_zisserman_with_scale(n2, th2).0
}

/// Blake-Zisserman loss and its Jacobian scale.
pub fn blake_zisserman_with_scale<S: Real>(n2: S, th2: S) -> (S, S) {
    let epsilon = num_traits::Float::exp(-th2);
    let l = -num_traits::Float::ln(num_traits::Float::exp(-n2) + epsilon);
    let scale = S::one() / (epsilon * num_traits::Float::exp(n2) + S::one());
    (l, scale)
}

/// Welsch loss: `th2 * (1 - exp(-n2 / th2))`.
pub fn welsch<S: Real>(n2: S, th2: S) -> S {
    welsch_with_scale(n2, th2).0
}

/// Welsch loss and its Jacobian scale.
pub fn welsch_with_scale<S: Real>(n2: S, th2: S) -> (S, S) {
    let scale = num_traits::Float::exp(-n2 / th2);
    (th2 * (S::one() - scale), scale)
}

/// Pseudo-Huber loss: `2 * th2 * (sqrt(1 + n2 / th2) - 1)`.
pub fn pseudo_huber<S: Real>(n2: S, th2: S) -> S {
    pseudo_huber_with_scale(n2, th2).0
}

/// Pseudo-Huber loss and its Jacobian scale.
pub fn pseudo_huber_with_scale<S: Real>(n2: S, th2: S) -> (S, S) {
    let root = sqrt(S::one() + n2 / th2);
    let two = S::from_f64(2.0).expect("2 fits");
    (two * th2 * (root - S::one()), S::one() / root)
}

/// Fair loss.
pub fn fair<S: Real>(n2: S, th2: S) -> S {
    fair_with_scale(n2, th2).0
}

/// Fair loss and its Jacobian scale.
pub fn fair_with_scale<S: Real>(n2: S, th2: S) -> (S, S) {
    let c = sqrt(th2);
    let r = sqrt(n2);
    let two = S::from_f64(2.0).expect("2 fits");
    let l = two * c * (r - c * num_traits::Float::ln(S::one() + r / c));
    let scale = c / (c + r);
    (l, scale)
}

/// Truncated Huber (Huberized L1-L2) loss over the squared norm `n2`.
///
/// The squared thresholds are `c1_squared` and `c2_squared`, with
/// `c1_squared <= c2_squared`.
pub fn huberized_l1_l2<S: Real>(n2: S, c1_squared: S, c2_squared: S) -> S {
    huberized_l1_l2_with_scale(n2, c1_squared, c2_squared).0
}

/// Truncated Huber loss and its Jacobian scale.
///
/// The loss is quadratic below `c1`, linear from `c1` to `c2`, and constant
/// above `c2`. The returned scale is the derivative with respect to `n2`.
pub fn huberized_l1_l2_with_scale<S: Real>(n2: S, c1_squared: S, c2_squared: S) -> (S, S) {
    let two = S::from_f64(2.0).expect("2 fits");
    let c1 = sqrt(c1_squared);
    let c2 = sqrt(c2_squared);
    let n = sqrt(n2);
    if n <= c1 {
        (n2, S::one())
    } else if n <= c2 {
        (two * c1 * n - c1_squared, c1 / n)
    } else {
        (two * c1 * c2 - c1_squared, S::zero())
    }
}

/// Alias for [`huberized_l1_l2`], matching C++ `TruncatedHuber`.
pub fn truncated_huber<S: Real>(n2: S, c1_squared: S, c2_squared: S) -> S {
    huberized_l1_l2(n2, c1_squared, c2_squared)
}

/// Alias for [`huberized_l1_l2_with_scale`], matching C++ `TruncatedHuber`.
pub fn truncated_huber_with_scale<S: Real>(n2: S, c1_squared: S, c2_squared: S) -> (S, S) {
    huberized_l1_l2_with_scale(n2, c1_squared, c2_squared)
}

/// Hampel loss using thresholds `a`, `b = 2a`, and `c = 3a`.
pub fn hampel<S: Real>(n2: S, th2: S) -> S {
    hampel_with_scale(n2, th2).0
}

/// Hampel loss and its Jacobian scale.
pub fn hampel_with_scale<S: Real>(n2: S, th2: S) -> (S, S) {
    let r = sqrt(n2);
    let a = sqrt(th2);
    let b = S::from_f64(2.0).expect("2 fits") * a;
    let c = S::from_f64(3.0).expect("3 fits") * a;
    if r <= a {
        (n2, S::one())
    } else if r <= b {
        (S::from_f64(2.0).expect("2 fits") * a * r - th2, a / r)
    } else if r <= c {
        let two = S::from_f64(2.0).expect("2 fits");
        let c_minus_b = c - b;
        let middle = S::from_f64(2.0).expect("2 fits") * a * b - th2;
        let l = middle + (a / c_minus_b) * (two * c * (r - b) - (r * r - b * b));
        let scale = a * (c - r) / (r * c_minus_b);
        (l, scale)
    } else {
        let two = S::from_f64(2.0).expect("2 fits");
        let c_minus_b = c - b;
        let middle = two * a * b - th2;
        let loss_at_c = middle + (a / c_minus_b) * (two * c * (c - b) - (c * c - b * b));
        (loss_at_c, S::zero())
    }
}

/// Log-cosh loss: `2 * th2 * log(cosh(sqrt(n2 / th2)))`.
pub fn log_cosh<S: Real>(n2: S, th2: S) -> S {
    log_cosh_with_scale(n2, th2).0
}

/// Log-cosh loss and its Jacobian scale.
pub fn log_cosh_with_scale<S: Real>(n2: S, th2: S) -> (S, S) {
    let r = sqrt(n2);
    let c = sqrt(th2);
    let z = r / c;
    let two = S::from_f64(2.0).expect("2 fits");
    let cosh_z = num_traits::Float::cosh(z);
    let l = two * th2 * num_traits::Float::ln(cosh_z);
    let scale = if r > S::epsilon() {
        c * num_traits::Float::tanh(z) / r
    } else {
        S::one()
    };
    (l, scale)
}

/// Barron (CVPR19) robust loss with shape parameter `alpha`.
pub fn barron<S: Real>(n2: S, th2: S, alpha: S) -> S {
    barron_with_scale(n2, th2, alpha).0
}

/// Barron (CVPR19) loss and its Jacobian scale.
pub fn barron_with_scale<S: Real>(n2: S, th2: S, alpha: S) -> (S, S) {
    let two = S::from_f64(2.0).expect("2 fits");
    if alpha == two {
        (n2 / th2, S::one() / th2)
    } else if alpha == S::zero() {
        let l = num_traits::Float::ln(S::one() + n2 / th2);
        let scale = S::one() / (th2 + n2);
        (l, scale)
    } else {
        let abs_diff = num_traits::Float::abs(alpha - two);
        let base = S::one() + n2 / (th2 * abs_diff);
        let exponent = alpha / two;
        let factor = abs_diff / alpha;
        let l = factor * (num_traits::Float::powf(base, exponent) - S::one());
        let scale = (alpha / (two * th2)) * num_traits::Float::powf(base, exponent - S::one());
        (l, scale)
    }
}

macro_rules! vector_loss {
    ($name:ident, $scalar:ident) => {
        /// Vector-residual variant, using the squared L2 norm of `x`.
        pub fn $name<S: Real>(x: &[S], th2: S) -> S {
            $scalar(squared_l2(x), th2)
        }
    };
    ($name:ident, $scalar:ident, jac) => {
        /// Vector-residual variant returning the loss and the Jacobian scale.
        pub fn $name<S: Real>(x: &[S], th2: S) -> (S, S) {
            $scalar(squared_l2(x), th2)
        }
    };
}

vector_loss!(truncated_loss, truncated);
vector_loss!(truncated_loss_with_scale, truncated_with_scale, jac);
vector_loss!(huber_loss, huber);
vector_loss!(huber_loss_with_scale, huber_with_scale, jac);
vector_loss!(tukey_loss, tukey);
vector_loss!(tukey_loss_with_scale, tukey_with_scale, jac);
vector_loss!(arctan_loss, arctan);
vector_loss!(arctan_loss_with_scale, arctan_with_scale, jac);
vector_loss!(cauchy_loss, cauchy);
vector_loss!(cauchy_loss_with_scale, cauchy_with_scale, jac);
vector_loss!(geman_mcclure_loss, geman_mcclure);
vector_loss!(geman_mcclure_loss_with_scale, geman_mcclure_with_scale, jac);
vector_loss!(blake_zisserman_loss, blake_zisserman);
vector_loss!(
    blake_zisserman_loss_with_scale,
    blake_zisserman_with_scale,
    jac
);
vector_loss!(welsch_loss, welsch);
vector_loss!(welsch_loss_with_scale, welsch_with_scale, jac);
vector_loss!(pseudo_huber_loss, pseudo_huber);
vector_loss!(pseudo_huber_loss_with_scale, pseudo_huber_with_scale, jac);
vector_loss!(fair_loss, fair);
vector_loss!(fair_loss_with_scale, fair_with_scale, jac);
/// Vector-residual Huberized L1-L2 loss using the squared L2 norm of `x`.
pub fn huberized_l1_l2_loss<S: Real>(x: &[S], c1_squared: S, c2_squared: S) -> S {
    huberized_l1_l2(squared_l2(x), c1_squared, c2_squared)
}

/// Vector-residual Huberized L1-L2 loss and its Jacobian scale.
pub fn huberized_l1_l2_loss_with_scale<S: Real>(x: &[S], c1_squared: S, c2_squared: S) -> (S, S) {
    huberized_l1_l2_with_scale(squared_l2(x), c1_squared, c2_squared)
}

/// Alias for [`huberized_l1_l2_loss`], matching C++ `TruncatedHuberLoss`.
pub fn truncated_huber_loss<S: Real>(x: &[S], c1_squared: S, c2_squared: S) -> S {
    huberized_l1_l2_loss(x, c1_squared, c2_squared)
}

/// Alias for [`huberized_l1_l2_loss_with_scale`], matching C++ `TruncatedHuberLoss`.
pub fn truncated_huber_loss_with_scale<S: Real>(x: &[S], c1_squared: S, c2_squared: S) -> (S, S) {
    huberized_l1_l2_loss_with_scale(x, c1_squared, c2_squared)
}
vector_loss!(hampel_loss, hampel);
vector_loss!(hampel_loss_with_scale, hampel_with_scale, jac);
vector_loss!(log_cosh_loss, log_cosh);
vector_loss!(log_cosh_loss_with_scale, log_cosh_with_scale, jac);

/// Vector-residual Barron (CVPR19) loss.
pub fn barron_loss<S: Real>(x: &[S], th2: S, alpha: S) -> S {
    barron(squared_l2(x), th2, alpha)
}

/// Vector-residual Barron (CVPR19) loss and Jacobian scale.
pub fn barron_loss_with_scale<S: Real>(x: &[S], th2: S, alpha: S) -> (S, S) {
    barron_with_scale(squared_l2(x), th2, alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn huber_branches() {
        // Inlier.
        assert_eq!(huber(1.0_f64, 4.0), 1.0);
        assert_eq!(huber_with_scale(1.0, 4.0), (1.0, 1.0));
        // Outlier: n2 = 25, th2 = 4 -> 2*2*5 - 4 = 16, scale = 2/5.
        let (l, s) = huber_with_scale(25.0, 4.0);
        assert_relative_eq!(l, 16.0);
        assert_relative_eq!(s, 0.4);
    }

    #[test]
    fn huber_weight_and_value() {
        assert_eq!(huber_weight(1.0_f64, 2.0), 1.0);
        assert_relative_eq!(huber_weight(9.0, 2.0), 2.0 / 3.0);
        assert_eq!(huber_loss_value(1.0_f64, 2.0), 1.0);
        assert_relative_eq!(huber_loss_value(9.0, 2.0), 2.0 * 2.0 * 3.0 - 4.0);
    }

    #[test]
    fn tukey_branches() {
        let (l, s) = tukey_with_scale(1.0_f64, 4.0);
        // s = 1 - 1/4 = 0.75, l = 4*(1 - 0.75³) = 2.3125
        assert_relative_eq!(l, 2.3125);
        assert_relative_eq!(s, 3.0 * 9.0 / 16.0);
        assert_eq!(tukey_with_scale(9.0, 4.0), (4.0, 0.0));
    }

    #[test]
    fn other_losses_values() {
        assert_relative_eq!(truncated(9.0_f64, 4.0), 4.0);
        assert_eq!(truncated(3.0_f64, 4.0), 3.0);

        // Arctan: th = 2, l = 2 * atan(9/2).
        assert_relative_eq!(arctan(9.0_f64, 4.0), 2.0 * (4.5_f64).atan());

        // Cauchy: th2 * ln(1 + n2/th2) = 4 * ln(1 + 9/4).
        assert_relative_eq!(cauchy(9.0_f64, 4.0), 4.0 * (1.0 + 2.25_f64).ln());

        // Geman-McClure: 9 / 13.
        assert_relative_eq!(geman_mcclure(9.0_f64, 4.0), 9.0 / 13.0);

        // Blake-Zisserman: -ln(e^-9 + e^-4).
        let expected = -((-9.0_f64).exp() + (-4.0_f64).exp()).ln();
        assert_relative_eq!(blake_zisserman(9.0_f64, 4.0), expected);
    }

    #[test]
    fn vector_losses_use_squared_norm() {
        let x = [3.0_f64, 4.0];
        // ||x||² = 25, th2 = 4 -> same as the scalar outlier case.
        assert_relative_eq!(huber_loss(&x, 4.0), 16.0);
        assert_relative_eq!(cauchy_loss(&x, 4.0), cauchy(25.0, 4.0));
        assert_relative_eq!(tukey_loss(&x, 4.0), tukey(25.0, 4.0));
    }

    fn check_scale(name: &str, loss: fn(f64, f64) -> f64, with_scale: fn(f64, f64) -> (f64, f64)) {
        let n2 = 1.7_f64;
        let th2 = 2.3_f64;
        let (_, scale) = with_scale(n2, th2);
        let h = 1e-6;
        let numerical = (loss(n2 + h, th2) - loss(n2 - h, th2)) / (2.0 * h);
        if (scale - numerical).abs() > 1e-6 {
            panic!("{name}: scale={scale}, numerical={numerical}");
        }
    }

    #[test]
    fn new_robust_loss_scales_match_derivatives() {
        check_scale("welsch", welsch, welsch_with_scale);
        check_scale("pseudo_huber", pseudo_huber, pseudo_huber_with_scale);
        check_scale("fair", fair, fair_with_scale);
        check_scale("hampel", hampel, hampel_with_scale);
        check_scale("log_cosh", log_cosh, log_cosh_with_scale);
    }

    #[test]
    fn truncated_huber_branches_and_scales() {
        let c1_squared = 1.3_f64 * 1.3;
        let c2_squared = 2.6_f64 * 2.6;
        let c1 = 1.3_f64;
        let c2 = 2.6_f64;
        for n2 in [0.5_f64, 2.0, 10.0, 30.0] {
            let n = n2.sqrt();
            let expected = if n <= c1 {
                n2
            } else if n <= c2 {
                2.0 * c1 * n - c1_squared
            } else {
                2.0 * c1 * c2 - c1_squared
            };
            let expected_scale = if n <= c1 {
                1.0
            } else if n <= c2 {
                c1 / n
            } else {
                0.0
            };
            let (loss, scale) = huberized_l1_l2_with_scale(n2, c1_squared, c2_squared);
            assert_relative_eq!(loss, expected, epsilon = 1e-12);
            assert_relative_eq!(scale, expected_scale, epsilon = 1e-12);
            assert_relative_eq!(
                truncated_huber(n2, c1_squared, c2_squared),
                loss,
                epsilon = 1e-12
            );
            assert_relative_eq!(
                truncated_huber_with_scale(n2, c1_squared, c2_squared).1,
                scale,
                epsilon = 1e-12
            );
        }
    }

    #[test]
    fn barron_shape_and_vector_loss() {
        let (l, s) = barron_with_scale(9.0_f64, 4.0, 2.0);
        assert_relative_eq!(l, 2.25);
        assert_relative_eq!(s, 0.25);

        let (l0, s0) = barron_with_scale(9.0_f64, 4.0, 0.0);
        assert_relative_eq!(l0, (1.0 + 9.0 / 4.0_f64).ln());
        assert_relative_eq!(s0, 1.0 / 13.0);

        assert_relative_eq!(
            barron_loss_with_scale(&[3.0_f64, 4.0], 4.0, 1.0).0,
            barron(25.0, 4.0, 1.0)
        );
    }
}
