//! Contrast-space utilities for label-symmetric categorical models.
//!
//! The normalized Helmert basis is an orthonormal basis of the sum-to-zero
//! subspace. It gives the categorical model a coordinate representation whose
//! isotropic Gaussian prior is invariant to relabelling classes.

/// Construct the normalized Helmert contrast matrix H, stored row-major.
///
/// The returned vector has `k * (k - 1)` entries and satisfies
/// `H' H = I` and `H' 1 = 0`.
#[cfg(feature = "experimental")]
pub(crate) fn normalized_helmert(k: usize) -> Vec<f64> {
    assert!(k >= 2, "a categorical model needs at least two classes");
    let q = k - 1;
    let mut h = vec![0.0; k * q];
    for column in 0..q {
        let width = (column + 1) as f64;
        let norm = (width * (width + 1.0)).sqrt();
        for row in 0..=column {
            h[row * q + column] = 1.0 / norm;
        }
        h[(column + 1) * q + column] = -width / norm;
    }
    h
}

/// Project a class-space utility vector into preallocated contrast coordinates.
#[cfg(feature = "experimental")]
pub(crate) fn project_into(h: &[f64], k: usize, utilities: &[f64], out: &mut [f64]) {
    assert_eq!(utilities.len(), k);
    let q = k - 1;
    assert_eq!(out.len(), q);
    for (column, value) in out.iter_mut().enumerate() {
        *value = (0..k).map(|row| h[row * q + column] * utilities[row]).sum();
    }
}

#[cfg(all(test, feature = "experimental"))]
pub(crate) fn project(h: &[f64], k: usize, utilities: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; k - 1];
    project_into(h, k, utilities, &mut out);
    out
}

/// Lift contrast coordinates into a preallocated class-space vector.
#[cfg(feature = "experimental")]
pub(crate) fn lift_into(h: &[f64], k: usize, contrast: &[f64], out: &mut [f64]) {
    assert_eq!(contrast.len(), k - 1);
    assert_eq!(out.len(), k);
    let q = k - 1;
    for (row, value) in out.iter_mut().enumerate() {
        *value = (0..q)
            .map(|column| h[row * q + column] * contrast[column])
            .sum();
    }
}

/// Lift contrast coordinates into the sum-to-zero class-space subspace.
#[cfg(all(test, feature = "experimental"))]
pub(crate) fn lift(h: &[f64], k: usize, contrast: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; k];
    lift_into(h, k, contrast, &mut out);
    out
}

#[cfg(all(test, feature = "experimental"))]
mod tests {
    use super::*;

    #[test]
    fn normalized_helmert_is_orthonormal_and_sum_zero() {
        for k in 2..=8 {
            let h = normalized_helmert(k);
            let q = k - 1;
            for a in 0..q {
                let norm: f64 = (0..k).map(|row| h[row * q + a].powi(2)).sum();
                assert!((norm - 1.0).abs() < 1e-12);
                let sum: f64 = (0..k).map(|row| h[row * q + a]).sum();
                assert!(sum.abs() < 1e-12);
                for b in 0..a {
                    let dot: f64 = (0..k).map(|row| h[row * q + a] * h[row * q + b]).sum();
                    assert!(dot.abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn projection_and_lift_are_identity_on_contrasts() {
        for k in 2..=8 {
            let h = normalized_helmert(k);
            let contrast: Vec<f64> = (0..k - 1).map(|i| i as f64 - 0.5).collect();
            let utilities = lift(&h, k, &contrast);
            assert!(utilities.iter().sum::<f64>().abs() < 1e-12);
            let recovered = project(&h, k, &utilities);
            for (actual, expected) in recovered.iter().zip(&contrast) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn permuting_class_utilities_preserves_contrast_norm() {
        let k = 5;
        let h = normalized_helmert(k);
        let utilities = vec![-1.2, 0.3, 2.0, -0.5, -0.6];
        let permuted = vec![
            utilities[2],
            utilities[4],
            utilities[0],
            utilities[3],
            utilities[1],
        ];
        let a = project(&h, k, &utilities);
        let b = project(&h, k, &permuted);
        let norm = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
        assert!((norm(&a) - norm(&b)).abs() < 1e-12);
    }
}
