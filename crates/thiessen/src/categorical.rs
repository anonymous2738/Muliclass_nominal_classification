//! Latent-utility updates for the label-symmetric categorical model.
//!
//! The class utilities have independent unit-variance errors. Conditional on
//! the other coordinates, the observed winner is a univariate standard normal
//! truncated above the largest losing utility; each losing coordinate is
//! truncated below the current winner.

use crate::rng::{self, Rng};

/// Update one observation's latent utilities in a randomized coordinate order.
#[cfg(feature = "experimental")]
pub(crate) fn update_utilities(
    utilities: &mut [f64],
    mean: &[f64],
    label: usize,
    rng: &mut Rng,
    order: &mut [usize],
) {
    assert_eq!(utilities.len(), mean.len());
    assert!(label < utilities.len());
    let k = utilities.len();
    assert_eq!(order.len(), k);
    for (index, item) in order.iter_mut().enumerate() {
        *item = index;
    }
    for index in (1..k).rev() {
        let selected = (rng::uniform(rng) * (index + 1) as f64) as usize;
        order.swap(index, selected.min(index));
    }
    for &coordinate in order.iter() {
        if coordinate == label {
            let lower = (0..k)
                .filter(|&other| other != label)
                .map(|other| utilities[other])
                .fold(f64::NEG_INFINITY, f64::max);
            utilities[label] =
                mean[label] + rng::truncated_standard_normal_above(lower - mean[label], rng);
        } else {
            utilities[coordinate] = mean[coordinate]
                - rng::truncated_standard_normal_above(mean[coordinate] - utilities[label], rng);
        }
    }
}

/// Estimate probabilities under the identity-noise argmax rule.
#[cfg(feature = "experimental")]
pub(crate) fn choice_probabilities_into(
    mean: &[f64],
    simulations: usize,
    rng: &mut Rng,
    probabilities: &mut [f64],
) {
    assert_eq!(probabilities.len(), mean.len());
    probabilities.fill(0.0);
    for _ in 0..simulations {
        let (&first, rest) = mean
            .split_first()
            .expect("categorical model needs at least one class");
        let mut maximum = first + rng::standard_normal(rng);
        let mut winner = 0;
        for (index, &location) in rest.iter().enumerate() {
            let utility = location + rng::standard_normal(rng);
            if !utility.total_cmp(&maximum).is_lt() {
                maximum = utility;
                winner = index + 1;
            }
        }
        probabilities[winner] += 1.0;
    }
    let scale = 1.0 / simulations as f64;
    probabilities
        .iter_mut()
        .for_each(|probability| *probability *= scale);
}

#[cfg(all(test, feature = "experimental"))]
mod tests {
    use super::*;
    use crate::rng::chain_rng;

    #[test]
    fn streaming_choice_matches_buffered_draws_and_rng() {
        let cases = [
            vec![0.0, 0.0, 0.0],
            vec![-5.0, 1.0, 3.0, 0.2, -0.5],
            vec![f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY],
            vec![f64::NAN, -0.0, 0.0, f64::NAN],
        ];
        for mean in cases {
            for simulations in [0, 1, 32, 2048] {
                let mut reference_rng = chain_rng(39);
                let mut actual_rng = reference_rng.clone();
                let mut expected = vec![0.0; mean.len()];
                let mut utilities = vec![0.0; mean.len()];
                for _ in 0..simulations {
                    for (utility, &location) in utilities.iter_mut().zip(&mean) {
                        *utility = location + rng::standard_normal(&mut reference_rng);
                    }
                    let winner = utilities
                        .iter()
                        .enumerate()
                        .max_by(|(_, left), (_, right)| left.total_cmp(right))
                        .unwrap()
                        .0;
                    expected[winner] += 1.0;
                }
                let scale = 1.0 / simulations as f64;
                expected.iter_mut().for_each(|p| *p *= scale);
                let mut actual = vec![0.0; mean.len()];
                choice_probabilities_into(&mean, simulations, &mut actual_rng, &mut actual);
                for (a, b) in actual.iter().zip(&expected) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                assert_eq!(
                    rng::uniform(&mut actual_rng).to_bits(),
                    rng::uniform(&mut reference_rng).to_bits()
                );
            }
        }
    }

    #[test]
    fn update_preserves_the_observed_winner() {
        let mut rng = chain_rng(23);
        let mean = [0.4, -0.2, 0.1, 0.0];
        let mut utilities = [0.0; 4];
        for label in 0..4 {
            let mut order = vec![0; mean.len()];
            for _ in 0..200 {
                update_utilities(&mut utilities, &mean, label, &mut rng, &mut order);
                let winner = utilities
                    .iter()
                    .enumerate()
                    .max_by(|(_, left), (_, right)| left.total_cmp(right))
                    .map(|(index, _)| index);
                assert_eq!(winner, Some(label));
            }
        }
    }
}
