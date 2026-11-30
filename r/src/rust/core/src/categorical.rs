//! Latent utility and prediction helpers for nominal categorical outcomes.

use crate::rng::{self, Rng};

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
