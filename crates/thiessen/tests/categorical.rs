#![cfg(feature = "experimental")]

use thiessen::{Config, Data, Outcome, Sampler};

#[test]
fn categorical_sampler_runs_a_vector_latent_sweep() {
    let x = Data::new(vec![0.0, 0.1, 0.8, 0.9, 0.2, 0.7], 6, 1).unwrap();
    let y = vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0];
    let config = Config::new()
        .with_outcome(Outcome::categorical(3))
        .with_m(3)
        .with_burn_in(0)
        .with_draws(1);
    let mut sampler = Sampler::new(&config, &x, &y, 41).unwrap();
    sampler.step();
}

#[test]
fn categorical_posterior_exposes_class_probabilities() {
    let x = Data::new(vec![0.0, 0.2, 0.8, 1.0], 4, 1).unwrap();
    let y = vec![0.0, 1.0, 2.0, 2.0];
    let config = Config::new()
        .with_outcome(Outcome::categorical(3))
        .with_m(2)
        .with_burn_in(0)
        .with_draws(4);
    let mut sampler = Sampler::new(&config, &x, &y, 42).unwrap();
    for _ in 0..4 {
        sampler.step();
        sampler.keep();
    }
    let fitted = sampler.finish().unwrap();
    let probabilities = fitted.predict_category_probabilities(&x).unwrap();
    let draws = fitted.predict_categorical_probability_draws(&x).unwrap();
    assert_eq!(draws.len(), 4);
    for row in 0..x.n_rows() {
        for class in 0..3 {
            let mean = draws.iter().map(|draw| draw[row][class]).sum::<f64>() / 4.0;
            assert!((mean - probabilities[row][class]).abs() < 1e-14);
        }
    }
    assert_eq!(probabilities.len(), x.n_rows());
    assert!(probabilities
        .iter()
        .all(|row| { row.len() == 3 && (row.iter().sum::<f64>() - 1.0).abs() < 1e-12 }));
    assert!(probabilities
        .iter()
        .flat_map(|row| row.iter())
        .all(|probability| (0.0..=1.0).contains(probability)));
}

#[test]
fn streamed_categorical_probabilities_match_saved_draws() {
    let x = Data::new(vec![0.0, 0.2, 0.8, 1.0], 4, 1).unwrap();
    let y = vec![0.0, 1.0, 2.0, 2.0];
    let config = Config::new()
        .with_outcome(Outcome::categorical(3))
        .with_m(3);
    let mut full = Sampler::new(&config, &x, &y, 42).unwrap();
    let mut streamed = Sampler::new(&config, &x, &y, 42).unwrap();
    streamed.predict_during_sampling(&x, 0).unwrap();
    for _ in 0..5 {
        full.step();
        streamed.step();
        full.keep();
        streamed.keep();
    }

    assert_eq!(streamed.n_kept(), 0);
    let (sums, count) = streamed.streamed_probabilities().unwrap();
    let probabilities = full
        .finish()
        .unwrap()
        .predict_category_probabilities(&x)
        .unwrap();
    assert_eq!(count, 5);
    for (sum, expected) in sums.iter().zip(probabilities) {
        for (&sum, expected) in sum.iter().zip(expected) {
            assert!((sum / count as f64 - expected).abs() < 1e-14);
        }
    }
}

#[test]
fn streamed_two_category_probabilities_match_saved_draws() {
    let x = Data::new(vec![0.0, 0.2, 0.8, 1.0], 4, 1).unwrap();
    let y = vec![0.0, 0.0, 1.0, 1.0];
    let config = Config::new()
        .with_outcome(Outcome::categorical(2))
        .with_m(3);
    let mut full = Sampler::new(&config, &x, &y, 42).unwrap();
    let mut streamed = Sampler::new(&config, &x, &y, 42).unwrap();
    streamed.predict_during_sampling(&x, 0).unwrap();
    for _ in 0..5 {
        full.step();
        streamed.step();
        full.keep();
        streamed.keep();
    }
    let (sums, count) = streamed.streamed_probabilities().unwrap();
    let probabilities = full
        .finish()
        .unwrap()
        .predict_category_probabilities(&x)
        .unwrap();
    for (sum, expected) in sums.iter().zip(probabilities) {
        for (&sum, expected) in sum.iter().zip(expected) {
            assert!((sum / count as f64 - expected).abs() < 1e-14);
        }
    }
}
