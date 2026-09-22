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
        .with_draws(1);
    let mut sampler = Sampler::new(&config, &x, &y, 42).unwrap();
    sampler.step();
    sampler.keep();
    let fitted = sampler.finish().unwrap();
    let probabilities = fitted.predict_category_probabilities(&x).unwrap();
    assert_eq!(probabilities.len(), x.n_rows());
    assert!(probabilities
        .iter()
        .all(|row| { row.len() == 3 && (row.iter().sum::<f64>() - 1.0).abs() < 1e-12 }));
    assert!(probabilities
        .iter()
        .flat_map(|row| row.iter())
        .all(|probability| (0.0..=1.0).contains(probability)));
}
