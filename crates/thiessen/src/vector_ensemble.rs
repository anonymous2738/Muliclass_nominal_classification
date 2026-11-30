//! Shared-tessellation ensemble with vector-valued cell outputs.
//!
//! This is the contrast-space mean path for the nominal categorical model.
//! Each tessellation has one geometric partition and a `(K - 1)`-vector per
//! occupied cell. The cell coordinates are conditionally independent under
//! the isotropic Gaussian prior, while the partition is shared across them.

use crate::data::Data;
use crate::maths;
use crate::moves::{self, Prior};
use crate::rng::{self, Rng};
use crate::tessellation::{Assignment, Tessellation};

#[derive(Debug, Clone)]
pub(crate) struct VectorEnsemble {
    prior: Prior,
    width: usize,
    tessellations: Vec<Tessellation>,
    assignments: Vec<Assignment>,
    values: Vec<Vec<f64>>,
    total: Vec<f64>,
    sigma_mu_sq: f64,
}

#[derive(Default)]
struct CellStats {
    counts: Vec<usize>,
    sums: Vec<f64>,
}

impl CellStats {
    fn reset(&mut self, b: usize, width: usize) {
        self.counts.resize(b, 0);
        self.counts.fill(0);
        self.sums.resize(b * width, 0.0);
        self.sums.fill(0.0);
    }

    fn accumulate(&mut self, cells: &[usize], residuals: &[f64], b: usize, width: usize) {
        self.reset(b, width);
        for (i, &cell) in cells.iter().enumerate() {
            self.counts[cell] += 1;
            for coordinate in 0..width {
                self.sums[cell * width + coordinate] += residuals[i * width + coordinate];
            }
        }
    }

    fn log_marginal(&self, width: usize, sigma_mu_sq: f64) -> f64 {
        self.counts
            .iter()
            .enumerate()
            .map(|(cell, &count)| {
                let denominator = 1.0 + count as f64 * sigma_mu_sq;
                let fit: f64 = (0..width)
                    .map(|coordinate| {
                        let sum = self.sums[cell * width + coordinate];
                        sigma_mu_sq * sum * sum / denominator
                    })
                    .sum();
                -(width as f64) * 0.5 * maths::ln(denominator) + 0.5 * fit
            })
            .sum()
    }
}

impl VectorEnsemble {
    pub(crate) fn new(
        prior: Prior,
        x: &Data,
        tessellations: usize,
        width: usize,
        sigma_mu_sq: f64,
        rng: &mut Rng,
    ) -> Self {
        assert!(width > 0);
        let structures: Vec<Tessellation> = (0..tessellations)
            .map(|_| {
                let dim = prior.initial_dim(rng);
                Tessellation {
                    centres: vec![prior.coordinate(dim, rng)],
                    dims: vec![dim],
                    mus: vec![0.0],
                    betas: Vec::new(),
                    tau: None,
                }
            })
            .collect();
        let assignments = structures
            .iter()
            .map(|t| Assignment::full(x, t, &prior.geometry))
            .collect();
        let values = structures
            .iter()
            .map(|t| vec![0.0; t.n_cells() * width])
            .collect();
        Self {
            prior,
            width,
            tessellations: structures,
            assignments,
            values,
            total: vec![0.0; x.n_rows() * width],
            sigma_mu_sq,
        }
    }

    pub(crate) fn from_tessellations(
        prior: Prior,
        x: &Data,
        tessellations: Vec<Tessellation>,
        width: usize,
        sigma_mu_sq: f64,
    ) -> Self {
        assert!(width > 0);
        let assignments = tessellations
            .iter()
            .map(|t| Assignment::full(x, t, &prior.geometry))
            .collect();
        let values = tessellations
            .iter()
            .map(|t| vec![0.0; t.n_cells() * width])
            .collect();
        Self {
            prior,
            width,
            tessellations,
            assignments,
            values,
            total: vec![0.0; x.n_rows() * width],
            sigma_mu_sq,
        }
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    pub(crate) fn total(&self) -> &[f64] {
        &self.total
    }

    pub(crate) fn tessellations(&self) -> &[Tessellation] {
        &self.tessellations
    }

    pub(crate) fn values(&self) -> &[Vec<f64>] {
        &self.values
    }

    /// Gibbs-update all vector cell outputs for fixed shared partitions.
    /// Structural proposals are deliberately kept at the enclosing sampler
    /// boundary so every contrast coordinate sees exactly the same geometry.
    pub(crate) fn sweep(&mut self, x: &Data, response: &[f64], rng: &mut Rng) {
        let n = x.n_rows();
        assert_eq!(response.len(), n * self.width);
        let mut residuals = vec![0.0; n * self.width];
        let mut proposal_tessellation = Tessellation::empty();
        let mut proposal_assignment = Assignment::default();
        let mut keys = Vec::new();
        let mut current_stats = CellStats::default();
        let mut proposed_stats = CellStats::default();
        for j in 0..self.tessellations.len() {
            let current = &self.tessellations[j];
            let cells = &self.assignments[j].cells;
            let b = self.tessellations[j].n_cells();
            current_stats.reset(b, self.width);
            for i in 0..n {
                let cell = cells[i];
                current_stats.counts[cell] += 1;
                for coordinate in 0..self.width {
                    let row_index = i * self.width + coordinate;
                    let cell_index = cell * self.width + coordinate;
                    self.total[row_index] -= self.values[j][cell_index];
                    let residual = response[row_index] - self.total[row_index];
                    residuals[row_index] = residual;
                    current_stats.sums[cell_index] += residual;
                }
            }
            let selected = moves::select(current, &self.prior, rng);
            let proposal = moves::propose(
                selected,
                current,
                &self.prior,
                rng,
                &mut proposal_tessellation,
            );
            self.assignments[j].updated_into(
                x,
                &proposal_tessellation,
                proposal.delta,
                &self.prior.geometry,
                &mut keys,
                &mut proposal_assignment,
            );
            proposed_stats.accumulate(
                &proposal_assignment.cells,
                &residuals,
                proposal_tessellation.n_cells(),
                self.width,
            );
            let current_log = current_stats.log_marginal(self.width, self.sigma_mu_sq);
            let proposed_log = proposed_stats.log_marginal(self.width, self.sigma_mu_sq);
            let log_alpha = proposed_log - current_log
                + proposal.log_structure_ratio
                + moves::log_selection_ratio(
                    selected,
                    current,
                    &proposal_tessellation,
                    &self.prior,
                );
            let stats = if maths::ln(rng::uniform(rng)) < log_alpha {
                std::mem::swap(&mut self.tessellations[j], &mut proposal_tessellation);
                std::mem::swap(&mut self.assignments[j], &mut proposal_assignment);
                &proposed_stats
            } else {
                &current_stats
            };
            let b = stats.counts.len();
            self.values[j].resize(b * self.width, 0.0);
            for cell in 0..b {
                let denominator = 1.0 + stats.counts[cell] as f64 * self.sigma_mu_sq;
                let variance = self.sigma_mu_sq / denominator;
                let standard_deviation = variance.sqrt();
                for coordinate in 0..self.width {
                    let mean =
                        self.sigma_mu_sq * stats.sums[cell * self.width + coordinate] / denominator;
                    self.values[j][cell * self.width + coordinate] =
                        mean + standard_deviation * rng::standard_normal(rng);
                }
            }
            for i in 0..n {
                for coordinate in 0..self.width {
                    let cell = self.assignments[j].cells[i];
                    self.total[i * self.width + coordinate] +=
                        self.values[j][cell * self.width + coordinate];
                }
            }
        }
    }
}
