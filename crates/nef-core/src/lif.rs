//! Exact Nengo Leaky Integrate-and-Fire (LIF) equations.
//!
//! Matches `nengo/neurons.py` (`LIFRate` and `LIF.step`) including sub-timestep
//! spike-time interpolation.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LifParams {
    pub tau_rc: f32,
    pub tau_ref: f32,
    pub min_voltage: f32,
    pub amplitude: f32,
}

impl Default for LifParams {
    fn default() -> Self {
        Self {
            tau_rc: 0.02,
            tau_ref: 0.002,
            min_voltage: 0.0,
            amplitude: 1.0,
        }
    }
}

impl LifParams {
    /// Analytically compute `(gain, bias)` from `(max_rate, intercept)`.
    ///
    /// Matches `nengo.LIFRate.gain_bias` (using f64 internally for numerical accuracy).
    #[inline]
    pub fn gain_bias(&self, max_rate: f32, intercept: f32) -> (f32, f32) {
        let tau_rc = self.tau_rc as f64;
        let tau_ref = self.tau_ref as f64;
        let max_rate = max_rate as f64;
        let intercept = intercept as f64;

        let x = 1.0 / (1.0 - ((tau_ref - (1.0 / max_rate)) / tau_rc).exp());
        let gain = (1.0 - x) / (intercept - 1.0);
        let bias = 1.0 - gain * intercept;
        (gain as f32, bias as f32)
    }

    /// Steady-state firing rate (Hz) for total input current `j_total`.
    ///
    /// Matches `nengo.LIFRate.step`.
    #[inline]
    pub fn rate_from_current(&self, j_total: f32) -> f32 {
        let j = j_total - 1.0;
        if j > 0.0 {
            self.amplitude / (self.tau_ref + self.tau_rc * (1.0 / j).ln_1p())
        } else {
            0.0
        }
    }

    /// Single-neuron LIF step with exact Nengo sub-timestep spike interpolation.
    ///
    /// Matches `nengo.LIF.step` (`nengo/neurons.py` lines 667-700).
    /// Returns `true` if the neuron spiked during this timestep.
    #[inline]
    pub fn step_scalar(
        &self,
        dt: f32,
        j_total: f32,
        voltage: &mut f32,
        refractory_time: &mut f32,
    ) -> bool {
        // Reduce refractory time by dt
        let mut r = *refractory_time - dt;
        // Effective integration time for this step
        let delta_t = (dt - r).clamp(0.0, dt);

        // Exact discretized lowpass membrane voltage update
        let mut v = *voltage - (j_total - *voltage) * (-delta_t / self.tau_rc).exp_m1();

        let spiked = v > 1.0;
        if spiked {
            // Sub-timestep spike interpolation: solve for t_spike in (0, dt]
            let denom = (j_total - 1.0).max(1e-7);
            let ratio = (-(v - 1.0) / denom).max(-0.999_999);
            let t_spike = dt + self.tau_rc * ratio.ln_1p();
            v = 0.0;
            r = self.tau_ref + t_spike;
        } else {
            if v < self.min_voltage {
                v = self.min_voltage;
            }
            // Prevent unbounded negative drift over multi-hour runs; mathematically
            // identical to Nengo since any r <= 0 yields delta_t = dt on the next step.
            if r < 0.0 {
                r = 0.0;
            }
        }

        *voltage = v;
        *refractory_time = r;
        spiked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lif_rate_matches_spiking_average() {
        let lif = LifParams::default();
        let (gain, bias) = lif.gain_bias(200.0, 0.0);
        let x = 0.75_f32;
        let j = gain * x + bias;
        let analytic_rate = lif.rate_from_current(j);

        let dt = 0.001_f32;
        let mut v = 0.0_f32;
        let mut r = 0.0_f32;
        // Settle 100 ms
        for _ in 0..100 {
            lif.step_scalar(dt, j, &mut v, &mut r);
        }
        // Measure over 2 seconds
        let mut spikes = 0u32;
        for _ in 0..2000 {
            if lif.step_scalar(dt, j, &mut v, &mut r) {
                spikes += 1;
            }
        }
        let empirical_rate = spikes as f32 / 2.0;
        assert!(
            (empirical_rate - analytic_rate).abs() < 1.5,
            "empirical {empirical_rate} vs analytic {analytic_rate}"
        );
    }
}
