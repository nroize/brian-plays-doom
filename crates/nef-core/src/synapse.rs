//! Exact Nengo ZOH Lowpass synapse filter (`nengo/synapses.py`).

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LowpassCoeffs {
    pub a: f32,
    pub b: f32,
}

impl LowpassCoeffs {
    /// Zero-order-hold discretization of `1 / (tau * s + 1)` matching Nengo's `Lowpass(tau)`.
    #[inline]
    pub fn from_tau_dt(tau: f32, dt: f32) -> Self {
        if tau <= 0.0 {
            Self { a: 0.0, b: 1.0 }
        } else {
            let a = (-(dt as f64) / (tau as f64)).exp();
            let b = 1.0 - a;
            Self {
                a: a as f32,
                b: b as f32,
            }
        }
    }

    #[inline]
    pub fn step(&self, state: &mut f32, input: f32) -> f32 {
        let next = self.a * *state + self.b * input;
        *state = next;
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowpass_step_response() {
        let c = LowpassCoeffs::from_tau_dt(0.01, 0.001);
        let mut x = 0.0;
        for _ in 0..10 {
            c.step(&mut x, 1.0);
        }
        // After 1*tau, step response should be 1 - 1/e ≈ 0.63212
        let expected = 1.0 - (-1.0_f32).exp();
        assert!((x - expected).abs() < 1e-5, "got {x}, expected {expected}");
    }
}
