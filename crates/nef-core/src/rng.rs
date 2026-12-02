//! Deterministic, cross-platform PRNG (SplitMix64 + Xoshiro256++).
//!
//! Guarantees identical static NEF weights on macOS (arm64), Windows (x86_64),
//! and Linux so checkpoints never need to store static encoders/decoders.

use std::f32::consts::TAU;

#[derive(Clone, Debug)]
pub struct DeterministicRng {
    s: [u64; 4],
    spare_normal: Option<f32>,
}

impl DeterministicRng {
    pub fn from_seed(seed: u64) -> Self {
        let mut z = seed;
        let mut next_sm = || {
            z = z.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
            spare_normal: None,
        }
    }

    /// Derive a deterministic child stream from `(base_seed, index)`.
    pub fn split_seed(base_seed: u64, index: u64) -> u64 {
        let mut x = base_seed ^ index.wrapping_mul(0x9e3779b97f4a7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform in `[0.0, 1.0)`.
    #[inline]
    pub fn uniform01(&mut self) -> f32 {
        // 24 bits of mantissa precision
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Uniform in `[low, high)`.
    #[inline]
    pub fn uniform_range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.uniform01()
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    #[inline]
    pub fn standard_normal(&mut self) -> f32 {
        if let Some(v) = self.spare_normal.take() {
            return v;
        }
        let u1 = self.uniform01().max(1e-7);
        let u2 = self.uniform01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Random sign `-1.0` or `+1.0` (1-D unit sphere).
    #[inline]
    pub fn sign(&mut self) -> f32 {
        if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Uniform sample on the 2-D unit circle.
    #[inline]
    pub fn unit_circle(&mut self) -> [f32; 2] {
        let theta = TAU * self.uniform01();
        [theta.cos(), theta.sin()]
    }

    /// Uniform sample inside the 2-D unit disk.
    #[inline]
    pub fn unit_disk(&mut self) -> [f32; 2] {
        let r = self.uniform01().sqrt();
        let theta = TAU * self.uniform01();
        [r * theta.cos(), r * theta.sin()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_reproducibility() {
        let mut a = DeterministicRng::from_seed(42);
        let mut b = DeterministicRng::from_seed(42);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn unit_circle_norm() {
        let mut rng = DeterministicRng::from_seed(123);
        for _ in 0..100 {
            let [x, y] = rng.unit_circle();
            let norm = (x * x + y * y).sqrt();
            assert!((norm - 1.0).abs() < 1e-6);
        }
    }
}
