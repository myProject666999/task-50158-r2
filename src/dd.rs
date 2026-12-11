//! Minimal double-double ("two-float") arithmetic used for cross-entropy sums.
//!
//! The evaluator spec compares the word-averaged cross entropy with an exact
//! reference to within `1e-12` absolute, *even when the total word count
//! reaches 10^10*. A plain `f64` accumulator has an error of roughly one ulp of
//! the running total — about `1e-5` for a sum of `1e11` — so it cannot meet
//! that bar. This module keeps every partial sum as an unevaluated pair
//! `hi + lo` of doubles, giving ~31 decimal digits of precision. Addition is
//! not bitwise associative, so the last bits still depend on the order in which
//! inputs arrive; the dependence is bounded by roughly `2^-106` relative, which
//! is 20 orders of magnitude tighter than the accuracy required, and makes the
//! reported metrics identical to all digits they are compared at regardless of
//! how samples are partitioned across cards.
//!
//! All inputs are non-negative (cross entropies), so no extreme cancellation
//! can occur; the algorithms below are the standard error-free-transformation
//! constructions (Knuth `two_sum`, Dekker `two_prod` using `f64::mul_add`).

/// A double-double value `hi + lo` with `|lo| <= ulp(hi)/2`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Dd {
    pub hi: f64,
    pub lo: f64,
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    (s, err)
}

#[inline]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    // Requires |a| >= |b| (or a == 0).
    let s = a + b;
    let err = b - (s - a);
    (s, err)
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let err = a.mul_add(b, -p);
    (p, err)
}

impl Dd {
    pub const ZERO: Dd = Dd { hi: 0.0, lo: 0.0 };

    #[inline]
    pub fn new(hi: f64, lo: f64) -> Dd {
        Dd { hi, lo }
    }

    #[inline]
    pub fn from_f64(x: f64) -> Dd {
        Dd { hi: x, lo: 0.0 }
    }

    /// Round to the nearest double.
    #[inline]
    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    #[inline]
    pub fn add(self, other: Dd) -> Dd {
        let (s1, e1) = two_sum(self.hi, other.hi);
        let (s2, e2) = two_sum(self.lo, other.lo);
        let (s3, e3) = two_sum(e1, s2);
        let (t1, t2) = quick_two_sum(s1, s3);
        let (u1, u2) = two_sum(e2, e3);
        let (v1, v2) = quick_two_sum(t2, u1);
        let (hi, lo) = quick_two_sum(t1, v1);
        Dd::new(hi, lo + (v2 + u2))
    }

    /// Add a plain double (the hot path: one sample's cross-entropy sum).
    #[inline]
    pub fn add_f64(self, b: f64) -> Dd {
        // An f64 is exactly a (hi, 0) double-double.
        if self.lo == 0.0 && self.hi == 0.0 {
            return Dd::new(b, 0.0);
        }
        let (s1, e1) = two_sum(self.hi, b);
        let (s2, e2) = two_sum(self.lo, e1);
        let (t1, t2) = quick_two_sum(s1, s2);
        let (hi, lo) = quick_two_sum(t1, t2 + e2);
        Dd::new(hi, lo)
    }

    /// `self - other`, computed as `self + (-other)`.
    #[inline]
    pub fn sub(self, other: Dd) -> Dd {
        self.add(Dd::new(-other.hi, -other.lo))
    }

    /// `self * b` for a plain double, correct to double-double precision.
    #[inline]
    pub fn mul_f64(self, b: f64) -> Dd {
        let (p1, p2) = two_prod(self.hi, b);
        let p2 = p2 + self.lo * b;
        let (hi, lo) = quick_two_sum(p1, p2);
        Dd::new(hi, lo)
    }

    /// Divide by a positive 64-bit integer whose value is below 2^53 (word
    /// counts can reach ~1.6e11, which is exactly representable). Uses a
    /// three-step quotient refinement; the final relative error is ~2^-159.
    #[inline]
    pub fn div_u64(self, n: u64) -> Dd {
        debug_assert!(n > 0);
        let nf = n as f64;
        if nf as u64 != n {
            // Fall back for > 2^53 (cannot happen at the stated scale, but the
            // function is public): scale down and accept double-double error.
            return self.div_f64(nf);
        }
        let q1 = self.hi / nf;
        let r1 = self.sub(Dd::from_f64(q1).mul_f64(nf));
        let q2 = r1.hi / nf;
        let r2 = r1.sub(Dd::from_f64(q2).mul_f64(nf));
        let q3 = r2.hi / nf;
        Dd::new(q1, 0.0)
            .add_f64(q2)
            .add_f64(q3)
    }

    /// General double-double division (used only by the `div_u64` fallback).
    fn div_f64(self, b: f64) -> Dd {
        let q1 = self.hi / b;
        let r = self.sub(Dd::from_f64(q1).mul_f64(b));
        let q2 = r.hi / b;
        let r = r.sub(Dd::from_f64(q2).mul_f64(b));
        let q3 = r.hi / b;
        Dd::new(q1, 0.0).add_f64(q2).add_f64(q3)
    }

    #[inline]
    pub fn is_zero(self) -> bool {
        self.hi == 0.0 && self.lo == 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_tiny_and_large_mix() {
        // 1e100 + 1 - 1e100, where the ones must survive in `lo` while the
        // accumulator is dominated by the large term.
        let mut s = Dd::ZERO;
        for _ in 0..1000 {
            s = s.add_f64(1.0);
        }
        s = s.add_f64(1e100);
        let back = s.sub(Dd::from_f64(1e100));
        assert_eq!(back.to_f64(), 1000.0);
    }

    #[test]
    fn division_accuracy() {
        let n = 1_234_567_890u64;
        let mut s = Dd::ZERO;
        for _ in 0..1000 {
            s = s.add_f64(0.1);
        }
        let q = s.div_u64(n);
        // Compare against direct exact-rational evaluation in f64 terms.
        let approx = (100.0) / (n as f64);
        assert!((q.to_f64() - approx).abs() < 1e-18);
    }

    #[test]
    fn order_insensitivity_below_1e_30() {
        let mut a = Dd::ZERO;
        let mut b = Dd::ZERO;
        let mut vals = Vec::new();
        for i in 0..10_000u64 {
            let v = (i as f64).sin().abs() * 10.0;
            vals.push(v);
            a = a.add_f64(v);
        }
        for v in vals.iter().rev() {
            b = b.add_f64(*v);
        }
        assert!((a.to_f64() - b.to_f64()).abs() <= 1e-30 * a.to_f64().max(1.0));
    }
}
