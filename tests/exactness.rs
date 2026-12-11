//! Partition independence and numerical exactness.
//!
//! The evaluation team's contract: the same evaluation set produces the same
//! metrics whether it is scored on 1 or 1024 cards, however the samples are
//! distributed, and however many padding duplicates are added. Cross entropy
//! must match an exact (rational) reference to 1e-12 absolute even at 1e10
//! words; perplexity to 1e-11 relative.

use eval_agg::{Aggregator, Record};

fn make_records(n: usize) -> Vec<(u64, Option<&'static str>, u64, u64, f64)> {
    // Deterministic pseudo-random records with a wide dynamic range of
    // cross-entropy contributions on purpose.
    let labels = ["alpha", "beta", "gamma", "delta", "epsilon"];
    let mut out = Vec::with_capacity(n);
    let mut state = 0x243f_6a88_85a3_08d3u64;
    for i in 0..n {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let words = (state % 8193) as u64;
        let wrong = if words == 0 { 0 } else { state % (words + 1) };
        let ce = ((state >> 11) % 100_000) as f64 / 7919.0;
        let subset = if state % 3 == 0 {
            Some(labels[(state as usize / 7) % labels.len()])
        } else {
            None
        };
        let id = i as u64;
        out.push((id, subset, words, wrong, ce));
    }
    out
}

fn record(t: (u64, Option<&'static str>, u64, u64, f64)) -> Record<'static> {
    Record {
        id: t.0,
        padded: false,
        subset: t.1,
        words: t.2,
        wrong: t.3,
        ce_sum: t.4,
    }
}

/// Split `items` into `k` contiguous chunks (the last few may be empty).
fn chunks<T: Clone>(items: &[T], k: usize) -> Vec<Vec<T>> {
    let mut out = Vec::with_capacity(k);
    let base = items.len() / k;
    let rem = items.len() % k;
    let mut at = 0;
    for i in 0..k {
        let extra = usize::from(i < rem);
        let end = at + base + extra;
        out.push(items[at..end].to_vec());
        at = end;
    }
    out
}

fn merge_chunks(chunks: &[Vec<(u64, Option<&'static str>, u64, u64, f64)>]) -> Aggregator {
    let mut states = Vec::new();
    for chunk in chunks {
        let mut a = Aggregator::new();
        a.record_batch(chunk.iter().copied().map(record)).unwrap();
        states.push(a);
    }
    let mut merged = Aggregator::new();
    for s in &states {
        merged.merge(s).unwrap();
    }
    merged
}

#[test]
fn card_count_does_not_change_metrics() {
    let data = make_records(10_007);
    let single = {
        let mut a = Aggregator::new();
        a.record_batch(data.iter().copied().map(record)).unwrap();
        a.summary().unwrap()
    };
    for &cards in &[1usize, 2, 3, 7, 8, 16, 64, 128, 1024] {
        let cs = chunks(&data, cards);
        let merged = merge_chunks(&cs).summary().unwrap();
        assert_eq!(merged, single, "card count {cards} changed the summary");
    }
}

#[test]
fn sample_order_does_not_change_metrics() {
    let data = make_records(5_000);
    let mut shuffled = data.clone();
    // Fisher-Yates with a fixed seed.
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for i in (1..shuffled.len()).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        shuffled.swap(i, (s as usize) % (i + 1));
    }
    let a = {
        let mut a = Aggregator::new();
        a.record_batch(data.iter().copied().map(record)).unwrap();
        a.summary().unwrap()
    };
    let b = {
        let mut a = Aggregator::new();
        a.record_batch(shuffled.iter().copied().map(record)).unwrap();
        a.summary().unwrap()
    };
    assert_eq!(a, b);
}

#[test]
fn padding_duplicates_do_not_change_metrics() {
    let data = make_records(1_000);
    let base = {
        let mut a = Aggregator::new();
        a.record_batch(data.iter().copied().map(record)).unwrap();
        a.summary().unwrap()
    };
    // Simulate a card split that rounds up to a multiple of 8 by replicating
    // samples as padding.
    let mut a = Aggregator::new();
    for (i, t) in data.iter().copied().enumerate() {
        a.record(record(t)).unwrap();
        if i % 8 == 0 {
            a.record(Record {
                padded: true,
                ..record(t)
            })
            .unwrap();
        }
    }
    assert_eq!(a.summary().unwrap(), base);
}

/// Exact reference: every finite non-negative f64 is `mant * 2^e` with an
/// integer `mant` and integer `e`. Scaling all values to the smallest common
/// `e` turns the sum into an exact integer; it is rounded to f64 once at the
/// end. This is the "high-precision exact summation" the contract compares to.
struct BigSum {
    limbs: Vec<u64>,
    shift: u32,
}

impl BigSum {
    /// `min_e`: the most negative binary exponent among the summed values.
    fn from_values(values: &[f64]) -> (BigSum, u32) {
        let mut min_e = 0i32;
        let mut any_negative = false;
        for &x in values {
            if x == 0.0 {
                continue;
            }
            let e = exp2_of(x);
            if e < 0 && (!any_negative || e < min_e) {
                min_e = e;
                any_negative = true;
            }
        }
        let shift = if any_negative { (-min_e) as u32 } else { 0 };
        let mut b = BigSum {
            limbs: vec![0],
            shift,
        };
        for &x in values {
            if x == 0.0 {
                continue;
            }
            let (mant, e) = decomp(x);
            let bit = (e + shift as i32) as u32;
            b.add_shifted(mant, bit);
        }
        (b, shift)
    }

    fn add_shifted(&mut self, value: u64, bit: u32) {
        let limb = (bit / 64) as usize;
        let off = bit % 64;
        let wide = (value as u128) << off;
        let lo = wide as u64;
        let hi = (wide >> 64) as u64;
        self.add_at(limb, lo);
        self.add_at(limb + 1, hi);
    }

    fn add_at(&mut self, mut i: usize, mut v: u64) {
        while v != 0 {
            if i >= self.limbs.len() {
                self.limbs.push(0);
            }
            let (s, c) = self.limbs[i].overflowing_add(v);
            self.limbs[i] = s;
            v = u64::from(c);
            i += 1;
        }
    }

    fn to_f64(&self) -> f64 {
        let mut acc = 0.0f64;
        for &l in self.limbs.iter().rev() {
            acc = acc * 18446744073709551616.0 + l as f64;
        }
        acc * (-(self.shift as f64)).exp2()
    }
}

/// Exact `mant * 2^e` decomposition of a positive finite f64.
fn decomp(x: f64) -> (u64, i32) {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if exp == 0 {
        (frac, -1074)
    } else {
        (frac | (1u64 << 52), exp - 1075)
    }
}

fn exp2_of(x: f64) -> i32 {
    decomp(x).1
}

/// Exact word-weighted mean cross entropy over all non-NaN records.
fn reference_mean_ce(data: &[(u64, Option<&str>, u64, u64, f64)]) -> f64 {
    let values: Vec<f64> = data
        .iter()
        .filter(|r| !r.4.is_nan())
        .filter(|r| r.2 > 0 || r.4 != 0.0)
        .map(|r| r.4)
        .collect();
    let words: u64 = data.iter().filter(|r| !r.4.is_nan()).map(|r| r.2).sum();
    assert!(words > 0);
    let (sum, _) = BigSum::from_values(&values);
    sum.to_f64() / words as f64
}

#[test]
fn cross_entropy_matches_exact_reference_to_1e_12() {
    let data = make_records(20_000);
    let mut a = Aggregator::new();
    a.record_batch(data.iter().copied().map(record)).unwrap();
    let s = a.summary().unwrap();
    let exact = reference_mean_ce(&data);
    let got = s.cross_entropy.unwrap();
    assert!(
        (got - exact).abs() <= 1e-12,
        "ce {got} vs exact {exact} differs by {}",
        (got - exact).abs()
    );
    // Perplexity relative error.
    let rel = (s.perplexity.unwrap() - exact.exp()).abs() / exact.exp();
    assert!(rel <= 1e-11, "perplexity relative error {rel}");
}

#[test]
fn cross_entropy_at_ten_billion_words() {
    // ~1e10 words total. Each record carries 8192 words; the per-record sum
    // varies in its low bits so that the order of summation would matter to a
    // plain f64 accumulator.
    let n = 7 * 174_387usize; // 1_220_709 records
    let words_per = 8192u64;
    let total_words = n as u64 * words_per;
    assert!(total_words >= 9_999_000_000);

    let mut a = Aggregator::new();
    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        let ce = std::f64::consts::LN_2 * words_per as f64 + (i % 7) as f64 * 1e-12;
        data.push((i as u64, None, words_per, 0u64, ce));
        a.record(record((i as u64, None, words_per, 0, ce))).unwrap();
    }
    let s = a.summary().unwrap();
    assert_eq!(s.words, total_words);

    let exact = reference_mean_ce(&data);
    let got = s.cross_entropy.unwrap();
    assert!(
        (got - exact).abs() <= 1e-12,
        "ce at 1e10 words: got {got}, exact {exact}, diff {}",
        (got - exact).abs()
    );
    let rel = (s.perplexity.unwrap() - exact.exp()).abs() / exact.exp();
    assert!(rel <= 1e-11, "perplexity relative error at 1e10 words: {rel}");

    // Sanity: naive f64 summation over the same values is off by far more than
    // the contract allows, so this test is actually exercising the requirement.
    let mut naive = 0.0f64;
    for &(_, _, _, _, ce) in &data {
        naive += ce;
    }
    let naive_mean = naive / total_words as f64;
    assert!(
        (naive_mean - exact).abs() > 1e-12,
        "naive f64 summation was unexpectedly exact (diff {})",
        (naive_mean - exact).abs()
    );
}

#[test]
fn merged_states_keep_full_precision() {
    // Merge 1024 shards each holding a tiny contribution on top of a large
    // shared baseline and check the low-order bits survive.
    let mut shard_sums = Vec::new();
    let mut merged = Aggregator::new();
    for i in 0..1024u64 {
        let ce = 1e8 + (i as f64) * 1e-6;
        shard_sums.push(ce);
        let mut a = Aggregator::new();
        a.record(Record {
            id: i,
            padded: false,
            subset: None,
            words: 1,
            wrong: 0,
            ce_sum: ce,
        })
        .unwrap();
        merged.merge(&a).unwrap();
    }
    let s = merged.summary().unwrap();
    // Exact mean: 1e8 + 1e-6 * (0+1+...+1023)/1024 = 1e8 + 1e-6 * 511.5.
    let exact = 1e8 + 1e-6 * 511.5;
    let diff = (s.cross_entropy.unwrap() - exact).abs();
    assert!(diff <= 1e-12, "merged precision lost: diff {diff}");
}
