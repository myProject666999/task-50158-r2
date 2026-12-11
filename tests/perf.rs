//! Throughput and memory checks.
//!
//! The contract asks each card to digest at least 150 M words per second of
//! sample records and to use under 10 MB of extra memory. These tests are
//! written to be fast enough for CI while still failing loudly if the hot path
//! regresses badly.

use eval_agg::{Aggregator, Record};
use std::time::Instant;

/// Generate `n` records deterministically. Gives a realistic mix: many words
/// per sample, a few subsets, occasional anomalies.
fn gen_records(n: usize) -> Vec<(u64, u64, u64, f64)> {
    let mut out = Vec::with_capacity(n);
    let mut s = 0x0123_4567_89ab_cdefu64;
    for i in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let words = 1 + (s % 8192);
        let wrong = s % (words + 1);
        let ce = (s >> 20) as f64 * 1e-3;
        out.push((i as u64, words, wrong, ce));
    }
    out
}

#[test]
fn ingest_throughput_meets_150m_words_per_second() {
    // 300k records averaging ~4096 words ≈ 1.2e9 words. Take the best of a
    // few runs so a loaded CI box does not fail the throughput floor by
    // descheduling the test thread; a genuine regression lowers every run.
    let data = gen_records(300_000);
    let total_words: u64 = data.iter().map(|r| r.1).sum();

    let mut best_wps = 0.0f64;
    for _ in 0..5 {
        let mut agg = Aggregator::new();
        let start = Instant::now();
        for &(id, words, wrong, ce) in &data {
            agg.record(Record {
                id,
                padded: false,
                subset: Some("subset-a"),
                words,
                wrong,
                ce_sum: ce,
            })
            .unwrap();
        }
        let elapsed = start.elapsed().as_secs_f64();
        std::hint::black_box(agg);
        best_wps = best_wps.max(total_words as f64 / elapsed);
    }
    eprintln!(
        "ingest: {:.0} M words/s (best of 5, {} words per run)",
        best_wps / 1e6,
        total_words
    );
    assert!(
        best_wps >= 150e6,
        "ingest throughput {:.0} M words/s is below the 150 M words/s floor",
        best_wps / 1e6
    );
}

#[test]
fn merge_time_depends_on_new_samples_not_state_size() {
    // Two shard states, one holding millions of samples, the other empty:
    // merging must be O(state size), which is constant.
    let mut big = Aggregator::new();
    for i in 0..2_000_000u64 {
        big.record(Record {
            id: i,
            padded: false,
            subset: Some("s"),
            words: 4,
            wrong: 1,
            ce_sum: 0.5,
        })
        .unwrap();
    }
    let small = {
        let mut a = Aggregator::new();
        a.record(Record {
            id: 1,
            padded: false,
            subset: Some("s"),
            words: 4,
            wrong: 0,
            ce_sum: 0.25,
        })
        .unwrap();
        a
    };
    let start = Instant::now();
    for _ in 0..100_000 {
        let mut m = big.clone();
        m.merge(&small).unwrap();
        std::hint::black_box(&m);
    }
    let per_merge = start.elapsed().as_secs_f64() / 100_000.0;
    eprintln!("merge: {:.1} ns per merge", per_merge * 1e9);
    // The clone dominates; the merge itself must be microseconds at most.
    assert!(per_merge < 50e-6, "merge took {:.1} µs", per_merge * 1e6);
}

#[test]
fn state_growth_is_constant_in_samples() {
    // Measure state size after 1k, 100k and 2M samples with 64 labels: it
    // must not grow with the sample count beyond varint width.
    let build = |n: u64| {
        let mut a = Aggregator::new();
        for i in 0..n {
            let label = format!("label-{:02}", i % 64);
            a.record(Record {
                id: i,
                padded: false,
                subset: Some(&label),
                words: 10,
                wrong: 2,
                ce_sum: 3.0,
            })
            .unwrap();
        }
        a.to_bytes().len()
    };
    let s1 = build(1_000);
    let s2 = build(100_000);
    let s3 = build(2_000_000);
    eprintln!("state sizes: {s1} / {s2} / {s3} bytes");
    // Counts are varints: 2M samples add at most a few bytes per field versus
    // 1k samples. Anything that grew linearly would blow far past this.
    assert!(
        s3 - s1 <= 16 * 64 + 64,
        "state grew {} bytes going from 1k to 2M samples",
        s3 - s1
    );
    assert!(s3 <= 4 * 1024, "64-label state is {s3} bytes");
}
