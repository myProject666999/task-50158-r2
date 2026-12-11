//! Per-card memory growth.
//!
//! The contract caps the extra memory a card uses at 10 MB, independent of the
//! sample count. The aggregator allocates only for subset labels (≤ 64 × 128 B)
//! and anomaly ids (≤ 100 × 8 B); ingest itself never allocates per sample.
//! This test drives ingest without pre-generating input, so the process RSS
//! growth is attributable to the aggregator, and checks it stays tiny.

use eval_agg::{Aggregator, Record};

/// Resident set size in bytes on Linux, or 0 if unavailable.
fn rss_bytes() -> u64 {
    let status = match std::fs::read_to_string("/proc/self/status") {
        Ok(s) => s,
        Err(_) => return 0,
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            return kb * 1024;
        }
    }
    0
}

#[test]
fn ingest_memory_is_bounded_and_flat() {
    let before = rss_bytes();
    let mut a = Aggregator::new();
    // 2,000,000 samples across the full 64-label budget, fed as generated —
    // no input vector is retained.
    let mut s = 0x1234_5678_9abc_def0u64;
    let mut words_total = 0u64;
    for i in 0..2_000_000u64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let words = 1 + s % 8192;
        words_total += words;
        let label = format!("label-{:02}", i % 64);
        a.record(Record {
            id: i,
            padded: false,
            subset: Some(&label),
            words,
            wrong: s % 4,
            ce_sum: (s >> 16) as f64 * 1e-6,
        })
        .unwrap();
    }
    let after = rss_bytes();
    let growth = after.saturating_sub(before);
    eprintln!(
        "ingested {words_total} words, RSS growth {} KiB, state {} bytes",
        growth / 1024,
        a.to_bytes().len()
    );
    if before > 0 {
        assert!(
            growth < 10 * 1024 * 1024,
            "RSS grew by {} KiB, over the 10 MB per-card budget",
            growth / 1024
        );
    }
    // The state itself is a few kilobytes, independent of the 2M samples.
    assert!(a.to_bytes().len() < 8 * 1024);
    assert_eq!(a.summary().unwrap().words, words_total);
}

#[test]
fn anomaly_flood_does_not_grow_memory() {
    let before = rss_bytes();
    let mut a = Aggregator::new();
    for i in 0..1_000_000u64 {
        a.record(Record {
            id: u64::MAX - i,
            padded: false,
            subset: None,
            words: 1,
            wrong: 0,
            ce_sum: f64::NAN,
        })
        .unwrap();
    }
    let after = rss_bytes();
    let s = a.summary().unwrap();
    assert_eq!(s.anomalies.count, 1_000_000);
    assert_eq!(s.anomalies.sample_ids.len(), 100);
    if before > 0 {
        let growth = after.saturating_sub(before);
        assert!(
            growth < 10 * 1024 * 1024,
            "anomaly flood grew RSS by {} KiB",
            growth / 1024
        );
    }
}
