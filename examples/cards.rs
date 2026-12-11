//! Simulate a 3-card run with padding and zero-sample cards, then merge.
//!
//! `cargo run --example cards`

use eval_agg::{Aggregator, Record};

fn card(rows: &[(u64, bool, u64, u64, f64, Option<&str>)]) -> Aggregator {
    let mut a = Aggregator::new();
    for &(id, padded, words, wrong, ce_sum, subset) in rows {
        a.record(Record { id, padded, subset, words, wrong, ce_sum })
            .unwrap();
    }
    a
}

fn main() {
    // One evaluation set whose 5 samples are split over 3 cards; card 1 needs
    // one padding duplicate and card 2 gets nothing at all.
    let c0 = card(&[
        (1, false, 10, 0, 2.0, Some("news")),
        (2, false, 10, 3, 5.0, Some("code")),
    ]);
    let c1 = card(&[
        (3, false, 8, 0, 1.0, Some("news")),
        (3, true, 8, 0, 0.0, Some("news")), // padding duplicate
    ]);
    let c2 = card(&[]);

    let mut all = Aggregator::new();
    for shard in [&c0, &c1, &c2] {
        all.merge(shard).unwrap();
    }
    println!("{}", all.summary().unwrap().to_json_pretty());

    // Cross-check against a single-card scan of the real samples.
    let mut single = Aggregator::new();
    for &(id, w, wrong, ce, sub) in &[
        (1u64, 10u64, 0u64, 2.0, Some("news")),
        (2, 10, 3, 5.0, Some("code")),
        (3, 8, 0, 1.0, Some("news")),
    ] {
        single
            .record(Record { id, padded: false, subset: sub, words: w, wrong, ce_sum: ce })
            .unwrap();
    }
    assert_eq!(
        all.summary().unwrap(),
        single.summary().unwrap(),
        "3-card split diverged from the single-card scan"
    );
    eprintln!("3-card split == 1-card scan");
}
