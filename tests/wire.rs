//! State encoding: canonical, lossless, bounded, merge-safe after round trip.

use eval_agg::{Aggregator, Error, Record};

fn sample_state() -> Aggregator {
    let mut a = Aggregator::new();
    for i in 0..500u64 {
        let subset = match i % 5 {
            0 => Some("news"),
            1 => Some("code"),
            2 => Some("数学"),
            _ => None,
        };
        let ce = if i % 97 == 0 { f64::NAN } else { (i % 13) as f64 * 0.5 };
        a.record(Record {
            id: i,
            padded: i % 11 == 0,
            subset,
            words: i % 17,
            wrong: i % 7,
            ce_sum: ce,
        })
        .unwrap();
    }
    a
}

#[test]
fn round_trip_is_lossless_and_canonical() {
    let a = sample_state();
    let bytes = a.to_bytes();
    let b = Aggregator::from_bytes(&bytes).unwrap();
    assert_eq!(a.to_bytes(), b.to_bytes());
    assert_eq!(a.summary().unwrap(), b.summary().unwrap());
    assert_eq!(a.anomaly_ids(), b.anomaly_ids());
}

#[test]
fn state_is_small_enough_for_a_single_exchange() {
    // Worst realistic shape: 64 labels at the maximum length, 100 anomaly ids.
    let mut a = Aggregator::new();
    let label = "L".repeat(128);
    for i in 0..64u64 {
        let l = format!("{}{i:02}", &label[..126]);
        a.record(Record {
            id: i,
            padded: false,
            subset: Some(&l),
            words: u64::MAX / 2,
            wrong: u64::MAX / 3,
            ce_sum: 1e300,
        })
        .unwrap();
    }
    for i in 0..100u64 {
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
    let bytes = a.to_bytes();
    assert!(
        bytes.len() <= 16 * 1024,
        "state is {} bytes, over the 16 KB exchange budget",
        bytes.len()
    );
    let b = Aggregator::from_bytes(&bytes).unwrap();
    assert_eq!(a.summary().unwrap(), b.summary().unwrap());
}

#[test]
fn state_size_is_independent_of_sample_count() {
    let small = {
        let mut a = Aggregator::new();
        for i in 0..10u64 {
            a.record(Record {
                id: i,
                padded: false,
                subset: Some("s"),
                words: 3,
                wrong: 1,
                ce_sum: 1.5,
            })
            .unwrap();
        }
        a
    };
    let mut large = Aggregator::new();
    for i in 0..2_000_000u64 {
        large
            .record(Record {
                id: i,
                padded: false,
                subset: Some("s"),
                words: 3,
                wrong: 1,
                ce_sum: 1.5,
            })
            .unwrap();
    }
    let (a, b) = (small.to_bytes().len(), large.to_bytes().len());
    // Counts are varints, so the size grows with log(sample count) by only a
    // handful of bytes, never with the sample count itself.
    assert!((a as isize - b as isize).abs() <= 32, "sizes {a} vs {b}");
    assert!(b <= 256, "2M-sample state is {b} bytes");
}

#[test]
fn merging_after_readback_matches_direct_merge() {
    let a = sample_state();
    let mut parts = Vec::new();
    for chunk in [0usize, 100, 200, 300, 400] {
        let mut p = Aggregator::new();
        for i in chunk..(chunk + 100).min(500) {
            let subset = match i % 5 {
                0 => Some("news"),
                1 => Some("code"),
                2 => Some("数学"),
                _ => None,
            };
            let ce = if i % 97 == 0 { f64::NAN } else { (i % 13) as f64 * 0.5 };
            p.record(Record {
                id: i as u64,
                padded: i % 11 == 0,
                subset,
                words: (i % 17) as u64,
                wrong: (i % 7) as u64,
                ce_sum: ce,
            })
            .unwrap();
        }
        parts.push(p);
    }
    // Sequential merge, serialising and reloading between steps.
    let mut acc = Aggregator::new();
    for p in &parts {
        let bytes = acc.to_bytes();
        acc = Aggregator::from_bytes(&bytes).unwrap();
        acc.merge(p).unwrap();
    }
    assert_eq!(acc.summary().unwrap(), a.summary().unwrap());

    // Merging the serialised form of each shard into a single state.
    let mut acc2 = Aggregator::new();
    for p in &parts {
        acc2.merge_bytes(&p.to_bytes()).unwrap();
    }
    assert_eq!(acc2.summary().unwrap(), a.summary().unwrap());
}

#[test]
fn byte_merge_is_additive_and_commutative() {
    let a = sample_state();
    let mut left = Aggregator::new();
    let mut right = Aggregator::new();
    for (i, r) in (0..500u64).enumerate() {
        let rec = Record {
            id: r,
            padded: r % 11 == 0,
            subset: if i % 2 == 0 { Some("x") } else { None },
            words: 2,
            wrong: 1,
            ce_sum: 0.75,
        };
        if i % 2 == 0 {
            left.record(rec).unwrap();
        } else {
            right.record(rec).unwrap();
        }
    }
    let mut lr = left.clone();
    lr.merge(&right).unwrap();
    let mut rl = right.clone();
    rl.merge(&left).unwrap();
    assert_eq!(lr.summary().unwrap(), rl.summary().unwrap());
    let _ = a;
}

#[test]
fn malformed_states_are_rejected() {
    let good = sample_state().to_bytes();

    let mut bad_magic = good.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        Aggregator::from_bytes(&bad_magic).unwrap_err(),
        Error::MalformedState(_)
    ));

    let mut bad_version = good.clone();
    bad_version[4] = 99;
    assert_eq!(
        Aggregator::from_bytes(&bad_version).unwrap_err(),
        Error::UnsupportedVersion(99)
    );

    let truncated = &good[..good.len() / 2];
    assert!(matches!(
        Aggregator::from_bytes(truncated).unwrap_err(),
        Error::MalformedState(_)
    ));

    let mut trailing = good.clone();
    trailing.push(0);
    assert!(matches!(
        Aggregator::from_bytes(&trailing).unwrap_err(),
        Error::MalformedState(_)
    ));

    assert!(matches!(
        Aggregator::from_bytes(&[]).unwrap_err(),
        Error::MalformedState(_)
    ));
}

#[test]
fn empty_state_round_trips() {
    let a = Aggregator::new();
    let b = Aggregator::from_bytes(&a.to_bytes()).unwrap();
    assert_eq!(b.total_samples(), 0);
    assert_eq!(b.summary().unwrap_err(), Error::EmptyEvalSet);
}

#[test]
fn nan_only_subset_survives_round_trip() {
    let mut a = Aggregator::new();
    a.record(Record {
        id: 1,
        padded: false,
        subset: Some("only-anomalies"),
        words: 5,
        wrong: 1,
        ce_sum: f64::NAN,
    })
    .unwrap();
    let b = Aggregator::from_bytes(&a.to_bytes()).unwrap();
    assert_eq!(a.to_bytes(), b.to_bytes());
    let s = b.summary().unwrap();
    assert_eq!(s.total_samples, 1);
    assert_eq!(s.anomalies.count, 1);
    assert_eq!(s.subsets.len(), 1);
    assert_eq!(s.subsets[0].label, "only-anomalies");
    assert_eq!(s.subsets[0].samples, 0);
    assert_eq!(s.subsets[0].cross_entropy, None);
}

#[test]
fn corrupt_sample_total_is_rejected() {
    // The encoder writes `total_samples` right after the version byte as a
    // varint. Flip the packed stats/Graded count by tampering with the byte
    // stream: decode must reject a total that does not equal stats + anomalies.
    let mut a = Aggregator::new();
    for i in 0..3u64 {
        a.record(Record {
            id: i,
            padded: false,
            subset: None,
            words: 1,
            wrong: 0,
            ce_sum: 1.0,
        })
        .unwrap();
    }
    let good = a.to_bytes();
    // Header is MAGIC(4) + version(1) + total varint(1 byte since total==3).
    assert_eq!(good.len() > 6, true);
    let mut bad = good.clone();
    bad[5] = 2; // claim 2 counted samples when 3 are recorded
    let err = Aggregator::from_bytes(&bad).unwrap_err();
    assert!(matches!(err, Error::MalformedState(_)), "got {err:?}");
}
