//! Semantic tests for the aggregation contract.

use eval_agg::{Aggregator, Error, Record, MAX_LABEL_BYTES, MAX_SUBSETS};

fn rec(id: u64, words: u64, wrong: u64, ce: f64, subset: Option<&str>) -> Record<'_> {
    Record {
        id,
        padded: false,
        subset,
        words,
        wrong,
        ce_sum: ce,
    }
}

fn agg_of(records: &[Record<'_>]) -> Aggregator {
    let mut a = Aggregator::new();
    a.record_batch(records.iter().copied()).unwrap();
    a
}

#[test]
fn empty_set_is_an_explicit_error() {
    let a = Aggregator::new();
    assert_eq!(a.summary().unwrap_err(), Error::EmptyEvalSet);
}

#[test]
fn empty_set_after_only_padding_is_an_error() {
    let mut a = Aggregator::new();
    for i in 0..100 {
        a.record(Record {
            id: i,
            padded: true,
            subset: Some("x"),
            words: 5,
            wrong: 0,
            ce_sum: 1.0,
        })
        .unwrap();
    }
    assert_eq!(a.summary().unwrap_err(), Error::EmptyEvalSet);
}

#[test]
fn padding_contributes_to_nothing() {
    let plain = agg_of(&[rec(1, 10, 2, 4.0, None), rec(2, 10, 0, 6.0, None)]);
    let mut padded = Aggregator::new();
    padded.record(rec(1, 10, 2, 4.0, None)).unwrap();
    padded.record(rec(2, 10, 0, 6.0, None)).unwrap();
    for _ in 0..50 {
        padded
            .record(Record {
                id: 9,
                padded: true,
                subset: Some("poison"),
                words: 7,
                wrong: 3,
                ce_sum: 1e9,
            })
            .unwrap();
    }
    assert_eq!(
        padded.summary().unwrap(),
        plain.summary().unwrap(),
        "padding changed the metrics"
    );
    // The padding-only label must not even appear.
    assert!(padded.label_list().next().is_none());
}

#[test]
fn zero_word_samples_count_in_total_only() {
    let a = agg_of(&[
        rec(1, 0, 0, 0.0, Some("s")),
        rec(2, 0, 5, 0.0, None),
        rec(3, 4, 0, 2.0, Some("s")),
    ]);
    let s = a.summary().unwrap();
    assert_eq!(s.total_samples, 3);
    assert_eq!(s.graded_samples, 1);
    assert_eq!(s.correct_samples, 1);
    assert_eq!(s.words, 4);
    assert_eq!(s.accuracy, Some(1.0));
    assert_eq!(s.cross_entropy, Some(0.5));
    let sub = &s.subsets[0];
    assert_eq!(sub.samples, 2);
    assert_eq!(sub.graded_samples, 1);
    assert_eq!(sub.words, 4);
    assert_eq!(sub.accuracy, Some(1.0));
    assert_eq!(sub.cross_entropy, Some(0.5));
}

#[test]
fn all_zero_words_gives_null_ce_and_perplexity_but_valid_accuracy() {
    let a = agg_of(&[rec(1, 0, 0, 0.0, None), rec(2, 0, 0, 0.0, Some("z"))]);
    let s = a.summary().unwrap();
    assert_eq!(s.total_samples, 2);
    assert_eq!(s.accuracy, None);
    assert_eq!(s.cross_entropy, None);
    assert_eq!(s.perplexity, None);
    // The subset likewise reports null, never 0.
    assert_eq!(s.subsets[0].cross_entropy, None);
    assert_eq!(s.subsets[0].perplexity, None);
    assert_eq!(s.subsets[0].accuracy, None);
}

#[test]
fn one_wrong_word_makes_a_sample_incorrect() {
    let a = agg_of(&[
        rec(1, 5, 0, 1.0, None),
        rec(2, 5, 1, 1.0, None),
        rec(3, 5, 5, 1.0, None),
    ]);
    let s = a.summary().unwrap();
    assert_eq!(s.correct_samples, 1);
    assert_eq!(s.graded_samples, 3);
    assert!((s.accuracy.unwrap() - 1.0 / 3.0).abs() < 1e-16);
}

#[test]
fn duplicate_sample_ids_each_count() {
    let a = agg_of(&[rec(7, 3, 0, 1.5, None), rec(7, 3, 3, 1.5, None)]);
    let s = a.summary().unwrap();
    assert_eq!(s.total_samples, 2);
    assert_eq!(s.graded_samples, 2);
    assert_eq!(s.correct_samples, 1);
    assert_eq!(s.words, 6);
    assert_eq!(s.wrong_words, 3);
    assert_eq!(s.cross_entropy, Some(0.5));
}

#[test]
fn nan_sample_is_reported_and_excluded_everywhere_else() {
    let mut a = Aggregator::new();
    a.record(rec(1, 4, 0, 2.0, Some("a"))).unwrap();
    a.record(rec(2, 4, 4, f64::NAN, Some("a"))).unwrap();
    a.record(rec(3, 4, 4, f64::NAN, Some("b"))).unwrap();
    a.record(rec(4, 0, 0, f64::NAN, None)).unwrap();
    let s = a.summary().unwrap();
    assert_eq!(s.total_samples, 4);
    assert_eq!(s.graded_samples, 1);
    assert_eq!(s.correct_samples, 1);
    assert_eq!(s.words, 4);
    assert_eq!(s.wrong_words, 0);
    assert_eq!(s.accuracy, Some(1.0));
    assert_eq!(s.cross_entropy, Some(0.5));
    assert_eq!(s.anomalies.count, 3);
    assert_eq!(s.anomalies.sample_ids, vec![2, 3, 4]);
    // Subset counts exclude anomalies entirely.
    assert_eq!(s.subsets[0].label, "a");
    assert_eq!(s.subsets[0].samples, 1);
    assert_eq!(s.subsets[0].words, 4);
    // A subset consisting only of anomalies is still listed, with null metrics.
    assert_eq!(s.subsets[1].label, "b");
    assert_eq!(s.subsets[1].samples, 0);
    assert_eq!(s.subsets[1].cross_entropy, None);
    assert_eq!(s.subsets[1].accuracy, None);
}

#[test]
fn anomaly_ids_are_capped_deterministically() {
    let mut a = Aggregator::new();
    for i in 0..1000u64 {
        a.record(rec(i, 1, 0, f64::NAN, None)).unwrap();
    }
    let s = a.summary().unwrap();
    assert_eq!(s.anomalies.count, 1000);
    assert_eq!(s.anomalies.sample_ids.len(), 100);
    // Ascending, distinct, and all genuine anomalies.
    let ids = &s.anomalies.sample_ids;
    assert!(ids.windows(2).all(|w| w[0] < w[1]));
    assert!(ids.iter().all(|&i| i < 1000));
    // Deterministic across a rebuild with a different arrival order.
    let mut b = Aggregator::new();
    for i in (0..1000u64).rev() {
        b.record(rec(i, 1, 0, f64::NAN, None)).unwrap();
    }
    assert_eq!(b.summary().unwrap().anomalies, s.anomalies);
}

#[test]
fn unlabelled_samples_are_overall_only() {
    let a = agg_of(&[
        rec(1, 10, 0, 5.0, None),
        rec(2, 10, 10, 15.0, Some("s")),
    ]);
    let s = a.summary().unwrap();
    assert_eq!(s.words, 20);
    assert_eq!(s.cross_entropy, Some(1.0));
    assert_eq!(s.subsets.len(), 1);
    assert_eq!(s.subsets[0].label, "s");
    assert_eq!(s.subsets[0].words, 10);
    assert_eq!(s.subsets[0].cross_entropy, Some(1.5));
}

#[test]
fn declared_empty_subset_reports_null_not_zero() {
    let mut a = Aggregator::new();
    a.declare_label("never-seen").unwrap();
    a.record(rec(1, 2, 0, 1.0, None)).unwrap();
    let s = a.summary().unwrap();
    assert_eq!(s.subsets.len(), 1);
    let z = &s.subsets[0];
    assert_eq!(z.samples, 0);
    assert_eq!(z.accuracy, None);
    assert_eq!(z.cross_entropy, None);
    assert_eq!(z.perplexity, None);
}

#[test]
fn subsets_are_sorted_and_bounded() {
    let mut a = Aggregator::new();
    for i in 0..MAX_SUBSETS {
        let label = format!("subset-{i:02}");
        a.record(rec(i as u64, 1, 0, 1.0, Some(&label))).unwrap();
    }
    let s = a.summary().unwrap();
    assert_eq!(s.subsets.len(), MAX_SUBSETS);
    let mut labels: Vec<&str> = s.subsets.iter().map(|x| x.label.as_str()).collect();
    let sorted = {
        let mut v = labels.clone();
        v.sort();
        v
    };
    assert_eq!(labels, sorted);
    labels.clear();
    let err = a
        .record(rec(999, 1, 0, 1.0, Some("one-too-many")))
        .unwrap_err();
    assert_eq!(err, Error::TooManySubsets);
}

#[test]
fn label_length_and_empty_checks() {
    let mut a = Aggregator::new();
    let long = "x".repeat(MAX_LABEL_BYTES + 1);
    assert_eq!(
        a.record(rec(1, 1, 0, 1.0, Some(&long))).unwrap_err(),
        Error::LabelTooLong(MAX_LABEL_BYTES + 1)
    );
    assert_eq!(
        a.record(rec(1, 1, 0, 1.0, Some(""))).unwrap_err(),
        Error::EmptyLabel
    );
    assert!(a.record(rec(1, 1, 0, 1.0, Some(&"y".repeat(MAX_LABEL_BYTES))))
        .is_ok());
}

#[test]
fn per_word_average_weights_by_word_count() {
    // Two samples with very different word counts: the word average must not
    // be the mean of the two sample means.
    let a = agg_of(&[rec(1, 1, 0, 10.0, None), rec(2, 99, 0, 0.0, None)]);
    let s = a.summary().unwrap();
    assert_eq!(s.cross_entropy, Some(0.1));
    assert!((s.perplexity.unwrap() - 0.1f64.exp()).abs() < 1e-15);
}

#[test]
fn merge_adds_and_is_commutative() {
    let r1 = vec![rec(1, 10, 0, 1.0, Some("a")), rec(2, 5, 5, 2.0, None)];
    let r2 = vec![rec(3, 7, 0, 3.0, Some("b")), rec(4, 0, 0, 0.0, Some("a"))];
    let r3 = vec![rec(5, 1, 0, f64::NAN, None)];
    let a = agg_of(&r1);
    let b = agg_of(&r2);
    let c = agg_of(&r3);
    let mut ab = a.clone();
    ab.merge(&b).unwrap();
    let mut ba = b.clone();
    ba.merge(&a).unwrap();
    assert_eq!(ab.summary().unwrap(), ba.summary().unwrap());

    let mut abc = ab.clone();
    abc.merge(&c).unwrap();
    let mut acb = a.clone();
    acb.merge(&c).unwrap();
    acb.merge(&b).unwrap();
    assert_eq!(abc.summary().unwrap(), acb.summary().unwrap());

    // And the merged result equals a direct scan of all records.
    let all: Vec<Record<'_>> = r1.iter().chain(&r2).chain(&r3).copied().collect();
    let direct = agg_of(&all);
    assert_eq!(abc.summary().unwrap(), direct.summary().unwrap());
}

#[test]
fn merging_into_an_empty_state_is_identity() {
    let a = agg_of(&[rec(1, 3, 1, 2.0, Some("s")), rec(2, 0, 0, 0.0, None)]);
    let mut m = Aggregator::new();
    m.merge(&a).unwrap();
    assert_eq!(m.summary().unwrap(), a.summary().unwrap());
    assert_eq!(m.to_bytes(), a.to_bytes());
    let mut m2 = a.clone();
    m2.merge(&Aggregator::new()).unwrap();
    assert_eq!(m2.to_bytes(), a.to_bytes());
}

#[test]
fn merged_state_is_bounded_under_adversarial_anomaly_stream() {
    // 100k anomalies arriving in descending id order must not grow the id set.
    let mut a = Aggregator::new();
    for i in (0..100_000u64).rev() {
        a.record(rec(i, 1, 0, f64::NAN, None)).unwrap();
    }
    let s = a.summary().unwrap();
    assert_eq!(s.anomalies.count, 100_000);
    assert_eq!(s.anomalies.sample_ids.len(), 100);
    assert!(s.anomalies.sample_ids.iter().all(|&i| i < 100));
}

#[test]
fn errors_leave_state_unchanged() {
    let mut a = agg_of(&[rec(1, 2, 0, 1.0, Some("s"))]);
    let before = a.to_bytes();
    let mut b = Aggregator::new();
    for i in 0..MAX_SUBSETS as u64 {
        b.record(rec(i, 1, 0, 1.0, Some(&format!("l{i}"))))
            .unwrap();
    }
    assert_eq!(a.merge(&b).unwrap_err(), Error::TooManySubsets);
    assert_eq!(a.to_bytes(), before);

    // A rejected record must not have bumped the sample total or any stat.
    let mut c = agg_of(&[rec(1, 2, 0, 1.0, Some("s"))]);
    let before_c = c.to_bytes();
    assert!(c.record(rec(2, 5, 0, 2.0, Some(""))).is_err());
    assert!(c
        .record(rec(3, 5, 0, 2.0, Some(&"x".repeat(MAX_LABEL_BYTES + 1))))
        .is_err());
    assert_eq!(c.to_bytes(), before_c);
}
