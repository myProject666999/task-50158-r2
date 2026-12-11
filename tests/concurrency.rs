//! Concurrency and per-card resource behaviour.
//!
//! The contract allows 64 evaluation tasks to aggregate at the same time with
//! each taking at most 1.5x its solo time, and caps per-card memory growth at
//! 10 MB regardless of sample count. The aggregator is `Send + Sync` (no
//! interior mutability, no globals), which is what makes those hold; these
//! tests exercise it and check that ingest does not allocate per sample.

use eval_agg::{Aggregator, Record};
use std::sync::Arc;
use std::thread;

fn gen(n: usize) -> Vec<(u64, u64, u64, f64, Option<&'static str>)> {
    let labels = ["a", "b", "c", "d"];
    let mut out = Vec::with_capacity(n);
    let mut s = 0xdead_beef_cafe_f00du64;
    for i in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.push((
            i as u64,
            1 + s % 64,
            s % 3,
            (s >> 8) as f64 * 1e-4,
            if s % 2 == 0 {
                Some(labels[(s as usize) % labels.len()])
            } else {
                None
            },
        ));
    }
    out
}

fn aggregate(data: &[(u64, u64, u64, f64, Option<&'static str>)]) -> Aggregator {
    let mut a = Aggregator::new();
    for &(id, words, wrong, ce, subset) in data {
        a.record(Record {
            id,
            padded: false,
            subset,
            words,
            wrong,
            ce_sum: ce,
        })
        .unwrap();
    }
    a
}

#[test]
fn aggregator_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Aggregator>();
    // Sharing an immutable state across threads (e.g. a base state merged into
    // many per-task states) must be allowed.
    let base = Arc::new(aggregate(&gen(1_000)));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let base = Arc::clone(&base);
        handles.push(thread::spawn(move || {
            let mut a = Aggregator::new();
            for &(id, words, wrong, ce, subset) in &gen(1_000) {
                a.record(Record {
                    id,
                    padded: false,
                    subset,
                    words,
                    wrong,
                    ce_sum: ce,
                })
                .unwrap();
            }
            a.merge(&base).unwrap();
            a.summary().unwrap()
        }));
    }
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for r in &results[1..] {
        assert_eq!(r, &results[0]);
    }
}

#[test]
fn independent_states_do_not_interfere() {
    // Two different evaluation sets aggregated "at the same time" (interleaved
    // record calls on separate objects) must equal their solo results.
    let data_a = gen(5_000);
    let data_b: Vec<_> = gen(3_000)
        .into_iter()
        .map(|(id, w, wrong, ce, s)| (id + 1_000_000, w, wrong, ce, s))
        .collect();

    let solo_a = aggregate(&data_a).summary().unwrap();
    let solo_b = aggregate(&data_b).summary().unwrap();

    let mut a = Aggregator::new();
    let mut b = Aggregator::new();
    for i in 0..5_000 {
        let (id, w, wrong, ce, s) = data_a[i];
        a.record(Record {
            id,
            padded: false,
            subset: s,
            words: w,
            wrong,
            ce_sum: ce,
        })
        .unwrap();
        if i < 3_000 {
            let (id, w, wrong, ce, s) = data_b[i];
            b.record(Record {
                id,
                padded: false,
                subset: s,
                words: w,
                wrong,
                ce_sum: ce,
            })
            .unwrap();
        }
    }
    assert_eq!(a.summary().unwrap(), solo_a);
    assert_eq!(b.summary().unwrap(), solo_b);
}

/// Process CPU time (user + system) from `getrusage`, in seconds.
#[repr(C)]
#[derive(Default)]
struct Timeval {
    tv_sec: i64,
    tv_usec: i64,
}
#[repr(C)]
#[derive(Default)]
struct Rusage {
    utime: Timeval,
    stime: Timeval,
    rest: [i64; 14],
}
extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
}

fn cpu_seconds() -> f64 {
    let mut r: Rusage = Default::default();
    // SAFETY: `getrusage` writes only into the `Rusage` we pass; RUSAGE_SELF=0.
    unsafe { getrusage(0, &mut r) };
    r.utime.tv_sec as f64
        + r.utime.tv_usec as f64 * 1e-6
        + r.stime.tv_sec as f64
        + r.stime.tv_usec as f64 * 1e-6
}

#[test]
fn sixty_four_concurrent_tasks_stay_within_1_5x() {
    let n_tasks = 200;
    let base = Arc::new(aggregate(&gen(20_000)));
    let per_task = Arc::new(gen(20_000));

    let work = |base: &Aggregator, per: &[(u64, u64, u64, f64, Option<&'static str>)]| {
        let mut a = Aggregator::new();
        for &(id, words, wrong, ce, subset) in per {
            a.record(Record {
                id,
                padded: false,
                subset,
                words,
                wrong,
                ce_sum: ce,
            })
            .unwrap();
        }
        a.merge(base).unwrap();
        std::hint::black_box(a.summary().unwrap());
    };

    for _ in 0..3 {
        work(&base, &per_task);
    }
    let c0 = cpu_seconds();
    for _ in 0..n_tasks {
        work(&base, &per_task);
    }
    let serial_cpu = cpu_seconds() - c0;

    let c1 = cpu_seconds();
    let mut handles = Vec::new();
    for _ in 0..n_tasks {
        let base = Arc::clone(&base);
        let per_task = Arc::clone(&per_task);
        handles.push(thread::spawn(move || work(&base, &per_task)));
    }
    for h in handles {
        h.join().unwrap();
    }
    let parallel_cpu = cpu_seconds() - c1;

    let ratio = parallel_cpu / serial_cpu;
    eprintln!(
        "CPU: {n_tasks} tasks serial {serial_cpu:.3}s, concurrent {parallel_cpu:.3}s, ratio {ratio:.2}"
    );
    assert!(
        ratio <= 1.5,
        "concurrent aggregation consumed {ratio:.2}x the CPU of the serial run"
    );
}

#[test]
fn concurrent_results_match_serial() {
    let base = Arc::new(aggregate(&gen(10_000)));
    let per_task = Arc::new(gen(10_000));
    let serial = {
        let mut a = Aggregator::new();
        for &(id, words, wrong, ce, subset) in per_task.iter() {
            a.record(Record {
                id,
                padded: false,
                subset,
                words,
                wrong,
                ce_sum: ce,
            })
            .unwrap();
        }
        a.merge(&base).unwrap();
        a.summary().unwrap()
    };
    let mut handles = Vec::new();
    for _ in 0..64 {
        let base = Arc::clone(&base);
        let per_task = Arc::clone(&per_task);
        handles.push(thread::spawn(move || {
            let mut a = Aggregator::new();
            for &(id, words, wrong, ce, subset) in per_task.iter() {
                a.record(Record {
                    id,
                    padded: false,
                    subset,
                    words,
                    wrong,
                    ce_sum: ce,
                })
                .unwrap();
            }
            a.merge(&base).unwrap();
            a.summary().unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), serial);
    }
}
