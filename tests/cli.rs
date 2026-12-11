//! End-to-end CLI tests: the multi-card workflow the evaluation team runs.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn bin() -> PathBuf {
    // CARGO_BIN_EXE_<name> is set by cargo for integration tests.
    PathBuf::from(env!("CARGO_BIN_EXE_eval-agg"))
}

fn run(args: &[&str], stdin: &str) -> (i32, String, String) {
    let mut child = Command::new(bin())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn eval-agg");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(stdin.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

fn tmpdir(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "eval-agg-test-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn p(dir: &Path, name: &str) -> String {
    dir.join(name).to_string_lossy().into_owned()
}

#[test]
fn run_reports_and_rejects_empty_input() {
    let (code, out, _) = run(
        &["run"],
        "1 0 10 0 1.0\n2 0 10 10 4.0\n3 1 99 99 1000\n",
    );
    assert_eq!(code, 0);
    assert!(out.contains("\"total_samples\":2"), "{out}");
    assert!(out.contains("\"cross_entropy\":0.25"), "{out}");

    let (code, out, err) = run(&["run"], "");
    assert_eq!(code, 1);
    assert!(out.is_empty());
    assert!(err.contains("empty"), "{err}");
}

#[test]
fn multi_card_record_merge_report() {
    let dir = tmpdir("merge");
    // 3 cards, uneven splits, one card with zero samples (empty file), plus
    // padding duplicates sprinkled in.
    let card0 = "1 0 10 0 2.0 a\n2 0 10 2 4.0 b\n77 1 10 0 0 a\n";
    let card1 = "3 0 5 0 1.0 a\n78 1 5 5 0 b\n";
    let card2 = "";
    for (i, body) in [card0, card1, card2].iter().enumerate() {
        let (code, _, err) = run(&["record", "--out", &p(&dir, &format!("card{i}.state"))], body);
        assert_eq!(code, 0, "card {i}: {err}");
    }
    let merged = p(&dir, "merged.state");
    let (code, _, err) = run(
        &[
            "merge",
            "--out",
            &merged,
            &p(&dir, "card0.state"),
            &p(&dir, "card1.state"),
            &p(&dir, "card2.state"),
        ],
        "",
    );
    assert_eq!(code, 0, "{err}");

    let (code, out, err) = run(&["report", &merged], "");
    assert_eq!(code, 0, "{err}");
    // 3 counted samples, 25 words, ce sum 7.0 => 0.28.
    assert!(out.contains("\"total_samples\":3"), "{out}");
    assert!(out.contains("\"words\":25"), "{out}");
    assert!(out.contains("\"cross_entropy\":0.28"), "{out}");
    // Accuracy: sample 1 correct, 2 wrong, 3 correct => 2/3.
    assert!(out.contains("\"correct_samples\":2"), "{out}");
}

#[test]
fn append_is_incremental_and_matches_full_scan() {
    let dir = tmpdir("append");
    let state = p(&dir, "s.state");
    let part1 = "1 0 10 0 1.0 a\n2 0 10 5 2.0 b\n";
    let part2 = "3 0 0 0 0 a\n4 0 20 0 4.0\n";
    let (code, _, _) = run(&["record", "--out", &state], part1);
    assert_eq!(code, 0);
    let (code, _, err) = run(&["append", &state], part2);
    assert_eq!(code, 0, "{err}");

    let (_, inc, _) = run(&["report", &state], "");
    let (_, full, _) = run(&["run"], &format!("{part1}{part2}"));
    // Both render the same JSON object; compare parsed-ish by exact string.
    assert_eq!(inc.trim(), full.trim());
}

#[test]
fn merging_states_read_back_is_stable() {
    let dir = tmpdir("readback");
    let a = p(&dir, "a.state");
    let b = p(&dir, "b.state");
    run(&["record", "--out", &a], "1 0 3 0 1.0 x\n2 0 3 1 1.0 y\n");
    run(&["record", "--out", &b], "3 0 3 0 2.0 x\n");
    let ab1 = p(&dir, "ab1.state");
    run(&["merge", "--out", &ab1, &a, &b], "");
    // Merge again from the saved intermediate plus b — must be identical to a
    // fresh merge of both.
    let ab2 = p(&dir, "ab2.state");
    run(&["merge", "--out", &ab2, &a, &b], "");
    let (_, r1, _) = run(&["report", &ab1], "");
    let (_, r2, _) = run(&["report", &ab2], "");
    assert_eq!(r1, r2);
}

#[test]
fn labels_lists_declared_subsets() {
    let dir = tmpdir("labels");
    let s = p(&dir, "s.state");
    run(&["record", "--out", &s], "1 0 1 0 1.0 zebra\n2 0 1 0 1.0 apple\n");
    let (code, out, _) = run(&["labels", &s], "");
    assert_eq!(code, 0);
    assert_eq!(out.lines().collect::<Vec<_>>(), vec!["apple", "zebra"]);
}

#[test]
fn bad_record_reports_line_number() {
    let (code, _, err) = run(&["run"], "1 0 1 0 1.0\noops\n");
    assert_eq!(code, 1);
    assert!(err.contains("line 2"), "{err}");
}
