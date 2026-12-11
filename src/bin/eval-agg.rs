//! `eval-agg` — aggregate per-card sample records into evaluation metrics.
//!
//! Subcommands:
//!
//! * `record` : read record lines from a file or stdin, write a state file.
//! * `merge`  : merge several state files into one.
//! * `report` : print the JSON metrics for a state file.
//! * `run`    : `record` + `report` in one step (the simple path).
//! * `append` : merge more record lines into an existing state file.
//!
//! States are canonical, small (≤ ~13 KB) and bit-exact across a byte round
//! trip, which is what makes them safe to ship between cards.

use eval_agg::{Aggregator, Error, MAX_ANOMALY_IDS};
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "\
eval-agg — partition-independent evaluation metrics

USAGE:
  eval-agg run    [--pretty] [FILE]           read records, print JSON report
  eval-agg record [--out STATE] [FILE]        read records, write a state file
  eval-agg report [--pretty] STATE            print JSON for a state file
  eval-agg merge  --out STATE STATE...        merge state files
  eval-agg append STATE [FILE]                add records to a state file
  eval-agg labels STATE                       list declared subset labels

FILE defaults to standard input; '-' means standard input.
Exit status: 0 success, 1 error (bad input, empty set, I/O).
";

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprint!("{USAGE}");
        return ExitCode::from(2);
    }
    let cmd = args.remove(0);
    match cmd.as_str() {
        "run" => cmd_run(args),
        "record" => cmd_record(args),
        "report" => cmd_report(args),
        "merge" => cmd_merge(args),
        "append" => cmd_append(args),
        "labels" => cmd_labels(args),
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("eval-agg: unknown command {other:?}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn fail(e: impl std::fmt::Display) -> ExitCode {
    eprintln!("eval-agg: {e}");
    ExitCode::FAILURE
}

/// Feed every record line of `reader` into `agg`.
fn ingest<R: BufRead>(agg: &mut Aggregator, reader: R) -> Result<u64, Box<dyn std::error::Error>> {
    let mut lines = 0u64;
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("read error at line {}: {e}", idx + 1))?;
        let line = line.strip_suffix('\r').unwrap_or(&line);
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let rec = eval_agg::text::parse_record_line_owned(line)
            .map_err(|e| format!("line {}: {e}", idx + 1))?;
        agg.record(rec.as_record())
            .map_err(|e| format!("line {}: {e}", idx + 1))?;
        lines += 1;
    }
    Ok(lines)
}

fn open_input(path: Option<&str>) -> Result<Box<dyn BufRead>, String> {
    match path {
        None | Some("-") => Ok(Box::new(BufReader::new(io::stdin()))),
        Some(p) => {
            let f = fs::File::open(p).map_err(|e| format!("{p}: {e}"))?;
            Ok(Box::new(BufReader::new(f)))
        }
    }
}

fn cmd_run(args: Vec<String>) -> ExitCode {
    let mut pretty = false;
    let mut files = Vec::new();
    for a in args {
        if a == "--pretty" || a == "-p" {
            pretty = true;
        } else if a.starts_with('-') && a != "-" {
            return fail(format!("unknown option {a:?}"));
        } else {
            files.push(a);
        }
    }
    if files.len() > 1 {
        return fail("expected at most one input file");
    }
    let mut agg = Aggregator::new();
    let input = open_input(files.first().map(String::as_str));
    let reader = match input {
        Ok(r) => r,
        Err(e) => return fail(e),
    };
    if let Err(e) = ingest(&mut agg, reader) {
        return fail(e);
    }
    match agg.summary() {
        Ok(s) => {
            let out = if pretty {
                s.to_json_pretty()
            } else {
                s.to_json()
            };
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(Error::EmptyEvalSet) => fail(Error::EmptyEvalSet),
        Err(e) => fail(e),
    }
}

fn cmd_report(args: Vec<String>) -> ExitCode {
    let mut pretty = false;
    let mut state: Option<String> = None;
    for a in args {
        if a == "--pretty" || a == "-p" {
            pretty = true;
        } else if a.starts_with('-') && a != "-" {
            return fail(format!("unknown option {a:?}"));
        } else if state.is_none() {
            state = Some(a);
        } else {
            return fail("report takes exactly one state file");
        }
    }
    let Some(state) = state else {
        return fail("report needs a state file");
    };
    let agg = match read_state(&state) {
        Ok(a) => a,
        Err(e) => return fail(e),
    };
    match agg.summary() {
        Ok(s) => {
            let out = if pretty {
                s.to_json_pretty()
            } else {
                s.to_json()
            };
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(e) => fail(e),
    }
}

fn cmd_record(args: Vec<String>) -> ExitCode {
    let mut out: Option<PathBuf> = None;
    let mut file: Option<String> = None;
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" | "-o" => match it.next() {
                Some(v) => out = Some(PathBuf::from(v)),
                None => return fail("--out needs a path"),
            },
            "-" => file = Some("-".into()),
            _ if a.starts_with('-') => return fail(format!("unknown option {a:?}")),
            _ => {
                if file.is_some() {
                    return fail("expected at most one input file");
                }
                file = Some(a);
            }
        }
    }
    let mut agg = Aggregator::new();
    let reader = match open_input(file.as_deref()) {
        Ok(r) => r,
        Err(e) => return fail(e),
    };
    if let Err(e) = ingest(&mut agg, reader) {
        return fail(e);
    }
    write_state(&agg, out.as_deref())
}

fn write_state(agg: &Aggregator, out: Option<&Path>) -> ExitCode {
    let bytes = agg.to_bytes();
    match out {
        Some(p) => match fs::write(p, &bytes) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => fail(format!("{}: {e}", p.display())),
        },
        None => {
            let mut stdout = io::stdout().lock();
            match stdout.write_all(&bytes).and_then(|_| stdout.flush()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => fail(e),
            }
        }
    }
}

fn read_state(path: &str) -> Result<Aggregator, String> {
    let mut f = fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).map_err(|e| format!("{path}: {e}"))?;
    Aggregator::from_bytes(&buf).map_err(|e| format!("{path}: {e}"))
}

fn cmd_merge(args: Vec<String>) -> ExitCode {
    let mut out: Option<PathBuf> = None;
    let mut inputs = Vec::new();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" | "-o" => match it.next() {
                Some(v) => out = Some(PathBuf::from(v)),
                None => return fail("--out needs a path"),
            },
            _ if a.starts_with('-') && a != "-" => return fail(format!("unknown option {a:?}")),
            _ => inputs.push(a),
        }
    }
    if inputs.is_empty() {
        return fail("merge needs at least one state file");
    }
    let mut agg = Aggregator::new();
    for path in &inputs {
        let part = match read_state(path) {
            Ok(p) => p,
            Err(e) => return fail(e),
        };
        if let Err(e) = agg.merge(&part) {
            return fail(format!("{path}: {e}"));
        }
    }
    write_state(&agg, out.as_deref())
}

fn cmd_append(args: Vec<String>) -> ExitCode {
    let mut state: Option<String> = None;
    let mut file: Option<String> = None;
    for a in args {
        if a == "-" {
            file = Some("-".into());
        } else if a.starts_with('-') {
            return fail(format!("unknown option {a:?}"));
        } else if state.is_none() {
            state = Some(a);
        } else if file.is_none() {
            file = Some(a);
        } else {
            return fail("too many arguments");
        }
    }
    let Some(state) = state else {
        return fail("append needs a state file");
    };
    let mut agg = match read_state(&state) {
        Ok(a) => a,
        Err(e) => return fail(e),
    };
    let reader = match open_input(file.as_deref()) {
        Ok(r) => r,
        Err(e) => return fail(e),
    };
    if let Err(e) = ingest(&mut agg, reader) {
        return fail(e);
    }
    write_state(&agg, Some(Path::new(&state)))
}

fn cmd_labels(args: Vec<String>) -> ExitCode {
    if args.len() != 1 {
        return fail("labels needs exactly one state file");
    }
    let agg = match read_state(&args[0]) {
        Ok(a) => a,
        Err(e) => return fail(e),
    };
    let _ = MAX_ANOMALY_IDS;
    for s in agg.label_list() {
        println!("{s}");
    }
    ExitCode::SUCCESS
}
