//! Deterministic JSON rendering of a [`Summary`].
//!
//! Hand-rolled so the library has no dependencies and the output is stable
//! byte for byte. `null` marks undefined metrics (empty subsets, all-zero
//! word counts); numbers use the shortest round-tripping form via `std`'s
//! `f64` `Display`.

use crate::{Anomalies, Summary, SubsetSummary};

/// Escape a string into JSON (UTF-8 passed through, controls escaped).
fn escape(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) => {
            // `Display` for f64 never emits NaN/inf here: metrics are finite.
            let s = format!("{x}");
            s
        }
        None => "null".to_owned(),
    }
}

fn stats_fields(out: &mut String, s: &SubsetSummary) {
    out.push_str(&format!("\"samples\":{},", s.samples));
    out.push_str(&format!("\"graded_samples\":{},", s.graded_samples));
    out.push_str(&format!("\"correct_samples\":{},", s.correct_samples));
    out.push_str(&format!("\"words\":{},", s.words));
    out.push_str(&format!("\"wrong_words\":{},", s.wrong_words));
    out.push_str(&format!("\"accuracy\":{},", opt_f64(s.accuracy)));
    out.push_str(&format!("\"cross_entropy\":{},", opt_f64(s.cross_entropy)));
    out.push_str(&format!("\"perplexity\":{}", opt_f64(s.perplexity)));
}

fn anomalies_json(a: &Anomalies) -> String {
    let ids: Vec<String> = a.sample_ids.iter().map(|i| i.to_string()).collect();
    format!(
        "{{\"count\":{},\"sample_ids\":[{}]}}",
        a.count,
        ids.join(",")
    )
}

/// Render `summary` as a single-line or indented JSON object.
pub fn summary_to_json(summary: &Summary, pretty: bool) -> String {
    let mut out = String::with_capacity(512);
    if pretty {
        write_pretty(&mut out, summary);
    } else {
        write_compact(&mut out, summary);
    }
    out
}

fn write_compact(out: &mut String, summary: &Summary) {
    out.push('{');
    out.push_str(&format!("\"total_samples\":{},", summary.total_samples));
    let root = SubsetSummary {
        label: String::new(),
        samples: summary.total_samples,
        graded_samples: summary.graded_samples,
        correct_samples: summary.correct_samples,
        words: summary.words,
        wrong_words: summary.wrong_words,
        accuracy: summary.accuracy,
        cross_entropy: summary.cross_entropy,
        perplexity: summary.perplexity,
    };
    stats_fields(out, &root);
    out.push(',');
    out.push_str(&format!("\"anomalies\":{},", anomalies_json(&summary.anomalies)));
    out.push_str("\"subsets\":{");
    for (i, s) in summary.subsets.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        escape(out, &s.label);
        out.push_str(":{");
        stats_fields(out, s);
        out.push('}');
    }
    out.push_str("}}");
}

fn write_pretty(out: &mut String, summary: &Summary) {
    out.push_str("{\n");
    out.push_str(&format!("  \"total_samples\": {},\n", summary.total_samples));
    out.push_str(&format!("  \"graded_samples\": {},\n", summary.graded_samples));
    out.push_str(&format!("  \"correct_samples\": {},\n", summary.correct_samples));
    out.push_str(&format!("  \"words\": {},\n", summary.words));
    out.push_str(&format!("  \"wrong_words\": {},\n", summary.wrong_words));
    out.push_str(&format!("  \"accuracy\": {},\n", opt_f64(summary.accuracy)));
    out.push_str(&format!("  \"cross_entropy\": {},\n", opt_f64(summary.cross_entropy)));
    out.push_str(&format!("  \"perplexity\": {},\n", opt_f64(summary.perplexity)));
    out.push_str(&format!("  \"anomalies\": {},\n", anomalies_json(&summary.anomalies)));
    out.push_str("  \"subsets\": {");
    for (i, s) in summary.subsets.iter().enumerate() {
        out.push_str(if i == 0 { "\n" } else { ",\n" });
        out.push_str("    ");
        escape(out, &s.label);
        out.push_str(": {\n");
        out.push_str(&format!("      \"samples\": {},\n", s.samples));
        out.push_str(&format!("      \"graded_samples\": {},\n", s.graded_samples));
        out.push_str(&format!("      \"correct_samples\": {},\n", s.correct_samples));
        out.push_str(&format!("      \"words\": {},\n", s.words));
        out.push_str(&format!("      \"wrong_words\": {},\n", s.wrong_words));
        out.push_str(&format!("      \"accuracy\": {},\n", opt_f64(s.accuracy)));
        out.push_str(&format!("      \"cross_entropy\": {},\n", opt_f64(s.cross_entropy)));
        out.push_str(&format!("      \"perplexity\": {}\n", opt_f64(s.perplexity)));
        out.push_str("    }");
    }
    if summary.subsets.is_empty() {
        out.push_str("}\n");
    } else {
        out.push_str("\n  }\n");
    }
    out.push('}');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes() {
        let mut s = String::new();
        escape(&mut s, "a\"b\\c\n\u{1}");
        assert_eq!(s, "\"a\\\"b\\\\c\\n\\u0001\"");
    }

    #[test]
    fn null_metrics() {
        assert_eq!(opt_f64(None), "null");
        assert_eq!(opt_f64(Some(0.0)), "0");
    }
}
