//! Line-oriented record input, one sample per line.
//!
//! A record line is whitespace-separated fields, in order:
//!
//! ```text
//! <id> <padded> <words> <wrong> <ce_sum> [subset_label]
//! ```
//!
//! * `padded` is `0`/`1`, `false`/`true`, or `-`/`pad` (a padding duplicate).
//! * `ce_sum` accepts finite decimals, `nan`, and `inf` (any case).
//! * The optional last field is the subset label, taken verbatim (it may
//!   contain spaces only if quoted with double quotes; backslash escapes
//!   `\"` and `\\` inside quotes). An empty quoted label `""` is rejected —
//!   use no field for an unlabelled sample.
//!
//! This is the format the CLI reads and the format encoded by
//! [`crate::Aggregator`] consumers; the library's [`crate::Record`] API is the
//! stable programmatic interface.

use crate::{Record, MAX_LABEL_BYTES};

/// Parse one record line (without its trailing newline).
///
/// The returned [`Record`] borrows the label from `line`.
pub fn parse_record_line(line: &str) -> Result<Record<'_>, String> {
    let mut it = Fields::new(line);
    let id = it.next()?.parse::<u64>().map_err(|e| format!("id: {e}"))?;
    let padded = match it.next()? {
        "0" | "false" | "no" | "n" | "-" | "pad" => false,
        "1" | "true" | "yes" | "y" | "+" | "real" => true,
        other => return Err(format!("padded flag: {other:?}")),
    };
    let words = it.next()?.parse::<u64>().map_err(|e| format!("words: {e}"))?;
    let wrong = it.next()?.parse::<u64>().map_err(|e| format!("wrong: {e}"))?;
    let ce_sum = parse_f64(it.next()?).map_err(|e| format!("ce_sum: {e}"))?;
    let subset = it.rest_optional_label()?;
    Ok(Record {
        id,
        padded,
        subset,
        words,
        wrong,
        ce_sum,
    })
}

fn parse_f64(s: &str) -> Result<f64, std::num::ParseFloatError> {
    s.parse::<f64>()
}

struct Fields<'a> {
    s: &'a str,
    pos: usize,
}

impl<'a> Fields<'a> {
    fn new(s: &'a str) -> Self {
        Fields { s, pos: 0 }
    }

    fn skip_ws(&mut self) {
        let b = self.s.as_bytes();
        while self.pos < b.len() && (b[self.pos] == b' ' || b[self.pos] == b'\t') {
            self.pos += 1;
        }
    }

    fn next(&mut self) -> Result<&'a str, String> {
        self.skip_ws();
        let b = self.s.as_bytes();
        if self.pos >= b.len() {
            return Err("unexpected end of line".into());
        }
        let start = self.pos;
        while self.pos < b.len() && b[self.pos] != b' ' && b[self.pos] != b'\t' {
            self.pos += 1;
        }
        Ok(&self.s[start..self.pos])
    }

    /// Consume the optional trailing label: a quoted string or one token.
    fn rest_optional_label(&mut self) -> Result<Option<&'a str>, String> {
        self.skip_ws();
        let b = self.s.as_bytes();
        if self.pos >= b.len() {
            return Ok(None);
        }
        if b[self.pos] == b'"' {
            return unquote(&self.s[self.pos..]).map(Some);
        }
        let start = self.pos;
        // Everything to end of line is the label (labels may contain spaces
        // when unquoted, which keeps simple writers simple).
        let label = &self.s[start..];
        let label = label.trim_end_matches([' ', '\t', '\r']);
        check_label(label)?;
        Ok(Some(label))
    }
}

/// Borrow a double-quoted label.
///
/// Escapes are rejected here (they would change the length or need an
/// allocation); [`parse_record_line_owned`] accepts them.
fn unquote(s: &str) -> Result<&str, String> {
    if !s.starts_with('"') {
        return Err("expected a quoted label".into());
    }
    // Find the closing quote, honouring backslash escapes.
    let bytes = s.as_bytes();
    let mut i = 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                return Err("escaped label: use parse_record_line_owned".into());
            }
            b'"' => {
                let label = &s[1..i];
                if !s[i + 1..].trim().is_empty() {
                    return Err("trailing characters after quoted label".into());
                }
                check_label(label)?;
                return Ok(label);
            }
            _ => i += 1,
        }
    }
    Err("unterminated quoted label".into())
}

fn check_label(label: &str) -> Result<(), String> {
    if label.is_empty() {
        return Err("empty subset label; omit the field for an unlabelled sample".into());
    }
    if label.len() > MAX_LABEL_BYTES {
        return Err(format!("subset label is {} bytes, limit is {MAX_LABEL_BYTES}", label.len()));
    }
    Ok(())
}

/// Parse a line into an owned record, supporting escapes in quoted labels.
///
/// Quoted labels follow JSON string escaping for `\\`, `\"`, `\n`, `\r`,
/// `\t`, `\uXXXX`; this is the only difference from [`parse_record_line`].
pub fn parse_record_line_owned(line: &str) -> Result<OwnedRecord, String> {
    let mut it = Fields::new(line);
    let id = it.next()?.parse::<u64>().map_err(|e| format!("id: {e}"))?;
    let padded = match it.next()? {
        "0" | "false" | "no" | "n" | "-" | "pad" => false,
        "1" | "true" | "yes" | "y" | "+" | "real" => true,
        other => return Err(format!("padded flag: {other:?}")),
    };
    let words = it.next()?.parse::<u64>().map_err(|e| format!("words: {e}"))?;
    let wrong = it.next()?.parse::<u64>().map_err(|e| format!("wrong: {e}"))?;
    let ce_sum = parse_f64(it.next()?).map_err(|e| format!("ce_sum: {e}"))?;
    it.skip_ws();
    let rest = &line[it.pos..];
    let rest = rest.trim();
    let subset = if rest.is_empty() {
        None
    } else if rest.starts_with('"') {
        Some(unquote_owned(rest)?)
    } else {
        check_label(rest)?;
        Some(rest.to_owned())
    };
    Ok(OwnedRecord {
        id,
        padded,
        subset,
        words,
        wrong,
        ce_sum,
    })
}

fn unquote_owned(s: &str) -> Result<String, String> {
    let mut out = String::new();
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'"') {
        return Err("expected a quoted label".into());
    }
    let mut i = 1;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                if !s[i + 1..].trim().is_empty() {
                    return Err("trailing characters after quoted label".into());
                }
                check_label(&out)?;
                return Ok(out);
            }
            b'\\' => {
                i += 1;
                if i >= bytes.len() {
                    break;
                }
                match bytes[i] {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if i + 4 >= bytes.len() {
                            return Err("short \\u escape".into());
                        }
                        let hex = &s[i + 1..i + 5];
                        let cp = u32::from_str_radix(hex, 16)
                            .map_err(|e| format!("bad \\u escape: {e}"))?;
                        out.push(
                            char::from_u32(cp).ok_or_else(|| "invalid code point".to_string())?,
                        );
                        i += 4;
                    }
                    other => return Err(format!("bad escape \\{}", other as char)),
                }
                i += 1;
            }
            _ => {
                let ch = s[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    Err("unterminated quoted label".into())
}

/// Owned variant of [`Record`].
#[derive(Debug, Clone, PartialEq)]
pub struct OwnedRecord {
    pub id: u64,
    pub padded: bool,
    pub subset: Option<String>,
    pub words: u64,
    pub wrong: u64,
    pub ce_sum: f64,
}

impl OwnedRecord {
    pub fn as_record(&self) -> Record<'_> {
        Record {
            id: self.id,
            padded: self.padded,
            subset: self.subset.as_deref(),
            words: self.words,
            wrong: self.wrong,
            ce_sum: self.ce_sum,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic() {
        let r = parse_record_line("42 0 10 2 3.5 news").unwrap();
        assert_eq!(r.id, 42);
        assert!(!r.padded);
        assert_eq!(r.words, 10);
        assert_eq!(r.wrong, 2);
        assert_eq!(r.ce_sum, 3.5);
        assert_eq!(r.subset, Some("news"));
    }

    #[test]
    fn padded_and_no_label() {
        let r = parse_record_line("7 1 0 0 0").unwrap();
        assert!(r.padded);
        assert_eq!(r.subset, None);
    }

    #[test]
    fn nan_ce() {
        let r = parse_record_line("9 0 3 1 NaN").unwrap();
        assert!(r.ce_sum.is_nan());
    }

    #[test]
    fn quoted_label_with_space() {
        let r = parse_record_line("1 0 1 0 0.5 \"a b\"").unwrap();
        assert_eq!(r.subset, Some("a b"));
    }

    #[test]
    fn unquoted_label_with_space_is_full_rest() {
        let r = parse_record_line("1 0 1 0 0.5 a b").unwrap();
        assert_eq!(r.subset, Some("a b"));
    }

    #[test]
    fn owned_escapes() {
        let r = parse_record_line_owned("1 0 1 0 0.5 \"a\\\\b\\\"c\"").unwrap();
        assert_eq!(r.subset.as_deref(), Some("a\\b\"c"));
    }
}
