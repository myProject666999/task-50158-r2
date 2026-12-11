//! Canonical binary encoding of [`Aggregator`] state.
//!
//! Layout (all integers LEB128 unsigned varints unless noted):
//!
//! ```text
//! magic      4 bytes  "EVA2"
//! version    u8
//! total      varint
//! stats      samples, graded, correct, words, wrong, ce.hi (f64 LE), ce.lo
//! nan_count  varint
//! nan_ids    varint n, then n varints (ascending, n <= MAX_ANOMALY_IDS)
//! subsets    varint m, then m × { label_len, label bytes, stats }
//! ```
//!
//! Each stats block is six varints plus two `f64` words, keeping the codec
//! trivial and the total size bounded (worst case 64 subsets × 128-byte
//! labels ≈ 12.3 KB, comfortably inside the 16 KB exchange budget).

use crate::dd::Dd;
use crate::{Aggregator, Error, Stats, SubsetSlot, MAX_ANOMALY_IDS, MAX_LABEL_BYTES, MAX_SUBSETS};

const MAGIC: &[u8; 4] = b"EVA2";
const VERSION: u8 = 1;

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn put_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_dd(out: &mut Vec<u8>, d: Dd) {
    put_f64(out, d.hi);
    put_f64(out, d.lo);
}

fn put_stats(out: &mut Vec<u8>, s: &Stats) {
    put_varint(out, s.samples);
    put_varint(out, s.graded);
    put_varint(out, s.correct);
    put_varint(out, s.words);
    put_varint(out, s.wrong);
    put_dd(out, s.ce);
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self.pos.checked_add(n).ok_or(Error::MalformedState("length overflow"))?;
        if end > self.buf.len() {
            return Err(Error::MalformedState("truncated"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }

    fn varint(&mut self) -> Result<u64, Error> {
        let mut v: u64 = 0;
        let mut shift = 0u32;
        loop {
            let b = self.u8()?;
            if shift >= 64 {
                return Err(Error::MalformedState("varint overflow"));
            }
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
            shift += 7;
        }
    }

    fn f64(&mut self) -> Result<f64, Error> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes(b.try_into().unwrap()))
    }

    fn dd(&mut self) -> Result<Dd, Error> {
        Ok(Dd::new(self.f64()?, self.f64()?))
    }

    fn stats(&mut self) -> Result<Stats, Error> {
        let samples = self.varint()?;
        let graded = self.varint()?;
        let correct = self.varint()?;
        let words = self.varint()?;
        let wrong = self.varint()?;
        let ce = self.dd()?;
        if correct > graded || graded > samples {
            return Err(Error::MalformedState("inconsistent sample counts"));
        }
        if wrong > words {
            return Err(Error::MalformedState("inconsistent word counts"));
        }
        Ok(Stats {
            samples,
            graded,
            correct,
            words,
            wrong,
            ce,
        })
    }
}

pub(crate) fn encode(agg: &Aggregator) -> Vec<u8> {
    // Pre-size to the typical case; the vec grows for larger states.
    let mut out = Vec::with_capacity(64 + agg.subsets_len_hint());
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    put_varint(&mut out, agg.total_samples_ref());
    put_stats(&mut out, agg.stats_ref());
    put_varint(&mut out, agg.nan_count_ref());
    let ids = agg.anomaly_ids();
    put_varint(&mut out, ids.len() as u64);
    for &id in ids {
        put_varint(&mut out, id);
    }
    let subsets = agg.subsets_ref();
    put_varint(&mut out, subsets.len() as u64);
    for slot in subsets {
        put_varint(&mut out, slot.label.len() as u64);
        out.extend_from_slice(slot.label.as_bytes());
        put_stats(&mut out, &slot.stats);
    }
    out
}

pub(crate) fn decode(bytes: &[u8]) -> Result<Aggregator, Error> {
    let mut r = Reader::new(bytes);
    if r.take(4)? != MAGIC {
        return Err(Error::MalformedState("bad magic"));
    }
    let version = r.u8()?;
    if version != VERSION {
        return Err(Error::UnsupportedVersion(version));
    }
    let total_samples = r.varint()?;
    let stats = r.stats()?;
    let nan_count = r.varint()?;
    let n_ids = r.varint()? as usize;
    if n_ids > MAX_ANOMALY_IDS {
        return Err(Error::MalformedState("too many anomaly ids"));
    }
    let mut nan_ids = Vec::with_capacity(n_ids);
    let mut prev: Option<u64> = None;
    for _ in 0..n_ids {
        let id = r.varint()?;
        if let Some(p) = prev {
            if id <= p {
                return Err(Error::MalformedState("anomaly ids not ascending"));
            }
        }
        prev = Some(id);
        nan_ids.push(id);
    }
    let n_subsets = r.varint()? as usize;
    if n_subsets > MAX_SUBSETS {
        return Err(Error::MalformedState("too many subsets"));
    }
    let mut subsets = Vec::with_capacity(n_subsets);
    let mut prev_label: Option<String> = None;
    for _ in 0..n_subsets {
        let len = r.varint()? as usize;
        if len == 0 {
            return Err(Error::MalformedState("empty subset label"));
        }
        if len > MAX_LABEL_BYTES {
            return Err(Error::MalformedState("subset label too long"));
        }
        let raw = r.take(len)?;
        let label = std::str::from_utf8(raw)
            .map_err(|_| Error::MalformedState("subset label not UTF-8"))?
            .to_owned();
        if let Some(p) = &prev_label {
            if *p >= label {
                return Err(Error::MalformedState("subsets not sorted"));
            }
        }
        prev_label = Some(label.clone());
        let stats = r.stats()?;
        subsets.push(SubsetSlot { label, stats });
    }
    if r.pos != bytes.len() {
        return Err(Error::MalformedState("trailing bytes"));
    }
    // Cross-check the aggregate consistency that the encoder guarantees.
    let summed: u64 = subsets.iter().map(|s| s.stats.samples).sum();
    if summed > stats.samples {
        return Err(Error::MalformedState("subset samples exceed total"));
    }
    if stats.graded > stats.samples {
        return Err(Error::MalformedState("graded exceeds samples"));
    }
    Aggregator::from_parts(total_samples, stats, nan_count, nan_ids, subsets)
}
