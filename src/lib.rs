//! Partition-independent aggregation of sample-level evaluation records.
//!
//! Cards each produce one record per evaluated sample:
//!
//! * sample id,
//! * whether the record is a *padding* duplicate (a copy inserted only so the
//!   sample count divides evenly across cards),
//! * an optional subset label,
//! * word count,
//! * number of words predicted wrong,
//! * sum of the per-word cross entropies.
//!
//! [`Aggregator`] turns any multiset of such records into the evaluation-set
//! metrics: sample-level accuracy, word-averaged cross entropy and perplexity,
//! per subset and overall. The same records produce the same metrics no matter
//! how they are split across cards, in which order they arrive, or how many
//! padding duplicates accompany them.
//!
//! # Semantics (from the evaluation-team contract)
//!
//! * Padding records are ignored completely — metrics and sample counts.
//! * A sample is *correct* iff it has at least one word and zero wrong words.
//! * Samples with zero words still count in the sample total but contribute
//!   neither words nor an accuracy observation.
//! * A record whose cross-entropy sum is NaN is counted only in the sample
//!   total and reported as an anomaly: it contributes no accuracy observation,
//!   no words and no subset count.
//! * If every counted sample has zero words, cross entropy and perplexity are
//!   reported as `null` (the same for subsets with no words).
//! * An empty evaluation set is an explicit error ([`Error::EmptyEvalSet`]).
//! * Duplicate sample ids in the input are distinct observations, each counted.
//! * Unlabelled samples count toward the overall metrics only.
//! * At most [`MAX_SUBSETS`] distinct subset labels; a subset with no samples
//!   reports `null` metrics, never zero.
//!
//! # Exactness
//!
//! Cross-entropy sums are accumulated in double-double arithmetic ([`dd`]);
//! word counts and error counts are exact integers. Merging two states is
//! plain element-wise addition of those statistics, so a merged result equals
//! a full recomputation to ~30 significant digits — far beyond the `1e-12`
//! absolute (and `1e-11` relative on perplexity) tolerance the contract asks
//! for, even when the total word count reaches `1e10` or more.
//!
//! # Cost
//!
//! The state is O([`MAX_SUBSETS`] + [`MAX_ANOMALY_IDS`]) regardless of sample
//! count, so a shard's memory overhead is a few kilobytes. Serialising it
//! ([`Aggregator::to_bytes`]) yields at most ~13 KB at worst-case labels, well
//! under the 16 KB per-exchange budget, and merging is O(subset labels +
//! [`MAX_ANOMALY_IDS`]) — independent of how many samples the two states hold.
//! A round trip through [`Aggregator::from_bytes`] is bit-exact, so merging can
//! resume after a state is read back.

pub mod dd;
pub mod json;
pub mod text;
mod wire;

use dd::Dd;
use std::fmt;

pub use text::parse_record_line;

/// Maximum number of distinct subset labels in one evaluation set.
pub const MAX_SUBSETS: usize = 64;

/// Maximum length in bytes of a subset label.
pub const MAX_LABEL_BYTES: usize = 128;

/// Number of anomalous sample ids retained and reported.
pub const MAX_ANOMALY_IDS: usize = 100;

/// Errors returned by aggregation, serialisation and parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The evaluation set has no counted samples, so no metric is defined.
    EmptyEvalSet,
    /// A 65th subset label was supplied.
    TooManySubsets,
    /// A subset label exceeded [`MAX_LABEL_BYTES`] UTF-8 bytes.
    LabelTooLong(usize),
    /// An empty subset label was supplied.
    EmptyLabel,
    /// A state byte stream was malformed.
    MalformedState(&'static str),
    /// A state byte stream used an unknown format version.
    UnsupportedVersion(u8),
    /// A text record could not be parsed.
    BadRecord { line: u64, reason: String },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::EmptyEvalSet => write!(f, "evaluation set is empty"),
            Error::TooManySubsets => write!(
                f,
                "more than {MAX_SUBSETS} distinct subset labels"
            ),
            Error::LabelTooLong(n) => {
                write!(f, "subset label is {n} bytes, limit is {MAX_LABEL_BYTES}")
            }
            Error::EmptyLabel => write!(f, "empty subset label (use no label instead)"),
            Error::MalformedState(why) => write!(f, "malformed state: {why}"),
            Error::UnsupportedVersion(v) => write!(f, "unsupported state version {v}"),
            Error::BadRecord { line, reason } => write!(f, "record on line {line}: {reason}"),
        }
    }
}

impl std::error::Error for Error {}

/// One card's record for one sample.
#[derive(Debug, Clone, Copy)]
pub struct Record<'a> {
    /// Sample id. Repeats are allowed and each occurrence counts once.
    pub id: u64,
    /// `true` if this is a padding duplicate inserted to even out the split.
    pub padded: bool,
    /// Subset label, or `None` for a sample that belongs to no subset.
    pub subset: Option<&'a str>,
    /// Number of scored words in the sample.
    pub words: u64,
    /// Number of those words predicted wrong.
    pub wrong: u64,
    /// Sum of the per-word cross entropies.
    pub ce_sum: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Stats {
    /// Counted samples (non-padded, non-NaN).
    samples: u64,
    /// Samples with `words > 0`.
    graded: u64,
    /// Graded samples with `wrong == 0`.
    correct: u64,
    words: u64,
    wrong: u64,
    ce: Dd,
}

impl Stats {
    #[inline]
    fn add_record(&mut self, r: &Record<'_>) {
        self.samples += 1;
        self.words += r.words;
        self.wrong += r.wrong;
        self.ce = self.ce.add_f64(r.ce_sum);
        if r.words > 0 {
            self.graded += 1;
            if r.wrong == 0 {
                self.correct += 1;
            }
        }
    }

    fn merge(&mut self, o: &Stats) {
        self.samples += o.samples;
        self.graded += o.graded;
        self.correct += o.correct;
        self.words += o.words;
        self.wrong += o.wrong;
        self.ce = self.ce.add(o.ce);
    }
}

#[derive(Clone, Debug)]
struct SubsetSlot {
    label: String,
    stats: Stats,
}

/// Accumulates per-sample records into mergeable evaluation metrics.
#[derive(Clone, Debug, Default)]
pub struct Aggregator {
    total_samples: u64,
    stats: Stats,
    /// Anomalous samples: NaN cross-entropy sum.
    nan_count: u64,
    nan_ids: Vec<u64>,
    /// Sorted by label (byte order).
    subsets: Vec<SubsetSlot>,
}

impl Aggregator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-declare a subset label. A declared label with no samples still
    /// appears in the report, with null metrics.
    pub fn declare_label(&mut self, label: &str) -> Result<(), Error> {
        self.label_index(label).map(|_| ())
    }

    /// Feed one sample record.
    pub fn record(&mut self, r: Record<'_>) -> Result<(), Error> {
        self.record_ref(&r)
    }

    fn record_ref(&mut self, r: &Record<'_>) -> Result<(), Error> {
        if r.padded {
            return Ok(());
        }
        // Validate (and, for a labelled record, declare) the subset before
        // touching any statistic, so a rejected record leaves the state
        // exactly as it was. Anomalous records still declare their label so
        // that a subset made entirely of anomalies is reported with null
        // metrics rather than silently disappearing.
        let subset_idx = match r.subset {
            Some(label) => Some(self.label_index(label)?),
            None => None,
        };
        self.total_samples += 1;
        if r.ce_sum.is_nan() {
            self.nan_count += 1;
            self.offer_nan_id(r.id);
            return Ok(());
        }
        self.stats.add_record(r);
        if let Some(idx) = subset_idx {
            self.subsets[idx].stats.add_record(r);
        }
        Ok(())
    }

    /// Feed many records, stopping at the first error.
    pub fn record_batch<'a, I>(&mut self, records: I) -> Result<(), Error>
    where
        I: IntoIterator<Item = Record<'a>>,
    {
        for r in records {
            self.record(r)?;
        }
        Ok(())
    }

    /// Merge another state of the same evaluation set into this one.
    ///
    /// Merging is order-independent: for any collection of per-card states,
    /// merging them in any grouping and any order yields the same metrics.
    /// Merging is also idempotent with respect to the empty state and safe to
    /// repeat after a byte round trip.
    pub fn merge(&mut self, other: &Aggregator) -> Result<(), Error> {
        // Validate before mutating so a failed merge leaves `self` untouched.
        let mut missing = 0usize;
        for slot in &other.subsets {
            if self.find_label(&slot.label).is_none() {
                missing += 1;
                if slot.label.len() > MAX_LABEL_BYTES {
                    return Err(Error::LabelTooLong(slot.label.len()));
                }
            }
        }
        if self.subsets.len() + missing > MAX_SUBSETS {
            return Err(Error::TooManySubsets);
        }

        self.total_samples += other.total_samples;
        self.stats.merge(&other.stats);
        self.nan_count += other.nan_count;
        for &id in &other.nan_ids {
            self.offer_nan_id(id);
        }
        for slot in &other.subsets {
            // Every label was validated above, so this cannot fail.
            let idx = self
                .label_index(&slot.label)
                .expect("subset labels validated before mutation");
            self.subsets[idx].stats.merge(&slot.stats);
        }
        Ok(())
    }

    /// Merge a state previously produced by [`Aggregator::to_bytes`].
    pub fn merge_bytes(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.merge(&Aggregator::from_bytes(bytes)?)
    }

    /// Exact, deterministic serialisation of the aggregate state.
    ///
    /// The encoding is canonical: labels in byte order, anomaly ids ascending.
    /// Equal states always produce identical bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        wire::encode(self)
    }

    /// Read a state written by [`Aggregator::to_bytes`]. Lossless.
    pub fn from_bytes(bytes: &[u8]) -> Result<Aggregator, Error> {
        wire::decode(bytes)
    }

    /// Number of counted (non-padded) samples, including anomalous ones.
    pub fn total_samples(&self) -> u64 {
        self.total_samples
    }

    /// Number of anomalous (NaN cross-entropy) samples.
    pub fn anomaly_count(&self) -> u64 {
        self.nan_count
    }

    /// Sorted, distinct anomalous sample ids (at most [`MAX_ANOMALY_IDS`]).
    pub fn anomaly_ids(&self) -> &[u64] {
        &self.nan_ids
    }

    /// Declared subset labels, in byte order.
    pub fn label_list(&self) -> impl Iterator<Item = &str> {
        self.subsets.iter().map(|s| s.label.as_str())
    }

    /// Produce the reported metrics.
    ///
    /// Fails with [`Error::EmptyEvalSet`] when no sample was counted.
    pub fn summary(&self) -> Result<Summary, Error> {
        if self.total_samples == 0 {
            return Err(Error::EmptyEvalSet);
        }
        let subsets = self
            .subsets
            .iter()
            .map(|slot| SubsetSummary::new(slot.label.clone(), &slot.stats))
            .collect();
        Ok(Summary {
            total_samples: self.total_samples,
            graded_samples: self.stats.graded,
            correct_samples: self.stats.correct,
            words: self.stats.words,
            wrong_words: self.stats.wrong,
            accuracy: ratio(self.stats.correct, self.stats.graded),
            cross_entropy: mean_ce(&self.stats),
            perplexity: perplexity(&self.stats),
            anomalies: Anomalies {
                count: self.nan_count,
                sample_ids: self.nan_ids.clone(),
            },
            subsets,
        })
    }

    fn find_label(&self, label: &str) -> Option<usize> {
        self.subsets
            .binary_search_by(|s| s.label.as_str().cmp(label))
            .ok()
    }

    fn label_index(&mut self, label: &str) -> Result<usize, Error> {
        if label.is_empty() {
            return Err(Error::EmptyLabel);
        }
        if label.len() > MAX_LABEL_BYTES {
            return Err(Error::LabelTooLong(label.len()));
        }
        match self.subsets.binary_search_by(|s| s.label.as_str().cmp(label)) {
            Ok(i) => Ok(i),
            Err(pos) => {
                if self.subsets.len() >= MAX_SUBSETS {
                    return Err(Error::TooManySubsets);
                }
                self.subsets.insert(
                    pos,
                    SubsetSlot {
                        label: label.to_owned(),
                        stats: Stats::default(),
                    },
                );
                Ok(pos)
            }
        }
    }

    fn offer_nan_id(&mut self, id: u64) {
        let full = self.nan_ids.len() >= MAX_ANOMALY_IDS;
        if full && id >= *self.nan_ids.last().unwrap() {
            return;
        }
        match self.nan_ids.binary_search(&id) {
            Ok(_) => {}
            Err(pos) => {
                self.nan_ids.insert(pos, id);
                if full {
                    self.nan_ids.pop();
                }
            }
        }
    }

    pub(crate) fn total_samples_ref(&self) -> u64 {
        self.total_samples
    }

    pub(crate) fn stats_ref(&self) -> &Stats {
        &self.stats
    }

    pub(crate) fn nan_count_ref(&self) -> u64 {
        self.nan_count
    }

    pub(crate) fn subsets_ref(&self) -> &[SubsetSlot] {
        &self.subsets
    }

    pub(crate) fn subsets_len_hint(&self) -> usize {
        self.subsets.iter().map(|s| s.label.len() + 48).sum()
    }

    pub(crate) fn from_parts(
        total_samples: u64,
        stats: Stats,
        nan_count: u64,
        nan_ids: Vec<u64>,
        subsets: Vec<SubsetSlot>,
    ) -> Result<Aggregator, Error> {
        if nan_count < nan_ids.len() as u64 {
            return Err(Error::MalformedState("anomaly count below id count"));
        }
        // Every counted sample is either in `stats` or anomalous.
        if stats.samples + nan_count != total_samples {
            return Err(Error::MalformedState("sample total does not add up"));
        }
        let agg = Aggregator {
            total_samples,
            stats,
            nan_count,
            nan_ids,
            subsets,
        };
        Ok(agg)
    }
}

fn ratio(num: u64, den: u64) -> Option<f64> {
    if den == 0 {
        None
    } else {
        Some(num as f64 / den as f64)
    }
}

fn mean_ce(s: &Stats) -> Option<f64> {
    if s.words == 0 {
        None
    } else {
        Some(s.ce.div_u64(s.words).to_f64())
    }
}

fn perplexity(s: &Stats) -> Option<f64> {
    mean_ce(s).map(|m| m.exp())
}

/// Reported metrics for one subset, or for the whole set when used as the
/// top-level [`Summary`] fields.
#[derive(Debug, Clone, PartialEq)]
pub struct SubsetSummary {
    pub label: String,
    /// Counted samples in this subset (excluding padding and anomalies).
    pub samples: u64,
    /// Samples with at least one word.
    pub graded_samples: u64,
    /// Graded samples with zero wrong words.
    pub correct_samples: u64,
    pub words: u64,
    pub wrong_words: u64,
    /// `correct_samples / graded_samples`, or `None` when there are none.
    pub accuracy: Option<f64>,
    /// Word-averaged cross entropy, or `None` when the subset has no words.
    pub cross_entropy: Option<f64>,
    /// `exp(cross_entropy)`, or `None` when there are no words.
    pub perplexity: Option<f64>,
}

impl SubsetSummary {
    fn new(label: String, s: &Stats) -> Self {
        SubsetSummary {
            label,
            samples: s.samples,
            graded_samples: s.graded,
            correct_samples: s.correct,
            words: s.words,
            wrong_words: s.wrong,
            accuracy: ratio(s.correct, s.graded),
            cross_entropy: mean_ce(s),
            perplexity: perplexity(s),
        }
    }
}

/// Anomalous samples: those whose cross-entropy sum was NaN.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Anomalies {
    /// Total number of anomalous samples (duplicate ids counted separately).
    pub count: u64,
    /// Up to [`MAX_ANOMALY_IDS`] distinct anomalous sample ids, ascending.
    pub sample_ids: Vec<u64>,
}

/// The full reported result for one evaluation set.
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    /// All counted samples, including anomalous ones, excluding padding.
    pub total_samples: u64,
    /// Samples with at least one word.
    pub graded_samples: u64,
    /// Graded samples with zero wrong words.
    pub correct_samples: u64,
    pub words: u64,
    pub wrong_words: u64,
    /// `correct_samples / graded_samples`, or `None`.
    pub accuracy: Option<f64>,
    /// Word-averaged cross entropy, or `None` when there are no words.
    pub cross_entropy: Option<f64>,
    /// `exp(cross_entropy)`, or `None` when there are no words.
    pub perplexity: Option<f64>,
    pub anomalies: Anomalies,
    /// Subsets sorted by label.
    pub subsets: Vec<SubsetSummary>,
}

impl Summary {
    /// JSON rendering (see [`json::summary_to_json`]).
    pub fn to_json(&self) -> String {
        json::summary_to_json(self, false)
    }

    pub fn to_json_pretty(&self) -> String {
        json::summary_to_json(self, true)
    }
}
