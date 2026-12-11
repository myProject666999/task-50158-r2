# eval-agg

Partition-independent aggregation of semantic-evaluation results.

Cards each emit one record per evaluated sample; this crate turns any
multiset of those records into the evaluation-set metrics — sample-level
accuracy, word-averaged cross entropy and perplexity — overall and per subset,
along with a report of anomalous samples. The same evaluation set produces the
same numbers whether it runs on 1 card or 1024, however the samples are split,
and however many padding duplicates the split introduces.

```
cargo build --release
cargo test  --release
```

No dependencies; Rust 2021, stable.

## The three defects this fixes

The evaluation team traced drifting numbers (71.32 % / 71.29 % / 71.34 % for
8 / 7 / 1 cards) to three defects that compounded:

1. **Padding counted.** When the sample count does not divide the card count,
   the split adds duplicate samples. Records flagged `padded` are now dropped
   before any statistic is touched — from counts, words, accuracy and subsets.
2. **Padding slots counted as words.** A `padded` record's word count is not a
   real word. Since padding is dropped entirely, no slot padding can reach the
   word total.
3. **Zero-sample cards.** A card with no samples is simply an empty state;
   merging it is the identity, and no division happens until a card actually
   reports samples. Nothing blocks and nothing divides by zero.

## Contract

Input: per-sample records of `id`, `padded`, optional `subset`, `words`,
`wrong`, `ce_sum`.

| rule | behaviour |
| --- | --- |
| padding | excluded from every metric and every count |
| correct sample | `words > 0` and `wrong == 0` |
| zero-word sample | in the sample total; not in words nor the accuracy denominator |
| all-zero-word set | `cross_entropy` and `perplexity` are `null` |
| empty evaluation set | explicit `EmptyEvalSet` error (`null` is *not* used) |
| unlabelled sample | overall metrics only |
| duplicate ids | each occurrence counts once |
| NaN `ce_sum` | in the sample total only; reported as an anomaly |
| anomalies | `count` plus `min(count, 100)` distinct ids, sorted; stable |
| subsets | up to 64 labels; a label with no samples reports `null`, not 0 |

Cross entropy is word-weighted (`Σ ce / Σ words`), perplexity is `exp(ce)`.
Accuracy is `correct / graded`, where graded excludes zero-word samples.

## Exactness

Cross-entropy sums are kept in **double-double** arithmetic (`src/dd.rs`), so a
partial sum carries ~30 significant digits. Integer counts are exact. Merging
is element-wise addition of these statistics.

Measured against a reference that sums the exact binary rationals of every
input and rounds once:

* cross entropy within **1e-12 absolute** — including at 1e10 total words,
  where naive `f64` accumulation is already off by ~3e-12;
* perplexity within **1e-11 relative**;
* identical metrics for 1, 2, 3, 7, 8, 16, 64, 128 and 1024 cards over the same
  set, for shuffled sample order, and with arbitrary padding duplicates.

Bitwise equality of the *reported* `f64` values is not quite guaranteed — the
last bits depend on summation order — but the difference is ~`2^-106`
relative, twenty orders of magnitude below anything the contract compares.

## Merging and cost

* State size is O(64 labels + 100 anomaly ids): a few kilobytes, independent of
  sample count. Worst case (64 labels at the 128-byte limit, 100 ids) is
  ≈ 12.3 KB, inside the 16 KB per-exchange budget.
* `Aggregator::to_bytes` / `from_bytes` is a canonical, lossless encoding. A
  state read back merges to the same result; merging is commutative and
  associative to the precision above.
* `merge` is O(labels + ids) — independent of how many samples each side holds.
* Ingest runs at tens of billions of words/s in release on one core (the
  floor is 150 million; measured 9–87 billion depending on machine load),
  allocating nothing per sample; 2 M samples grow RSS by ~0.2 MiB (the budget
  is 10 MB).

## Library

```rust
use eval_agg::{Aggregator, Record};

let mut card = Aggregator::new();
card.record(Record { id: 1, padded: false, subset: Some("news"),
                     words: 42, wrong: 0, ce_sum: 3.25 })?;
card.record(Record { id: 2, padded: true, subset: None,   // a split artifact
                     words: 42, wrong: 0, ce_sum: 0.0 })?;

let mut total = Aggregator::new();
total.merge(&card)?;
println!("{}", total.summary()?.to_json_pretty());
```

Key types: [`Aggregator`], [`Record`], [`Summary`], [`SubsetSummary`],
[`Anomalies`], [`Error`]. Constants: [`MAX_SUBSETS`], [`MAX_ANOMALY_IDS`],
[`MAX_LABEL_BYTES`].

## CLI

```
eval-agg run    [--pretty] [FILE]           # records -> JSON metrics
eval-agg record [--out STATE] [FILE]        # records -> state file
eval-agg report [--pretty] STATE            # state -> JSON metrics
eval-agg merge  --out STATE STATE...        # merge state files
eval-agg append STATE [FILE]                # add records to a state file
eval-agg labels STATE                       # declared subset labels
```

Input lines are `id padded words wrong ce_sum [subset]`; `padded` is `0`/`1`
(also `false`/`true`, `-`/`pad`, `+`). A label with spaces must be quoted.
Blank lines and `#` comments are skipped. Exit status is 0 on success, 1 on bad
input or an empty set.

```sh
for card in 0 1 2 3 4 5 6 7; do
  eval-agg record --out card$card.state < card$card.txt
done
eval-agg merge --out all.state card*.state
eval-agg report --pretty all.state
```

## Tests

`cargo test --release` runs:

* `tests/aggregate.rs` — semantics: padding, zero words, NaN, subsets, merge.
* `tests/exactness.rs` — 1e-12 against exact rational summation, 1e10 words,
  partition/order/padding invariance.
* `tests/wire.rs` — canonical, lossless, bounded state; read-back merging;
  malformed-input rejection.
* `tests/cli.rs` — multi-card record → merge → report, append, empty set.
* `tests/concurrency.rs` — `Send + Sync`, independent tasks, 64-way scaling.
* `tests/perf.rs` / `tests/memory.rs` — throughput floor, state size and RSS
  bounds.
