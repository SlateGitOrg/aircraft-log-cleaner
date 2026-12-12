# aircraft-log-cleaner

[![CI](https://github.com/SlateGitOrg/aircraft-log-cleaner/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/aircraft-log-cleaner/actions/workflows/ci.yml)

![aircraft-log-cleaner](assets/hero.png)

aircraft-log-cleaner normalises the shorthand in aviation technical-log entries. It treats each
abbreviation as a noisy-channel problem: a candidate generator proposes what the mechanic may have
meant, a channel model scores how likely each writing habit is to produce the observed token, and a
Kneser-Ney trigram language model with a beam decoder picks the reading that fits the sentence. The
normalised text then feeds ATA chapter assignment and repeat-defect detection. All data in this
repository is synthetic and generated from a fixed seed; no real maintenance records are used.

## The problem

Reliability engineers mine tech-log entries such as
`L/H ENG OIL PRESS IND FLUCT, REPLD XMTR IAW AMM, OPS CK GOOD` to find repeat defects per aircraft
and ATA chapter. Every mechanic abbreviates differently (`REPL`, `REPLD`, `RPLCD`, `REPLACED`), some
abbreviations depend on context (`TEMP` is temperature in `BATT TEMP HI` and temporary in `TEMP
REPAIR`), and typos add more variants. One recurring defect splits into many spellings, so a
repeat-defect alert that groups on the written text under-counts. A normaliser that rewrites text
that was already correct is worse than none, so the evaluation reports that separately.

## How it works

```mermaid
flowchart LR
    raw["Raw tech-log entries"] --> tok["Tokenizer<br/>keeps L/H, #2, part numbers"]
    tok --> cand["Candidate generation<br/>dictionary, truncation,<br/>skeleton, edit distance"]
    cand --> chan["Noisy channel<br/>P(observed | intended)"]
    chan --> beam["Beam decoder<br/>width 5, lambda from dev"]
    lm["Kneser-Ney trigram LM<br/>manual text + clean logs"] --> beam
    beam --> norm["Normalised text"]
    norm --> ata["ATA chapter + component"]
    ata --> rep["Repeat-defect detection<br/>same tail, ATA, component, 10 days"]
```

* `tokenize`: upper-cases and splits an entry; `L/H`, `P/N`, `#2`, `3043-221`, `79-21-00` and
  `ATA 79` stay single tokens.
* `lm`: interpolated Kneser-Ney trigram model, discount 0.75, continuation counts for the lower
  orders, `<s>` and `</s>` padding, perplexity.
* `distance`: Damerau-Levenshtein (optimal string alignment) and a SymSpell-style deletion index for
  candidates within distance 2.
* `candidates`: seed dictionary (about 120 words, many with several abbreviations, some mapping to
  phrases such as `IAW` to `in accordance with`), prefix truncation (at least three letters), a
  consonant-skeleton index for vowel-dropped forms, and edit-distance candidates. The identity
  reading is always kept for in-vocabulary tokens; the top 10 by channel score are returned.
* `channel`: `P(observed | intended)` as a mixture over six processes: identity, dictionary,
  truncation, vowel drop, truncated skeleton and typo (`epsilon ** distance`). Process weights are
  maximum-likelihood with add-one smoothing from labelled seed pairs.
* `decode`: beam search (width 5) over the token lattice maximising
  `log P_LM + lambda * log P_channel`; hypotheses with the same language-model history are
  recombined and lookups are cached. `lambda` is chosen on the dev mechanics.
* `defects`: ATA chapter and component from a phrase table on normalised text; repeats are entries
  with the same tail, chapter and component whose dates chain within 10 days.
* `synth`: seeded generator for tech logs and manual text with token-aligned truth.

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

aircraft-log-cleaner gen --out data
aircraft-log-cleaner train --data data --out model.json
aircraft-log-cleaner normalize "L/H ENG OIL PRESS IND FLUCT, REPLD XMTR IAW AMM, OPS CK GOOD" \
    --model model.json --show PRESS,IND
aircraft-log-cleaner eval --data data --model model.json
aircraft-log-cleaner repeats --data data --model model.json

pytest -q
```

`gen` writes `entries.jsonl` (6,000 entries with token-aligned truth), `manual.txt` and `meta.json`.
`train` fits the language model on the manual corpus plus the clean log sentences of the 28 training
mechanics, fits the channel weights on their labelled pairs, and picks `lambda` on the 4 dev
mechanics. The same seed gives byte-identical data and model files.

## Example output

Training (`aircraft-log-cleaner train --data data --out model.json`):

```text
language model: 210 words, 9141 trigrams
dev perplexity: 3.62
lambda 0.5: dev token accuracy 0.9994
lambda 0.75: dev token accuracy 0.9994
lambda 1.0: dev token accuracy 0.9996
lambda 1.5: dev token accuracy 0.9997
lambda 2.0: dev token accuracy 0.9994
lambda 3.0: dev token accuracy 0.9896
saved model to .tmp/run/model.json (lambda 1.5)
```

Normalising four entries. For each token the table lists the best candidates with the channel
score, the language-model score given the words chosen before it, and the total
`lm + lambda * channel`; `*` marks the chosen reading. Note how the same `TEMP` and `PRESS` resolve
differently from the neighbouring words:

```text
$ aircraft-log-cleaner normalize "L/H ENG OIL PRESS IND FLUCT, REPLD XMTR IAW AMM, OPS CK GOOD" --model model.json --show PRESS --top 2
raw:         L/H ENG OIL PRESS IND FLUCT REPLD XMTR IAW AMM OPS CK GOOD
normalised:  left engine oil pressure indication fluctuating replaced transmitter in accordance with amm operational check good
score:       -49.05 (lambda 1.5)

token      candidate                 channel       lm    total
PRESS      *pressure                   -2.13    -1.72    -4.92
            press                      -0.38   -12.15   -12.71

$ aircraft-log-cleaner normalize "BATT TEMP HI, CLND CONN, OPS CK GOOD" --model model.json --show TEMP --top 2
raw:         BATT TEMP HI CLND CONN OPS CK GOOD
normalised:  battery temperature high cleaned connector operational check good
score:       -37.86 (lambda 1.5)

token      candidate                 channel       lm    total
TEMP       *temperature                -2.22    -0.59    -3.92
            temporary                  -2.17    -9.62   -12.87

$ aircraft-log-cleaner normalize "AVNCS VENT FAN LKG, TEMP SEAL C/O, DEF PER MEL ITEM 21-14" --model model.json --show TEMP --top 2
raw:         AVNCS VENT FAN LKG TEMP SEAL C/O DEF PER MEL ITEM 21-14
normalised:  avionics ventilation fan leaking temporary seal carried out deferred per mel item 21-14
score:       -29.24 (lambda 1.5)

token      candidate                 channel       lm    total
TEMP       *temporary                  -2.17    -2.42    -5.68
            temperature                -2.22    -8.92   -12.25

$ aircraft-log-cleaner normalize "L/H ENG STARTER WARNING LAMP FAILED PRESS TO TST, REPLD LAMP, PRESS TO TST GOOD" --model model.json --show PRESS --top 2
raw:         L/H ENG STARTER WARNING LAMP FAILED PRESS TO TST REPLD LAMP PRESS TO TST GOOD
normalised:  left engine starter warning lamp failed press to test replaced lamp press to test good
score:       -30.32 (lambda 1.5)

token      candidate                 channel       lm    total
PRESS      *press                      -0.38    -0.00    -0.57
            pressure                   -2.13   -14.08   -17.27
PRESS      *press                      -0.38    -0.04    -0.61
            pressure                   -2.13   -11.17   -14.37
```

Evaluation on the 8 held-out test mechanics (`aircraft-log-cleaner eval`). "channel-only" takes the
best channel candidate per token with no language model; "dictionary" is the dictionary-only
baseline (first listed sense, otherwise unchanged). "valid words rewritten" is the share of
correctly written, in-vocabulary words that the normaliser changed:

```text
split: test mechanics (600 entries), lambda 1.5

token class                      tokens    full  channel-only  dictionary
identity                           2945   1.000         1.000       0.989
dictionary                         1340   1.000         0.977       0.963
truncation                          827   0.999         0.878       0.056
vowel_drop                          690   1.000         0.994       0.175
skeleton                            329   0.994         0.739       0.103
typo                                263   1.000         0.985       0.000
phrase                              131   1.000         1.000       1.000
abbreviated or misspelt            3580   0.999         0.937       0.453
ambiguous (TEMP PRESS IND REF)      137   1.000         0.730       0.387
valid words rewritten              2945   0.000         0.000       0.011

by writer split (abbreviated / ambiguous accuracy; share of valid words rewritten)
split  entries  abbr full  abbr dict  amb full  amb dict  rewritten
train     4800      1.000      0.433     1.000     0.390      0.000
dev        600      0.999      0.408     1.000     0.278      0.000
test       600      0.999      0.453     1.000     0.387      0.000
```

Repeat defects (`aircraft-log-cleaner repeats`). The generator plants three repeat defects, each
written in three different spellings, and never repeats a (tail, component) within ten days
elsewhere. "raw" runs the same detector on the observed tokens; most of its clusters are spurious
(for example `STARTER` matching an entry whose component is `starter valve` written `STARTER V/V`),
and it recovers none of the planted defects:

```text
6000 entries, 30 tails
planted repeat defects (generator truth): 3

grouping      clusters found  planted recovered
raw                       13              0 of 3
normalised                 3              3 of 3

normalised clusters:
  AC107  ATA 79  oil pressure           entries 3  days 40-48
  AC112  ATA 29  hydraulic quantity     entries 3  days 90-99
  AC121  ATA 36  bleed air temperature  entries 3  days 150-158
```

## Design decisions

1. **A closed-vocabulary Kneser-Ney model with no reserved unknown-word mass.** The model matches
   hand-computed probabilities and sums to one over the vocabulary plus `</s>` in every context, so
   the scores the decoder trades off are real probabilities. The cost is that a word outside the
   vocabulary has probability zero; the decoder gives it a fixed log-probability floor and the
   candidate generator only offers an unknown token as a last resort when no abbreviation reading
   exists. Numbers and part numbers share one `<num>` symbol.
2. **The channel is a mixture renormalised over the processes that can apply to a word.** A
   three-letter word can only be written in full, so its identity reading has probability one
   instead of being penalised by weights it could never use. Within a process the distribution is
   uniform (over the word's dictionary forms, or over the possible prefix lengths) and typo cost is
   `epsilon ** distance` without normalisation over strings, so channel scores are relative, not
   densities. That keeps the model small; the price is that per-mechanic habits such as a favourite
   truncation length are not modelled, so the held-out mechanics test generalisation across
   mixture weights, form preferences and truncation length. It is not a test of abbreviation
   forms the model has never seen: see decision 6.
3. **Candidates come from a union of generators and are all scored the same way.** Whichever
   generator proposed a candidate, the channel scores it under every process, so `PRESS` is both a
   truncation of `pressure` and the identity reading `press`. The decoder then keeps both and lets
   the next words decide, which is how `PRESS TO TEST` and `OIL PRESS LO` come apart.
4. **Beam search with recombination instead of exact Viterbi.** Exact decoding would search every
   (candidate, last two words) state; with at most 10 candidates per token a beam of 5, with
   hypotheses recombined on the last two language-model words, is cheap and a test checks that it
   never scores below greedy decoding. `lambda` is chosen on the dev mechanics, not on the test
   split.
5. **Evaluation holds out whole mechanics and reports over-correction on its own.** Train, dev and
   test mechanics have different personal styles (process mix, preferred forms, truncation
   length), and valid words are scored separately from abbreviations so a
   decoder that rewrites correct text cannot hide behind a high abbreviation score.
6. **The synthetic grammar is small, so the numbers are an upper bound.** The vocabulary is about
   200 words generated from templates; the model reaches near-perfect accuracy on it, and the only
   errors left are `transmitter` and `transducer` truncations (`TRNS`, `TRN`, `TRAN`) that the
   text does not disambiguate. The generator is also not independent of the model: it builds
   abbreviations with the channel's own `truncation_forms`, `skeleton_forms`, `vowel_drop_forms`
   and `ChannelModel.feasible`, so candidate recall is 100% by construction, and the expected
   mixture used for the 0.03 weight check applies the same `feasible()` logic, so that check is
   partly self-consistency. Held-out mechanics differ only in weights, form bias and truncation
   length drawn from the same distribution; off-model habits such as `PRSR` or `XFMR` are never
   generated and are not evaluated. Real logs have far more varied text, so treat the table as a check
   that the mechanics work, not as a forecast of accuracy on a real fleet.
7. **ATA assignment is checked only on the synthetic phrase table.** `defects.assign` is a lookup
   over the generator's own component phrases; a test requires 95% agreement with the planted
   chapter and component on the held-out entries, but that is self-consistent by construction.
   The repeat comparison's raw baseline is the same detector run on the upper-case observed
   tokens, so it measures what normalisation adds to the lookup, not how good the lookup is.

## Testing

```bash
GITHUB_ACTIONS=true CI=true COLUMNS=80 pytest -q
```

79 tests, about 25 seconds on an idle laptop; a session-scoped fixture trains one model that the tests
share. They cover:

* the Kneser-Ney model against the hand-computed fixture (`P(pressure | oil) = 1/6`,
  `P(oil | check) = 17/24`), against an independent brute-force trigram implementation on random
  corpora, and sums to one over the vocabulary in 50 random contexts of the trained model;
* Damerau-Levenshtein fixtures and a property test of the deletion index against brute force;
* candidates (`REPLD` has `REPLACED` in its top 3, `IAW` expands to a phrase, identity is always
  kept) and context decisions (`EGT TEMP HI`, `TEMP REPAIR CARRIED OUT`, `OIL PRESS LO`);
* channel weights learned from labelled pairs within 0.03 of the mixture the generator implies;
* held-out mechanics: abbreviated-token accuracy of at least 0.90, ambiguous-subset accuracy of at
  least 0.90 against at most 0.80 for the dictionary baseline, and at most 1% of valid words
  rewritten;
* repeat detection recovering all three planted defects after normalisation and at most one before;
* ATA chapter and component assignment agreeing with the planted values on at least 95% of the
  held-out entries after normalisation;
* byte-identical data and model files from the same seed, and the CLI commands end to end,
  including a clean one-line error and exit code 1 for a missing file or unsupported model version.

## Project layout

```text
src/aircraft_log_cleaner/
  tokenize.py    tokenizer and passthrough rule
  lm.py          interpolated Kneser-Ney language model
  distance.py    Damerau-Levenshtein and the deletion index
  lexicon.py     ATA components, seed abbreviation dictionary, template word lists
  channel.py     abbreviation processes and the noisy channel
  candidates.py  candidate generation
  decode.py      beam decoder
  defects.py     ATA assignment and repeat-defect detection
  synth.py       seeded tech-log and manual generator
  model.py       training, lambda selection, model file
  evaluate.py    token-class evaluation, baselines, repeat comparison
  cli.py         gen / train / normalize / eval / repeats
tests/           pytest suite (shared trained model in conftest.py)
.github/workflows/ci.yml
```

## License

MIT. See [LICENSE](LICENSE).
