"""Evaluation by token class and writer split, against a dictionary-only baseline."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from aircraft_log_cleaner.candidates import CandidateGenerator
from aircraft_log_cleaner.defects import DefectRecord, RepeatCluster, assign, find_repeats
from aircraft_log_cleaner.lexicon import AMBIGUOUS_TOKENS, SEED_DICTIONARY
from aircraft_log_cleaner.synth import Entry
from aircraft_log_cleaner.tokenize import is_passthrough

CLASSES = ("identity", "dictionary", "truncation", "vowel_drop", "skeleton", "typo", "phrase")
ABBREVIATED = CLASSES[1:]

Normalizer = Callable[[Sequence[str]], list[str]]


@dataclass
class Tally:
    n: int = 0
    correct: int = 0

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else float("nan")

    def add(self, ok: bool) -> None:
        self.n += 1
        self.correct += ok


@dataclass
class Report:
    by_class: dict[str, Tally] = field(default_factory=lambda: {c: Tally() for c in CLASSES})
    abbreviated: Tally = field(default_factory=Tally)
    ambiguous: Tally = field(default_factory=Tally)
    entries: int = 0

    @property
    def overcorrection(self) -> float:
        """Share of valid, correctly written words that the normaliser rewrote."""
        t = self.by_class["identity"]
        return 1.0 - t.accuracy if t.n else float("nan")


def evaluate(entries: Sequence[Entry], normalize: Normalizer) -> Report:
    report = Report()
    for entry in entries:
        out = normalize([t.observed for t in entry.tokens])
        report.entries += 1
        for tok, predicted in zip(entry.tokens, out, strict=True):
            if tok.process == "passthrough":
                continue
            ok = predicted == tok.intended
            report.by_class[tok.process].add(ok)
            if tok.process in ABBREVIATED:
                report.abbreviated.add(ok)
            if tok.observed in AMBIGUOUS_TOKENS:
                report.ambiguous.add(ok)
    return report


def baseline_normalizer() -> Normalizer:
    """Dictionary lookup (first listed sense) and nothing else; unknown tokens pass through."""

    def normalize(tokens: Sequence[str]) -> list[str]:
        out = []
        for tok in tokens:
            if is_passthrough(tok):
                out.append(tok)
            elif tok in SEED_DICTIONARY:
                out.append(SEED_DICTIONARY[tok][0])
            else:
                out.append(tok.lower())
        return out

    return normalize


@dataclass(frozen=True)
class RepeatResult:
    detected: list[RepeatCluster]
    recovered: int  # planted defects whose three entries all landed in one detected cluster


def repeat_result(
    entries: Sequence[Entry],
    to_words: Callable[[Entry], Sequence[str]],
    planted: Sequence[RepeatCluster],
) -> RepeatResult:
    """Cluster entries by (tail, ATA chapter, component) using ``to_words`` for each entry."""
    records = []
    for entry in entries:
        ata, component = assign(to_words(entry))
        records.append(DefectRecord(entry.id, entry.tail, entry.day, ata, component))
    detected = find_repeats(records)
    recovered = sum(
        any(
            c.tail == p.tail
            and c.ata == p.ata
            and c.component == p.component
            and set(p.entry_ids) <= set(c.entry_ids)
            for c in detected
        )
        for p in planted
    )
    return RepeatResult(detected, recovered)


def channel_only_normalizer(generator: CandidateGenerator) -> Normalizer:
    """Best channel candidate per token with no language model: what context adds is the gap
    between this and the full decoder."""

    def normalize(tokens: Sequence[str]) -> list[str]:
        return [generator.for_token(tok)[0].text for tok in tokens]

    return normalize
