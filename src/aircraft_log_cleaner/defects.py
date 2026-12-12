"""ATA chapter assignment and repeat-defect detection on (normalised) entry text."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from aircraft_log_cleaner.lexicon import ATA_KEYWORDS, COMPONENTS

REPEAT_WINDOW_DAYS = 10


_TABLE: dict[tuple[str, ...], tuple[int, str]] = {
    tuple(c.name.split(" ")): (c.ata, c.name) for c in COMPONENTS
}
_MAX_PHRASE = max(len(k) for k in _TABLE)


def assign(words: Sequence[str]) -> tuple[int | None, str | None]:
    """Return ``(ata_chapter, component)`` for a sequence of words.

    The component is the longest known component phrase found as a contiguous run of words (the
    leftmost one on a tie). Without one, the chapter is voted from single keywords and the
    component is ``None``.
    """
    lowered = tuple(w.lower() for w in words)
    for n in range(min(_MAX_PHRASE, len(lowered)), 0, -1):
        for start in range(len(lowered) - n + 1):
            hit = _TABLE.get(lowered[start : start + n])
            if hit is not None:
                return hit
    votes: dict[int, int] = defaultdict(int)
    for w in lowered:
        if w in ATA_KEYWORDS:
            votes[ATA_KEYWORDS[w]] += 1
    if votes:
        ata = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        return ata, None
    return None, None


@dataclass(frozen=True)
class DefectRecord:
    entry_id: int
    tail: str
    day: int
    ata: int | None
    component: str | None


@dataclass(frozen=True)
class RepeatCluster:
    tail: str
    ata: int
    component: str
    entry_ids: tuple[int, ...]
    first_day: int
    last_day: int


def find_repeats(
    records: Iterable[DefectRecord], window_days: int = REPEAT_WINDOW_DAYS
) -> list[RepeatCluster]:
    """Group entries of the same tail, ATA chapter and component whose consecutive dates are at
    most ``window_days`` apart; groups of two or more are repeat defects."""
    groups: dict[tuple[str, int, str], list[DefectRecord]] = defaultdict(list)
    for r in records:
        if r.ata is not None and r.component is not None:
            groups[(r.tail, r.ata, r.component)].append(r)
    clusters: list[RepeatCluster] = []
    for (tail, ata, component), items in sorted(groups.items()):
        items.sort(key=lambda r: (r.day, r.entry_id))
        run = [items[0]]
        for prev, cur in zip(items, items[1:], strict=False):
            if cur.day - prev.day <= window_days:
                run.append(cur)
            else:
                _flush(clusters, tail, ata, component, run)
                run = [cur]
        _flush(clusters, tail, ata, component, run)
    return clusters


def _flush(
    out: list[RepeatCluster], tail: str, ata: int, component: str, run: list[DefectRecord]
) -> None:
    if len(run) >= 2:
        out.append(
            RepeatCluster(
                tail, ata, component, tuple(r.entry_id for r in run), run[0].day, run[-1].day
            )
        )
