"""Edit distance and a SymSpell-style deletion index."""

from __future__ import annotations

from collections.abc import Iterable


def damerau_levenshtein(a: str, b: str) -> int:
    """Optimal string alignment distance: insert, delete, substitute, transpose adjacent."""
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2: list[int] = []
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            best = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, prev2[j - 2] + 1)
            cur[j] = best
        prev2, prev = prev, cur
    return prev[lb]


def _deletions(word: str, depth: int) -> set[str]:
    """All strings reachable by deleting at most ``depth`` characters (including the word)."""
    out = {word}
    frontier = {word}
    for _ in range(depth):
        nxt: set[str] = set()
        for w in frontier:
            for i in range(len(w)):
                nxt.add(w[:i] + w[i + 1 :])
        out |= nxt
        frontier = nxt
    return out


class DeletionIndex:
    """Words within a small edit distance of a term, found through shared deletion variants.

    A word and a term at optimal-alignment distance k share a variant after at most k deletions
    from each side, so looking up the term's own deletion variants finds every candidate; each is
    then verified with the exact distance.
    """

    def __init__(self, words: Iterable[str], max_distance: int = 2) -> None:
        self.max_distance = max_distance
        self._words = sorted(set(words))
        self._index: dict[str, list[str]] = {}
        for word in self._words:
            for variant in sorted(_deletions(word, max_distance)):
                self._index.setdefault(variant, []).append(word)

    def lookup(self, term: str, max_distance: int | None = None) -> list[tuple[str, int]]:
        limit = self.max_distance if max_distance is None else min(max_distance, self.max_distance)
        found: dict[str, int] = {}
        for variant in _deletions(term, self.max_distance):
            for word in self._index.get(variant, ()):
                if word in found or abs(len(word) - len(term)) > limit:
                    continue
                d = damerau_levenshtein(term, word)
                if d <= limit:
                    found[word] = d
        return sorted(found.items(), key=lambda item: (item[1], item[0]))
