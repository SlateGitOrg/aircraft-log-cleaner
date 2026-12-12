"""Candidate expansions for an observed token."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from aircraft_log_cleaner.channel import (
    MIN_PREFIX,
    ChannelModel,
    skeleton_forms,
    vowel_drop_forms,
)
from aircraft_log_cleaner.distance import DeletionIndex
from aircraft_log_cleaner.tokenize import is_passthrough

MAX_CANDIDATES = 10


@dataclass(frozen=True)
class Candidate:
    text: str  # what the token is rewritten to (lower case, possibly several words)
    words: tuple[str, ...]
    channel: float  # log P(observed | text)
    sources: tuple[str, ...]  # which generators proposed it


class CandidateGenerator:
    """Proposes expansions from the dictionary, prefixes, vowel-drop skeletons and edit distance."""

    def __init__(
        self,
        vocab: Iterable[str],
        channel: ChannelModel,
        dictionary: Mapping[str, Sequence[str]],
        max_candidates: int = MAX_CANDIDATES,
    ) -> None:
        self.vocab = frozenset(vocab)
        self.channel = channel
        self.dictionary = {abbr: tuple(words) for abbr, words in dictionary.items()}
        self.max_candidates = max_candidates
        self._cache: dict[str, list[Candidate]] = {}
        self._prefix: dict[str, list[str]] = {}
        self._skeleton: dict[str, list[str]] = {}
        for word in sorted(self.vocab):
            for form in _prefixes(word):
                self._prefix.setdefault(form, []).append(word)
            for form in [*vowel_drop_forms(word), *skeleton_forms(word)]:
                self._skeleton.setdefault(form, []).append(word)
        self._deletions = DeletionIndex(self.vocab, max_distance=2)

    def _in_vocab(self, text: str) -> bool:
        return all(w in self.vocab for w in text.split(" "))

    def for_token(self, observed: str) -> list[Candidate]:
        hit = self._cache.get(observed)
        if hit is None:
            hit = self._cache[observed] = self._build(observed)
        return hit

    def _build(self, observed: str) -> list[Candidate]:
        if is_passthrough(observed):
            return [Candidate(observed, (observed,), 0.0, ("passthrough",))]
        low = observed.lower()
        sources: dict[str, set[str]] = {}

        def add(text: str, source: str) -> None:
            if self._in_vocab(text):
                sources.setdefault(text, set()).add(source)

        add(low, "identity")
        for text in self.dictionary.get(observed, ()):
            add(text, "dictionary")
        if len(low) >= MIN_PREFIX:
            for word in self._prefix.get(low, ()):
                add(word, "truncation")
            for word in self._skeleton.get(low, ()):
                add(word, "skeleton")
            limit = 1 if len(low) <= 4 else 2
            for word, _d in self._deletions.lookup(low, limit):
                add(word, "typo")
        scored = [
            Candidate(
                text,
                tuple(text.split(" ")),
                self.channel.log_prob(observed, text),
                tuple(sorted(srcs)),
            )
            for text, srcs in sources.items()
        ]
        scored.sort(key=lambda c: (-c.channel, c.text))
        top = scored[: self.max_candidates]
        identity = next((c for c in scored if c.text == low), None)
        if identity is not None and identity not in top:
            top[-1] = identity
            top.sort(key=lambda c: (-c.channel, c.text))
        proposed = {src for srcs in sources.values() for src in srcs}
        if low not in self.vocab and not proposed & {"dictionary", "truncation", "skeleton"}:
            # Unknown word with no abbreviation reading: let the decoder pass it through.
            top.append(Candidate(low, (low,), math.log(self.channel.weights["identity"]), ("oov",)))
        return top


def _prefixes(word: str) -> list[str]:
    return [word[:n] for n in range(MIN_PREFIX, len(word))]
