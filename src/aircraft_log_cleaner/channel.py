"""Noisy channel: P(observed | intended) as a mixture over abbreviation processes.

Processes (observed tokens are upper case, intended words lower case):

* ``identity``    the word written in full
* ``dictionary``  a form from the seed abbreviation dictionary (``REPLD``, ``L/H``, ``IAW``)
* ``truncation``  a prefix of at least three letters, shorter than the word (``PRESS``)
* ``vowel_drop``  first letter kept, other vowels dropped (``RPLCD``)
* ``skeleton``    a prefix of at least three letters of the vowel-dropped form (``PRSS``)
* ``typo``        a mistyped word, probability ``epsilon ** distance`` (``CEHCK``)

Each process is a distribution over the strings it can produce. The mixture weights are fitted by
maximum likelihood with add-one smoothing from labelled (observed, intended, process) pairs. For
a given intended word only the processes that can apply to it are mixed, so the weights are
renormalised over the feasible set (a three-letter word can only be written in full).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from functools import cache

import numpy as np

from aircraft_log_cleaner.distance import damerau_levenshtein

PROCESSES: tuple[str, ...] = (
    "identity",
    "dictionary",
    "truncation",
    "vowel_drop",
    "skeleton",
    "typo",
)

_VOWELS = frozenset("aeiou")
MIN_PREFIX = 3
FLOOR = 1e-12


def vowel_drop(word: str) -> str:
    """Keep the first letter, drop every other vowel: ``replaced`` -> ``rplcd``."""
    return word[:1] + "".join(ch for ch in word[1:] if ch not in _VOWELS)


@cache
def vowel_drop_forms(word: str) -> tuple[str, ...]:
    """Strings the ``vowel_drop`` process can produce for ``word`` (empty when not applicable)."""
    form = vowel_drop(word)
    return (form,) if len(form) >= MIN_PREFIX and form != word and " " not in word else ()


@cache
def truncation_forms(word: str) -> tuple[str, ...]:
    """Prefixes of length 3 .. len-1."""
    if " " in word:
        return ()
    return tuple(word[:n] for n in range(MIN_PREFIX, len(word)))


@cache
def skeleton_forms(word: str) -> tuple[str, ...]:
    """Prefixes of the vowel-dropped form, length 3 .. len-1 (the full form is ``vowel_drop``)."""
    if " " in word:
        return ()
    skel = vowel_drop(word)
    return tuple(skel[:n] for n in range(MIN_PREFIX, len(skel))) if skel != word else ()


class ChannelModel:
    def __init__(
        self,
        abbreviations_of: Mapping[str, Sequence[str]],
        weights: Mapping[str, float] | None = None,
        epsilon: float = 0.1,
    ) -> None:
        self.abbreviations_of = {w: tuple(a) for w, a in abbreviations_of.items()}
        self.epsilon = epsilon
        self.weights = dict(weights) if weights else {p: 1.0 / len(PROCESSES) for p in PROCESSES}
        self._feasible: dict[str, tuple[str, ...]] = {}

    # ------------------------------------------------------------------ fitting

    def fit(self, pairs: Iterable[tuple[str, str, str]]) -> ChannelModel:
        """Maximum-likelihood process weights with add-one smoothing from labelled pairs."""
        counts = np.ones(len(PROCESSES), dtype=np.float64)
        index = {p: i for i, p in enumerate(PROCESSES)}
        for _observed, _intended, process in pairs:
            if process in index:
                counts[index[process]] += 1.0
        probs = counts / counts.sum()
        self.weights = {p: float(probs[i]) for p, i in index.items()}
        return self

    # ------------------------------------------------------------------ scoring

    def feasible(self, intended: str) -> tuple[str, ...]:
        """Processes that can apply to this intended word."""
        hit = self._feasible.get(intended)
        if hit is None:
            hit = self._feasible[intended] = self._compute_feasible(intended)
        return hit

    def _compute_feasible(self, intended: str) -> tuple[str, ...]:
        if " " in intended:
            return ("dictionary",) if intended in self.abbreviations_of else ()
        out = ["identity"]
        if intended in self.abbreviations_of:
            out.append("dictionary")
        if truncation_forms(intended):
            out.append("truncation")
        if vowel_drop_forms(intended):
            out.append("vowel_drop")
        if skeleton_forms(intended):
            out.append("skeleton")
        if len(intended) >= 4:
            out.append("typo")
        return tuple(out)

    def process_probs(self, observed: str, intended: str) -> dict[str, float]:
        """P_process(observed | intended) for each feasible process (0.0 when it cannot give it)."""
        low = observed.lower()
        out: dict[str, float] = {}
        for process in self.feasible(intended):
            if process == "identity":
                p = 1.0 if low == intended else 0.0
            elif process == "dictionary":
                abbrs = self.abbreviations_of[intended]
                p = 1.0 / len(abbrs) if observed in abbrs else 0.0
            elif process == "truncation":
                forms = truncation_forms(intended)
                p = 1.0 / len(forms) if low in forms else 0.0
            elif process == "vowel_drop":
                p = 1.0 if low in vowel_drop_forms(intended) else 0.0
            elif process == "skeleton":
                forms = skeleton_forms(intended)
                p = 1.0 / len(forms) if low in forms else 0.0
            else:  # typo
                d = damerau_levenshtein(low, intended)
                p = self.epsilon**d if 1 <= d <= 2 and len(low) >= 3 else 0.0
            out[process] = p
        return out

    def log_prob(self, observed: str, intended: str) -> float:
        probs = self.process_probs(observed, intended)
        if not probs:
            return math.log(FLOOR)
        z = sum(self.weights[p] for p in probs)
        total = sum(self.weights[p] * v for p, v in probs.items()) / z
        return math.log(max(total, FLOOR))

    def explain(self, observed: str, intended: str) -> dict[str, float]:
        """Weighted contribution of each process to P(observed | intended)."""
        probs = self.process_probs(observed, intended)
        z = sum(self.weights[p] for p in probs) or 1.0
        return {p: self.weights[p] * v / z for p, v in probs.items() if v > 0.0}

    # ------------------------------------------------------------------ persistence

    def to_dict(self) -> dict:
        return {"weights": {p: self.weights[p] for p in PROCESSES}, "epsilon": self.epsilon}

    @classmethod
    def from_dict(cls, data: dict, abbreviations_of: Mapping[str, Sequence[str]]) -> ChannelModel:
        return cls(abbreviations_of, weights=data["weights"], epsilon=float(data["epsilon"]))
