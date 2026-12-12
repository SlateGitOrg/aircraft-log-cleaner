"""Interpolated Kneser-Ney language model (trigram by default).

The highest order uses raw counts; every lower order uses continuation counts (the number of
distinct words that precede an n-gram). With discount ``d`` and context ``h``::

    P(w | h) = max(c(h w) - d, 0) / c(h)  +  d * N1+(h .) / c(h)  *  P(w | h')

where ``h'`` drops the oldest word of ``h``. The unigram level is the continuation distribution
``N1+(. w) / N1+(. .)``. A context never seen in training hands the whole mass to the lower
order. Every conditional distribution sums to one over ``vocab + </s>``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

BOS = "<s>"
EOS = "</s>"
UNK_LOGPROB = -13.0


class KneserNeyLM:
    def __init__(self, order: int = 3, discount: float = 0.75) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order = order
        self.discount = discount
        self.counts: dict[tuple[str, ...], int] = {}
        self._num: list[dict[tuple[str, ...], int]] = []
        self._ctx_total: list[dict[tuple[str, ...], int]] = []
        self._ctx_types: list[dict[tuple[str, ...], int]] = []
        self._unigram_total = 0
        self.vocab: list[str] = []
        self.symbols: list[str] = []
        self._cache: dict[tuple[tuple[str, ...], str], float] = {}

    # ------------------------------------------------------------------ training

    def fit(self, sentences: Iterable[Sequence[str]]) -> KneserNeyLM:
        counts: dict[tuple[str, ...], int] = {}
        pad = (BOS,) * (self.order - 1)
        for sentence in sentences:
            seq = pad + tuple(sentence) + (EOS,)
            for i in range(self.order - 1, len(seq)):
                gram = seq[i - self.order + 1 : i + 1]
                counts[gram] = counts.get(gram, 0) + 1
        self._build(counts)
        return self

    def _build(self, counts: dict[tuple[str, ...], int]) -> None:
        self.counts = dict(sorted(counts.items()))
        self._cache = {}
        # num[k] holds the numerator table for k-grams (index k-1): raw counts at the top order,
        # continuation counts below it.
        num: list[dict[tuple[str, ...], int]] = [dict() for _ in range(self.order)]
        num[self.order - 1] = dict(self.counts)
        types = set(self.counts)
        for k in range(self.order - 1, 0, -1):
            lefts: dict[tuple[str, ...], set[str]] = {}
            for gram in types:
                if gram[-1] == BOS:
                    continue
                lefts.setdefault(gram[1:], set()).add(gram[0])
            num[k - 1] = {suffix: len(s) for suffix, s in lefts.items()}
            types = set(num[k - 1])
        self._num = num
        self._ctx_total = []
        self._ctx_types = []
        for k in range(1, self.order + 1):
            total: dict[tuple[str, ...], int] = {}
            kinds: dict[tuple[str, ...], int] = {}
            for gram, c in num[k - 1].items():
                if gram[-1] == BOS:
                    continue
                total[gram[:-1]] = total.get(gram[:-1], 0) + c
                kinds[gram[:-1]] = kinds.get(gram[:-1], 0) + 1
            self._ctx_total.append(total)
            self._ctx_types.append(kinds)
        self._unigram_total = self._ctx_total[0].get((), 0)
        words = {g[0] for g in num[0] if g[0] not in (BOS, EOS)}
        self.vocab = sorted(words)
        self.symbols = [*self.vocab, EOS]

    # ------------------------------------------------------------------ probabilities

    def prob(self, word: str, context: Sequence[str] = ()) -> float:
        """P(word | context). ``context`` is the preceding words, oldest first."""
        n = self.order - 1
        ctx = tuple(context[-n:]) if n else ()
        if len(ctx) < n:
            ctx = (BOS,) * (n - len(ctx)) + ctx
        return self._prob(word, ctx, self.order)

    def _prob(self, word: str, ctx: tuple[str, ...], k: int) -> float:
        if k == 1:
            if self._unigram_total == 0:
                return 0.0
            return self._num[0].get((word,), 0) / self._unigram_total
        lower = self._prob(word, ctx[1:], k - 1)
        total = self._ctx_total[k - 1].get(ctx, 0)
        if total == 0:
            return lower
        count = self._num[k - 1].get(ctx + (word,), 0)
        d = self.discount
        return max(count - d, 0.0) / total + d * self._ctx_types[k - 1][ctx] / total * lower

    def logprob(self, word: str, context: Sequence[str] = ()) -> float:
        """Natural-log probability; words outside the vocabulary get a fixed floor."""
        n = self.order - 1
        ctx = tuple(context[-n:]) if n else ()
        key = (ctx, word)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        p = self.prob(word, ctx)
        value = math.log(p) if p > 0.0 else UNK_LOGPROB
        self._cache[key] = value
        return value

    def distribution(self, context: Sequence[str] = ()) -> np.ndarray:
        """P(. | context) over ``self.symbols`` (the vocabulary followed by ``</s>``)."""
        return np.array([self.prob(w, context) for w in self.symbols], dtype=np.float64)

    def sentence_logprob(self, words: Sequence[str]) -> float:
        history: list[str] = []
        total = 0.0
        for w in [*words, EOS]:
            total += self.logprob(w, history)
            history.append(w)
        return total

    def perplexity(self, sentences: Iterable[Sequence[str]]) -> float:
        total = 0.0
        n = 0
        for sentence in sentences:
            total += self.sentence_logprob(sentence)
            n += len(sentence) + 1
        return math.exp(-total / n) if n else float("inf")

    # ------------------------------------------------------------------ persistence

    def to_dict(self) -> dict:
        return {
            "order": self.order,
            "discount": self.discount,
            "counts": [f"{' '.join(g)}\t{c}" for g, c in self.counts.items()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> KneserNeyLM:
        lm = cls(order=int(data["order"]), discount=float(data["discount"]))
        counts: dict[tuple[str, ...], int] = {}
        for line in data["counts"]:
            gram, c = line.split("\t")
            counts[tuple(gram.split(" "))] = int(c)
        lm._build(counts)
        return lm
