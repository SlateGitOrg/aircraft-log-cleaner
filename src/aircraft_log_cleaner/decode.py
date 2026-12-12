"""Beam search over the token lattice.

Each observed token has a list of candidate expansions. A hypothesis is a path through the
lattice; its score is ``sum log P_LM(word | history) + lam * sum log P_channel(observed | text)``.
Hypotheses that share the same language-model history are recombined, keeping the best.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from aircraft_log_cleaner.candidates import Candidate, CandidateGenerator
from aircraft_log_cleaner.lm import EOS, KneserNeyLM
from aircraft_log_cleaner.tokenize import is_passthrough

NUM = "<num>"


def lm_symbol(word: str) -> str:
    """Passthrough tokens (numbers, part numbers, ``#2``) share one symbol in the language model."""
    return NUM if is_passthrough(word) else word


@dataclass(frozen=True)
class Decoded:
    candidates: tuple[Candidate, ...]  # the chosen candidate for each observed token
    score: float

    @property
    def text(self) -> str:
        return " ".join(c.text for c in self.candidates)


class BeamDecoder:
    def __init__(
        self,
        lm: KneserNeyLM,
        generator: CandidateGenerator,
        lam: float = 1.0,
        beam: int = 5,
    ) -> None:
        self.lm = lm
        self.generator = generator
        self.lam = lam
        self.beam = beam
        # (observed token, LM history) -> [(candidate, step score, next history)]
        self._steps: dict[
            tuple[str, tuple[str, ...]], list[tuple[Candidate, float, tuple[str, ...]]]
        ] = {}

    def _step_score(
        self, cand: Candidate, history: tuple[str, ...]
    ) -> tuple[float, tuple[str, ...]]:
        total = self.lam * cand.channel
        hist = list(history)
        for word in cand.words:
            sym = lm_symbol(word)
            total += self.lm.logprob(sym, hist)
            hist.append(sym)
        keep = self.lm.order - 1
        return total, tuple(hist[-keep:]) if keep else ()

    def _expand(
        self, token: str, history: tuple[str, ...]
    ) -> list[tuple[Candidate, float, tuple[str, ...]]]:
        key = (token, history)
        hit = self._steps.get(key)
        if hit is None:
            hit = self._steps[key] = [
                (cand, *self._step_score(cand, history)) for cand in self.generator.for_token(token)
            ]
        return hit

    def decode(self, observed: Sequence[str]) -> Decoded:
        start: tuple[str, ...] = ()
        beams: list[tuple[float, tuple[str, ...], tuple[Candidate, ...]]] = [(0.0, start, ())]
        for token in observed:
            merged: dict[tuple[str, ...], tuple[float, tuple[Candidate, ...]]] = {}
            for score, history, path in beams:
                for cand, step, new_hist in self._expand(token, history):
                    total = score + step
                    new_path = (*path, cand)
                    best = merged.get(new_hist)
                    if best is None or _better(total, new_path, best[0], best[1]):
                        merged[new_hist] = (total, new_path)
            ranked = sorted(merged.items(), key=lambda kv: (-kv[1][0], _key(kv[1][1])))
            beams = [(s, h, p) for h, (s, p) in ranked[: self.beam]]
        final = []
        for score, history, path in beams:
            final.append((score + self.lm.logprob(EOS, list(history)), path))
        final.sort(key=lambda sp: (-sp[0], _key(sp[1])))
        score, path = final[0] if final else (0.0, ())
        return Decoded(path, score)


def _key(path: tuple[Candidate, ...]) -> tuple[str, ...]:
    return tuple(c.text for c in path)


def _better(
    a: float, a_path: tuple[Candidate, ...], b: float, b_path: tuple[Candidate, ...]
) -> bool:
    return (-a, _key(a_path)) < (-b, _key(b_path))
