"""Training, persistence and use of the whole normaliser."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from aircraft_log_cleaner import synth
from aircraft_log_cleaner.candidates import CandidateGenerator
from aircraft_log_cleaner.channel import ChannelModel
from aircraft_log_cleaner.decode import BeamDecoder, Decoded, lm_symbol
from aircraft_log_cleaner.lexicon import ABBREVIATIONS_OF, SEED_DICTIONARY
from aircraft_log_cleaner.lm import KneserNeyLM
from aircraft_log_cleaner.tokenize import tokenize

LAMBDA_GRID = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
FORMAT_VERSION = 1


@dataclass(frozen=True)
class CandidateScore:
    text: str
    channel: float  # log P(observed | text)
    lm: float  # log P_LM of the text given the decoded words before it
    total: float  # lm + lambda * channel
    chosen: bool


@dataclass
class Model:
    lm: KneserNeyLM
    channel: ChannelModel
    lam: float = 1.0
    beam: int = 5
    _generator: CandidateGenerator | None = field(default=None, repr=False)

    @property
    def generator(self) -> CandidateGenerator:
        if self._generator is None:
            self._generator = CandidateGenerator(self.lm.vocab, self.channel, SEED_DICTIONARY)
        return self._generator

    def decoder(self, lam: float | None = None) -> BeamDecoder:
        return BeamDecoder(self.lm, self.generator, self.lam if lam is None else lam, self.beam)

    def normalize_tokens(self, tokens: Sequence[str], lam: float | None = None) -> Decoded:
        return self.decoder(lam).decode(tokens)

    def normalize(self, text: str) -> Decoded:
        return self.normalize_tokens(tokenize(text))

    def explain(self, tokens: Sequence[str], top: int = 4) -> list[list[CandidateScore]]:
        """For each token, its best candidates scored in the context of the decoded path."""
        decoded = self.normalize_tokens(tokens)
        history: list[str] = []
        rows: list[list[CandidateScore]] = []
        for token, chosen in zip(tokens, decoded.candidates, strict=True):
            scored = []
            for cand in self.generator.for_token(token):
                hist = list(history)
                lm_score = 0.0
                for word in cand.words:
                    sym = lm_symbol(word)
                    lm_score += self.lm.logprob(sym, hist)
                    hist.append(sym)
                total = lm_score + self.lam * cand.channel
                scored.append(
                    CandidateScore(cand.text, cand.channel, lm_score, total, cand == chosen)
                )
            scored.sort(key=lambda c: (-c.total, c.text))
            rows.append(scored[:top])
            history.extend(lm_symbol(w) for w in chosen.words)
        return rows

    # ------------------------------------------------------------------ persistence

    def to_dict(self) -> dict:
        return {
            "version": FORMAT_VERSION,
            "lm": self.lm.to_dict(),
            "channel": self.channel.to_dict(),
            "lam": self.lam,
            "beam": self.beam,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    @classmethod
    def load(cls, path: str | Path) -> Model:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported model file version: {data.get('version')!r}")
        return cls(
            KneserNeyLM.from_dict(data["lm"]),
            ChannelModel.from_dict(data["channel"], ABBREVIATIONS_OF),
            lam=float(data["lam"]),
            beam=int(data["beam"]),
        )


def lm_sentences(sentences: Iterable[Sequence[str]]) -> list[list[str]]:
    return [[lm_symbol(w) for w in s] for s in sentences]


def token_accuracy(model: Model, entries: Sequence[synth.Entry], lam: float) -> float:
    """Fraction of tokens decoded to their intended text, at one setting of lambda."""
    decoder = model.decoder(lam)
    right = total = 0
    for entry in entries:
        decoded = decoder.decode([t.observed for t in entry.tokens])
        for tok, cand in zip(entry.tokens, decoded.candidates, strict=True):
            total += 1
            right += cand.text == tok.intended
    return right / total


def train(
    dataset: synth.Dataset,
    lambdas: Sequence[float] = LAMBDA_GRID,
    progress: Callable[[str], None] | None = None,
) -> Model:
    """Fit the language model on manual text plus the clean log sentences of the train mechanics,
    the channel weights on their labelled pairs, and lambda on the dev mechanics."""
    say = progress or (lambda _msg: None)
    sentences = lm_sentences([*dataset.manual, *dataset.clean_sentences("train")])
    lm = KneserNeyLM(order=3, discount=0.75).fit(sentences)
    say(f"language model: {len(lm.vocab)} words, {len(lm.counts)} trigrams")
    dev_ppl = lm.perplexity(lm_sentences(dataset.clean_sentences("dev")))
    say(f"dev perplexity: {dev_ppl:.2f}")
    channel = ChannelModel(ABBREVIATIONS_OF).fit(dataset.labelled_pairs("train"))
    model = Model(lm, channel)
    dev = dataset.entries_for("dev")
    best_lam, best_acc = lambdas[0], -1.0
    for lam in lambdas:
        acc = token_accuracy(model, dev, lam)
        say(f"lambda {lam}: dev token accuracy {acc:.4f}")
        if acc > best_acc + 1e-12:
            best_lam, best_acc = lam, acc
    model.lam = best_lam
    return model
