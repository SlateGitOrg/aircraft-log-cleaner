"""Seeded synthetic tech logs and manual text, with token-aligned truth.

* 40 mechanics, each with a style: a mixture over abbreviation processes (typo rate 1-6%),
  preferences among the dictionary forms of a word, and a preferred truncation length.
  Mechanics 0-27 form the train split, 28-31 dev and 32-39 test, so evaluation measures
  abbreviation habits the model never saw.
* 6,000 entries (about 600 in the test split) across 30 tails over 180 days, built from
  component / symptom / action / reference templates over nine ATA chapters.
* Ambiguous abbreviations are planted in contexts that resolve them: ``TEMP``
  (temperature / temporary), ``PRESS`` (pressure / press), ``IND`` (indication / indicator),
  ``REF`` (reference / refrigerant).
* Three repeat defects on three tails, each written in three different spellings. Background
  entries never repeat a (tail, component) within ten days, so the truth is exactly these three.
* A 2,000-sentence clean manual-style corpus.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from aircraft_log_cleaner import lexicon as lx
from aircraft_log_cleaner.channel import (
    PROCESSES,
    ChannelModel,
    skeleton_forms,
    truncation_forms,
    vowel_drop_forms,
)
from aircraft_log_cleaner.defects import (
    REPEAT_WINDOW_DAYS,
    DefectRecord,
    RepeatCluster,
    find_repeats,
)
from aircraft_log_cleaner.distance import damerau_levenshtein
from aircraft_log_cleaner.tokenize import is_passthrough

SEED = 19
N_MECHANICS = 40
N_TAILS = 30
N_DAYS = 180
N_ENTRIES = 6000
N_MANUAL = 2000
TRAIN_MECHANICS = range(0, 28)
DEV_MECHANICS = range(28, 32)
TEST_MECHANICS = range(32, 40)

# Non-typo share of each process for an average mechanic; each mechanic perturbs it.
BASE_MIXTURE = {
    "identity": 0.42,
    "dictionary": 0.27,
    "truncation": 0.13,
    "vowel_drop": 0.10,
    "skeleton": 0.08,
}

# Three repeat defects: (tail, component, [(day, mechanic, observed, truth)]). Underscores in the
# truth join the words of one phrase that a single observed token stands for.
PLANTED: tuple[tuple[str, tuple[int, str], tuple[tuple[int, int, str, str], ...]], ...] = (
    (
        "AC107",
        (79, "oil pressure"),
        (
            (
                40,
                3,
                "L/H ENG OIL PRESS IND FLUCT REPLD XMTR IAW AMM OPS CK GOOD",
                "left engine oil pressure indication fluctuating replaced transmitter "
                "in_accordance_with amm operational check good",
            ),
            (
                44,
                17,
                "LH ENGINE OIL PRSS INDICATION INTERMITTENT RPLCD TRANSMITTER REF AMM 79-31-00",
                "left engine oil pressure indication intermittent replaced transmitter "
                "reference amm 79-31-00",
            ),
            (
                48,
                34,
                "ENG #1 OIL PRES IND ERRATIC CLND CONN NFF",
                "engine #1 oil pressure indication erratic cleaned connector no_fault_found",
            ),
        ),
    ),
    (
        "AC112",
        (29, "hydraulic quantity"),
        (
            (
                90,
                8,
                "HYD QTY LO SVCD RESVR OPS CK GOOD",
                "hydraulic quantity low serviced reservoir operational check good",
            ),
            (
                93,
                30,
                "HYDRAULIC QUANTITY LOW REPLD XMTR IAW AMM",
                "hydraulic quantity low replaced transmitter in_accordance_with amm",
            ),
            (
                99,
                21,
                "HYD QUANT IND FLUCTG CKD LEAK CK SAT",
                "hydraulic quantity indication fluctuating checked leak check satisfactory",
            ),
        ),
    ),
    (
        "AC121",
        (36, "bleed air temperature"),
        (
            (
                150,
                12,
                "R/H ENG BLD AIR TEMP HI CKD PRCLR OPS CK GOOD",
                "right engine bleed air temperature high checked precooler operational check good",
            ),
            (
                152,
                36,
                "RH ENGINE BLEED AIR TEMPERATURE HIGH ADJD REGULATOR",
                "right engine bleed air temperature high adjusted regulator",
            ),
            (
                158,
                39,
                "ENG #2 BLEED AIR TEMP HI INSPD PRECOOLER NFF",
                "engine #2 bleed air temperature high inspected precooler no_fault_found",
            ),
        ),
    ),
)


def split_of(mechanic: int) -> str:
    if mechanic in TRAIN_MECHANICS:
        return "train"
    return "dev" if mechanic in DEV_MECHANICS else "test"


@dataclass(frozen=True)
class Token:
    observed: str
    intended: str
    process: str  # one of PROCESSES, "phrase" (a multi-word abbreviation) or "passthrough"


@dataclass(frozen=True)
class Entry:
    id: int
    tail: str
    day: int
    mechanic: int
    ata: int
    component: str
    tokens: tuple[Token, ...]
    planted: bool = False

    @property
    def raw(self) -> str:
        return " ".join(t.observed for t in self.tokens)

    @property
    def truth(self) -> str:
        return " ".join(t.intended for t in self.tokens)

    @property
    def split(self) -> str:
        return split_of(self.mechanic)


@dataclass(frozen=True)
class Mechanic:
    id: int
    weights: dict[str, float]  # process -> probability, sums to 1
    form_bias: dict[str, float]  # dictionary form -> preference weight
    trunc_len: int
    phrase_abbr: float  # chance of writing a multi-word phrase as its abbreviation

    @property
    def split(self) -> str:
        return split_of(self.id)


@dataclass
class Dataset:
    seed: int
    mechanics: list[Mechanic]
    entries: list[Entry]
    manual: list[list[str]]

    def entries_for(self, split: str, include_planted: bool = True) -> list[Entry]:
        return [e for e in self.entries if e.split == split and (include_planted or not e.planted)]

    def clean_sentences(self, split: str = "train") -> list[list[str]]:
        """Truth word sequences of the entries of one split (planted entries excluded)."""
        return [truth_words(e) for e in self.entries_for(split, include_planted=False)]

    def labelled_pairs(self, split: str = "train") -> list[tuple[str, str, str]]:
        """(observed, intended, process) for every word the process mixture produced."""
        return [
            (t.observed, t.intended, t.process)
            for e in self.entries_for(split)
            for t in e.tokens
            if t.process in PROCESSES
        ]

    def truth_repeats(self) -> list[RepeatCluster]:
        records = [DefectRecord(e.id, e.tail, e.day, e.ata, e.component) for e in self.entries]
        return find_repeats(records)


def truth_words(entry: Entry) -> list[str]:
    return [w for t in entry.tokens for w in t.intended.split(" ")]


# --------------------------------------------------------------------------------------------
# Content: what a mechanic means to say
# --------------------------------------------------------------------------------------------


def _task_number(rng: random.Random, ata: int) -> str:
    return f"{ata}-{rng.randint(10, 59)}-{rng.choice((0, 10, 20, 30)):02d}"


def _units(text: str) -> list[str]:
    return text.split(" ") if text else []


def _position(rng: random.Random, comp: lx.Component) -> list[str]:
    if comp.engine:
        return _units(rng.choice(lx.ENGINE_POSITIONS))
    return _units(rng.choice(lx.SIDE_POSITIONS))


def _symptom(rng: random.Random, comp: lx.Component) -> list[str]:
    if not comp.gauge:
        return _units(rng.choice(lx.PART_SYMPTOMS))
    kind = rng.choices(("indication", "indicator", "reading"), weights=(0.32, 0.23, 0.45))[0]
    if kind == "indication":
        return ["indication", *_units(rng.choice(lx.INDICATION_SYMPTOMS))]
    if kind == "indicator":
        return ["indicator", *_units(rng.choice(lx.INDICATOR_SYMPTOMS))]
    return _units(rng.choice(lx.GAUGE_READINGS))


def _action(rng: random.Random, ata: int) -> list[str]:
    if rng.random() < 0.10:
        return ["no fault found"]
    out = [rng.choice(lx.ACTIONS), rng.choice(lx.PARTS)]
    if out[0] == "replaced" and rng.random() < 0.18:
        out += ["part number", f"{rng.randint(1000, 9999)}-{rng.randint(10, 999)}"]
    roll = rng.random()
    if roll < 0.26:
        out += ["in accordance with", "amm"]
    elif roll < 0.40:
        out += ["reference", rng.choice(lx.REFERENCES), "task", _task_number(rng, ata)]
    elif roll < 0.52:
        out += ["per", rng.choice(("wdm", "sb", "amm"))]
    return out


def make_content(rng: random.Random) -> tuple[lx.Component, list[str]]:
    """One entry's intended text as a list of units (a unit is a word, a number or a phrase)."""
    comp = rng.choice(lx.COMPONENTS)
    pos = _position(rng, comp)
    name = comp.name.split(" ")
    shape = rng.choices(
        ("standard", "temporary", "press_test", "refrigerant"), weights=(0.70, 0.12, 0.07, 0.11)
    )[0]
    if comp.ata == 21 and rng.random() < 0.5:
        shape = "refrigerant"
    elif shape == "refrigerant":
        shape = "standard"
    if shape == "standard":
        units = pos + name + _symptom(rng, comp) + _action(rng, comp.ata)
        units += _units(rng.choice(lx.CHECKS))
    elif shape == "temporary":
        units = pos + name + _symptom(rng, comp)
        units += ["temporary", rng.choice(lx.REPAIR_KINDS), rng.choice(lx.REPAIR_STATES)]
        units += ["deferred", "per", "mel", "item", f"{comp.ata}-{rng.randint(1, 99):02d}"]
    elif shape == "press_test":
        units = pos + name + ["warning", "lamp", "failed", "press", "to", "test"]
        units += ["replaced", "lamp", "press", "to", "test", rng.choice(("good", "satisfactory"))]
    else:
        units = pos + name + ["refrigerant", "level", "low", "serviced", "refrigerant"]
        units += _units(rng.choice(("leak check good", "operational check good")))
    return comp, units


_MANUAL_VERBS = (
    "replace",
    "inspect",
    "check",
    "clean",
    "adjust",
    "test",
    "service",
    "rectify",
    "lubricate",
    "tighten",
    "torque",
)


def make_manual_sentence(rng: random.Random) -> list[str]:
    comp = rng.choice(lx.COMPONENTS)
    cname = comp.name
    part = rng.choice(lx.PARTS)
    part2 = rng.choice(lx.PARTS)
    verb = rng.choice(_MANUAL_VERBS)
    side = rng.choice(("left", "right"))
    templates = (
        f"remove the {part} from the {cname}",
        f"install the new {part} on the {cname}",
        f"do an operational check of the {cname}",
        f"inspect the {part} for damage and corrosion",
        f"do an inspection of the {cname} before the replacement of the {part}",
        f"{verb} the {part} and the {part2}",
        f"if the {cname} indication is {rng.choice(lx.INDICATION_SYMPTOMS)} replace the {part}",
        f"make sure that the {cname} indicator is not {rng.choice(lx.INDICATOR_SYMPTOMS)}",
        f"the {cname} is {rng.choice(lx.PART_SYMPTOMS)} if the {part} is "
        f"{rng.choice(lx.PART_SYMPTOMS)}",
        f"a temporary {rng.choice(lx.REPAIR_KINDS)} can be made if the {part} is damaged",
        "push the press to test switch and make sure that the warning lamp comes on",
        "service the cooling unit with refrigerant if the refrigerant level is low",
        f"refer to the {rng.choice(lx.REFERENCES)} task {_task_number(rng, comp.ata)} "
        f"for the {cname}",
        f"do the task in accordance with the {rng.choice(lx.REFERENCES)}",
        f"write no fault found in the log if the {cname} is serviceable",
        f"lubricate the {part} and tighten the clamp to the correct torque",
        f"the {cname} must be within the limit",
        f"{side} engine {cname} reading is {rng.choice(('high', 'low'))} and the position is "
        f"{rng.choice(('loose', 'correct'))}",
        f"the part number of the {part} is {rng.randint(1000, 9999)}-{rng.randint(10, 999)}",
        f"the generator control unit and the controller are an assembly with a bracket and a "
        f"bearing for the {side} ground",
        "the deferred item can be carried out without the cabin ventilation avionics",
        "the recirculation steering and the transformer rectifier unit have a charger "
        "and a battery with a selector and a panel and a door and a duct and a fitting",
        f"{verb} the exciter and the ignition and the sensor of the starter and the fuse and the "
        "relay and the gasket and the seal",
        "the fluctuating function and the lamp reading is applied and fitted to the "
        "manual by the aileron and the elevator and the rudder and the spoiler",
    )
    return rng.choice(templates).split(" ")


# --------------------------------------------------------------------------------------------
# Writing: how a mechanic abbreviates
# --------------------------------------------------------------------------------------------

_NEIGHBOURS = {
    "a": "qsz", "b": "vgn", "c": "xvd", "d": "sfe", "e": "wrd", "f": "dgr", "g": "fht",
    "h": "gjy", "i": "uok", "j": "hku", "k": "jli", "l": "kop", "m": "nj", "n": "bmh",
    "o": "ipl", "p": "ol", "q": "wa", "r": "etf", "s": "adw", "t": "ryg", "u": "yij",
    "v": "cfb", "w": "qes", "x": "zcs", "y": "tuh", "z": "xas",
}  # fmt: skip


def make_typo(word: str, rng: random.Random, known: frozenset[str]) -> str | None:
    """One keystroke error that keeps the first letter and does not spell another known word."""
    for _ in range(20):
        op = rng.choice(("delete", "transpose", "substitute", "insert"))
        i = rng.randrange(1, len(word))
        if op == "delete":
            out = word[:i] + word[i + 1 :]
        elif op == "transpose" and i < len(word) - 1 and word[i] != word[i + 1]:
            out = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
        elif op == "substitute":
            out = word[:i] + rng.choice(_NEIGHBOURS.get(word[i], "e")) + word[i + 1 :]
        elif op == "insert":
            out = (
                word[:i]
                + rng.choice((word[i], rng.choice("abcdefghijklmnopqrstuvwxyz")))
                + word[i:]
            )
        else:
            continue
        if (
            out != word
            and len(out) >= 3
            and out not in known
            and damerau_levenshtein(out, word) == 1
        ):
            return out
    return None


class Writer:
    """Turns intended units into observed tokens in one mechanic's style."""

    def __init__(self, vocab: Iterable[str]) -> None:
        self.channel = ChannelModel(lx.ABBREVIATIONS_OF)
        self.known = frozenset(vocab) | frozenset(a.lower() for a in lx.SEED_DICTIONARY)

    def probs(self, mech: Mechanic, word: str) -> dict[str, float]:
        """The mechanic's weights renormalised over the processes feasible for this word."""
        feasible = self.channel.feasible(word)
        z = sum(mech.weights[p] for p in feasible)
        return {p: mech.weights[p] / z for p in feasible}

    def write(self, mech: Mechanic, units: Sequence[str], rng: random.Random) -> list[Token]:
        out: list[Token] = []
        for unit in units:
            if is_passthrough(unit):
                out.append(Token(unit.upper(), unit, "passthrough"))
            elif " " in unit:
                if unit in lx.ABBREVIATIONS_OF and rng.random() < mech.phrase_abbr:
                    abbr = self._form(mech, unit, rng)
                    out.append(Token(abbr, unit, "phrase"))
                else:
                    for word in unit.split(" "):
                        out.append(self._word(mech, word, rng))
            else:
                out.append(self._word(mech, unit, rng))
        return out

    def _form(self, mech: Mechanic, word: str, rng: random.Random) -> str:
        forms = lx.ABBREVIATIONS_OF[word]
        return rng.choices(forms, weights=[mech.form_bias[f] for f in forms])[0]

    def _length_pick(self, mech: Mechanic, forms: list[str], rng: random.Random) -> str:
        weights = [math.exp(-abs(len(f) - mech.trunc_len) / 1.5) for f in forms]
        return rng.choices(forms, weights=weights)[0]

    def _word(self, mech: Mechanic, word: str, rng: random.Random) -> Token:
        probs = self.probs(mech, word)
        names = list(probs)
        process = rng.choices(names, weights=[probs[p] for p in names])[0]
        if process == "dictionary":
            observed = self._form(mech, word, rng)
        elif process == "truncation":
            observed = self._length_pick(mech, list(truncation_forms(word)), rng).upper()
        elif process == "vowel_drop":
            observed = vowel_drop_forms(word)[0].upper()
        elif process == "skeleton":
            observed = self._length_pick(mech, list(skeleton_forms(word)), rng).upper()
        elif process == "typo":
            typo = make_typo(word, rng, self.known)
            if typo is None:
                process, observed = "identity", word.upper()
            else:
                observed = typo.upper()
        else:
            observed = word.upper()
        return Token(observed, word, process)


def classify_process(observed: str, intended: str) -> str:
    """Best-fit process label for a hand-written pair."""
    if is_passthrough(observed):
        return "passthrough"
    low = observed.lower()
    if " " in intended:
        return "phrase"
    if low == intended:
        return "identity"
    if observed in lx.ABBREVIATIONS_OF.get(intended, ()):
        return "dictionary"
    if low in truncation_forms(intended):
        return "truncation"
    if low in vowel_drop_forms(intended):
        return "vowel_drop"
    if low in skeleton_forms(intended):
        return "skeleton"
    return "typo"


def _planted_tokens(observed: str, truth: str) -> tuple[Token, ...]:
    obs, tru = observed.split(" "), truth.split(" ")
    if len(obs) != len(tru):
        raise ValueError(f"planted entry is not aligned: {observed!r} / {truth!r}")
    return tuple(
        Token(o, t.replace("_", " "), classify_process(o, t.replace("_", " ")))
        for o, t in zip(obs, tru, strict=True)
    )


# --------------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------------


def _make_mechanics(rng: random.Random) -> list[Mechanic]:
    forms = sorted(lx.SEED_DICTIONARY)
    mechanics = []
    for i in range(N_MECHANICS):
        typo = rng.uniform(0.01, 0.06)
        raw = {p: BASE_MIXTURE[p] * rng.lognormvariate(0.0, 0.45) for p in BASE_MIXTURE}
        scale = (1.0 - typo) / sum(raw.values())
        weights = {p: raw[p] * scale for p in BASE_MIXTURE}
        weights["typo"] = typo
        mechanics.append(
            Mechanic(
                id=i,
                weights={p: weights[p] for p in PROCESSES},
                form_bias={f: rng.lognormvariate(0.0, 0.8) for f in forms},
                trunc_len=rng.choice((3, 4, 4, 5, 5, 6)),
                phrase_abbr=rng.uniform(0.35, 0.9),
            )
        )
    return mechanics


def _quotas() -> list[int]:
    train = [172] * 12 + [171] * 16  # 4,800
    return train + [150] * 4 + [75] * 8


def generate(
    seed: int = SEED,
    n_entries: int = N_ENTRIES,
    n_manual: int = N_MANUAL,
) -> Dataset:
    rng = random.Random(seed)
    mechanics = _make_mechanics(rng)
    quotas = _quotas()
    scale = n_entries / sum(quotas)
    if scale != 1.0:
        quotas = [max(1, round(q * scale)) for q in quotas]
    tails = [f"AC{101 + i}" for i in range(N_TAILS)]

    # (tail, component) -> days already used, so no two entries repeat within the window
    used: dict[tuple[str, tuple[int, str]], list[int]] = {}
    planted_by_mech: dict[int, int] = {}
    for tail, comp, items in PLANTED:
        for day, mech, _obs, _truth in items:
            used.setdefault((tail, comp), []).append(day)
            planted_by_mech[mech] = planted_by_mech.get(mech, 0) + 1

    pending: list[tuple[int, str, int, lx.Component, list[str]]] = []
    for mech, quota in enumerate(quotas):
        for _ in range(quota - planted_by_mech.get(mech, 0)):
            while True:
                comp, units = make_content(rng)
                tail, day = rng.choice(tails), rng.randrange(N_DAYS)
                days = used.setdefault((tail, comp.key), [])
                if all(abs(day - d) > REPEAT_WINDOW_DAYS for d in days):
                    days.append(day)
                    break
            pending.append((mech, tail, day, comp, units))

    manual_units = [make_manual_sentence(rng) for _ in range(n_manual)]
    vocab = {w for _, _, _, _, units in pending for u in units for w in u.split(" ")}
    vocab |= {w for sent in manual_units for w in sent}
    for _tail, _comp, items in PLANTED:
        for _d, _m, _o, truth in items:
            vocab |= {w for u in truth.split(" ") for w in u.split("_")}
    vocab = {w for w in vocab if not is_passthrough(w)}
    writer = Writer(vocab)

    raw_entries: list[tuple[int, int, str, Entry]] = []
    for seq, (mech, tail, day, comp, units) in enumerate(pending):
        tokens = tuple(writer.write(mechanics[mech], units, rng))
        raw_entries.append((day, seq, tail, Entry(0, tail, day, mech, comp.ata, comp.name, tokens)))
    for tail, comp, items in PLANTED:
        for day, mech, obs, truth in items:
            entry = Entry(0, tail, day, mech, comp[0], comp[1], _planted_tokens(obs, truth), True)
            raw_entries.append((day, len(raw_entries), tail, entry))
    raw_entries.sort(key=lambda r: (r[0], r[2], r[1]))
    entries = [
        Entry(i, e.tail, e.day, e.mechanic, e.ata, e.component, e.tokens, e.planted)
        for i, (_d, _s, _t, e) in enumerate(raw_entries)
    ]
    return Dataset(seed, mechanics, entries, manual_units)


def expected_mixture(dataset: Dataset, split: str = "train") -> dict[str, float]:
    """The process mixture the generator itself implies for the tokens of ``split``.

    Averages, over every token the mixture produced, the mechanic's weights renormalised over the
    processes feasible for that word. Independent of the sampled process labels.
    """
    channel = ChannelModel(lx.ABBREVIATIONS_OF)
    total = {p: 0.0 for p in PROCESSES}
    n = 0
    for entry in dataset.entries_for(split):
        weights = dataset.mechanics[entry.mechanic].weights
        for tok in entry.tokens:
            if tok.process not in PROCESSES:
                continue
            feasible = channel.feasible(tok.intended)
            z = sum(weights[p] for p in feasible)
            for p in feasible:
                total[p] += weights[p] / z
            n += 1
    return {p: v / n for p, v in total.items()}


# --------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------


def save(dataset: Dataset, directory: str | Path) -> None:
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "entries.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for e in dataset.entries:
            row = {
                "id": e.id,
                "tail": e.tail,
                "day": e.day,
                "mechanic": e.mechanic,
                "split": e.split,
                "ata": e.ata,
                "component": e.component,
                "planted": e.planted,
                "tokens": [[t.observed, t.intended, t.process] for t in e.tokens],
            }
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    (out / "manual.txt").write_text(
        "\n".join(" ".join(s) for s in dataset.manual) + "\n", encoding="utf-8", newline="\n"
    )
    meta = {
        "seed": dataset.seed,
        "mechanics": [
            {
                "id": m.id,
                "split": m.split,
                "weights": m.weights,
                "trunc_len": m.trunc_len,
                "phrase_abbr": m.phrase_abbr,
            }
            for m in dataset.mechanics
        ],
    }
    (out / "meta.json").write_text(
        json.dumps(meta, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def load(directory: str | Path) -> Dataset:
    src = Path(directory)
    entries = []
    for line in (src / "entries.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        entries.append(
            Entry(
                row["id"],
                row["tail"],
                row["day"],
                row["mechanic"],
                row["ata"],
                row["component"],
                tuple(Token(*t) for t in row["tokens"]),
                row["planted"],
            )
        )
    manual = [s.split(" ") for s in (src / "manual.txt").read_text(encoding="utf-8").splitlines()]
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    mechanics = [
        Mechanic(m["id"], m["weights"], {}, m["trunc_len"], m["phrase_abbr"])
        for m in meta["mechanics"]
    ]
    return Dataset(meta["seed"], mechanics, entries, manual)
