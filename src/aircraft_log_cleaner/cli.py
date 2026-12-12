"""Command line: gen, train, normalize, eval, repeats."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from aircraft_log_cleaner import __version__, synth
from aircraft_log_cleaner.evaluate import (
    CLASSES,
    Report,
    baseline_normalizer,
    channel_only_normalizer,
    evaluate,
    repeat_result,
)
from aircraft_log_cleaner.model import Model, train
from aircraft_log_cleaner.tokenize import tokenize


def _fmt(x: float) -> str:
    return "  n/a" if x != x else f"{x:.3f}"


def _out(text: str = "") -> None:
    sys.stdout.write(text + "\n")


def cmd_gen(args: argparse.Namespace) -> int:
    dataset = synth.generate(seed=args.seed)
    synth.save(dataset, args.out)
    counts = {s: len(dataset.entries_for(s)) for s in ("train", "dev", "test")}
    _out(
        f"wrote {len(dataset.entries)} entries "
        f"(train {counts['train']}, dev {counts['dev']}, test {counts['test']}) "
        f"and {len(dataset.manual)} manual sentences to {args.out}"
    )
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    dataset = synth.load(args.data)
    model = train(dataset, progress=None if args.quiet else _out)
    model.save(args.out)
    _out(f"saved model to {args.out} (lambda {model.lam})")
    return 0


def cmd_normalize(args: argparse.Namespace) -> int:
    model = Model.load(args.model)
    tokens = tokenize(args.text)
    decoded = model.normalize_tokens(tokens)
    _out(f"raw:         {' '.join(tokens)}")
    _out(f"normalised:  {decoded.text}")
    _out(f"score:       {decoded.score:.2f} (lambda {model.lam})")
    wanted = {t.strip().upper() for t in args.show.split(",")} if args.show else None
    rows = model.explain(tokens, top=args.top)
    shown = [(t, r) for t, r in zip(tokens, rows, strict=True) if _wanted(t, r, wanted)]
    if shown:
        _out()
        _out(f"{'token':<10} {'candidate':<24} {'channel':>8} {'lm':>8} {'total':>8}")
    for token, cands in shown:
        for i, c in enumerate(cands):
            mark = "*" if c.chosen else " "
            label = token if i == 0 else ""
            _out(f"{label:<10} {mark}{c.text:<23} {c.channel:>8.2f} {c.lm:>8.2f} {c.total:>8.2f}")
    return 0


def _wanted(token: str, cands: Sequence, wanted: set[str] | None) -> bool:
    if wanted is not None:
        return token in wanted
    return len(cands) > 1


def cmd_eval(args: argparse.Namespace) -> int:
    dataset = synth.load(args.data)
    model = Model.load(args.model)
    base = baseline_normalizer()
    chan = channel_only_normalizer(model.generator)

    def full(tokens: Sequence[str]) -> list[str]:
        return [c.text for c in model.normalize_tokens(tokens).candidates]

    reports: dict[str, tuple[int, Report, Report, Report]] = {}
    for split in ("train", "dev", "test"):
        entries = dataset.entries_for(split)
        reports[split] = (
            len(entries),
            evaluate(entries, full),
            evaluate(entries, chan),
            evaluate(entries, base),
        )

    n, rep, cho, bas = reports[args.split]
    _out(f"split: {args.split} mechanics ({n} entries), lambda {model.lam}")
    _out()
    _out(f"{'token class':<31} {'tokens':>7} {'full':>7} {'channel-only':>13} {'dictionary':>11}")

    def line(label: str, count: int, a: float, b: float, c: float) -> None:
        _out(f"{label:<31} {count:>7} {_fmt(a):>7} {_fmt(b):>13} {_fmt(c):>11}")

    for cls in CLASSES:
        line(
            cls,
            rep.by_class[cls].n,
            rep.by_class[cls].accuracy,
            cho.by_class[cls].accuracy,
            bas.by_class[cls].accuracy,
        )
    line(
        "abbreviated or misspelt",
        rep.abbreviated.n,
        rep.abbreviated.accuracy,
        cho.abbreviated.accuracy,
        bas.abbreviated.accuracy,
    )
    line(
        "ambiguous (TEMP PRESS IND REF)",
        rep.ambiguous.n,
        rep.ambiguous.accuracy,
        cho.ambiguous.accuracy,
        bas.ambiguous.accuracy,
    )
    line(
        "valid words rewritten",
        rep.by_class["identity"].n,
        rep.overcorrection,
        cho.overcorrection,
        bas.overcorrection,
    )
    _out()
    _out("by writer split (abbreviated / ambiguous accuracy; share of valid words rewritten)")
    _out(
        f"{'split':<6} {'entries':>7} {'abbr full':>10} {'abbr dict':>10} "
        f"{'amb full':>9} {'amb dict':>9} {'rewritten':>10}"
    )
    for split in ("train", "dev", "test"):
        count, r, _c, b = reports[split]
        _out(
            f"{split:<6} {count:>7} {_fmt(r.abbreviated.accuracy):>10} "
            f"{_fmt(b.abbreviated.accuracy):>10} {_fmt(r.ambiguous.accuracy):>9} "
            f"{_fmt(b.ambiguous.accuracy):>9} {_fmt(r.overcorrection):>10}"
        )
    return 0


def cmd_repeats(args: argparse.Namespace) -> int:
    dataset = synth.load(args.data)
    model = Model.load(args.model)
    entries = dataset.entries
    planted = dataset.truth_repeats()

    raw = repeat_result(entries, lambda e: [t.observed for t in e.tokens], planted)
    cache: dict[int, list[str]] = {}

    def normalised(entry: synth.Entry) -> list[str]:
        if entry.id not in cache:
            decoded = model.normalize(entry.raw)
            cache[entry.id] = [w for c in decoded.candidates for w in c.words]
        return cache[entry.id]

    norm = repeat_result(entries, normalised, planted)
    _out(f"{len(entries)} entries, {len({e.tail for e in entries})} tails")
    _out(f"planted repeat defects (generator truth): {len(planted)}")
    _out()
    _out(f"{'grouping':<12} {'clusters found':>15} {'planted recovered':>18}")
    _out(f"{'raw':<12} {len(raw.detected):>15} {raw.recovered:>14} of {len(planted)}")
    _out(f"{'normalised':<12} {len(norm.detected):>15} {norm.recovered:>14} of {len(planted)}")
    _out()
    _out("normalised clusters:")
    for c in norm.detected:
        _out(
            f"  {c.tail}  ATA {c.ata}  {c.component:<22} entries {len(c.entry_ids)}  "
            f"days {c.first_day}-{c.last_day}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aircraft-log-cleaner",
        description="Normalise aviation tech-log shorthand with a noisy channel and a "
        "Kneser-Ney language model.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("gen", help="generate the synthetic tech logs and manual text")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--seed", type=int, default=synth.SEED)
    p.set_defaults(func=cmd_gen)

    p = sub.add_parser("train", help="fit the language model, channel and lambda")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="model file to write")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("normalize", help="normalise one entry and show per-token candidates")
    p.add_argument("text")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--top", type=int, default=3, help="candidates shown per token")
    p.add_argument("--show", help="comma-separated tokens to show candidates for")
    p.set_defaults(func=cmd_normalize)

    p = sub.add_parser("eval", help="accuracy by token class and writer split")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--split", choices=("train", "dev", "test"), default="test")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("repeats", help="repeat defects, raw versus normalised")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.set_defaults(func=cmd_repeats)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError) as exc:
        reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
        name = f" {exc.filename}" if isinstance(exc, OSError) and exc.filename else ""
        sys.stderr.write(f"aircraft-log-cleaner: error: {reason}{name}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
