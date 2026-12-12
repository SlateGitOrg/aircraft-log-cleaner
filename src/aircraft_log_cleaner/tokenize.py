"""Tech-log tokeniser.

Entries are upper-cased and split into tokens. Slash forms (``L/H``, ``P/N``), position marks
(``#2``), part numbers and task numbers (``3043-221``, ``79-21-00``) and ATA references
(``ATA 79``) stay whole. Commas, full stops and other punctuation are dropped.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(
    r"""
    ATA\s?\d{2}(?:-\d{2}(?:-\d{2})?)?      # ATA references: ATA 79, ATA79-21
  | \#\d+                                   # position marks: #2
  | [A-Z0-9]*\d[A-Z0-9]*(?:[-/.][A-Z0-9]+)* # numbers, part numbers, task numbers
  | [A-Z]+(?:/[A-Z]+)+                      # slash forms: L/H, R/H, P/N, W/O
  | [A-Z]+(?:-[A-Z]+)*                      # ordinary words
    """,
    re.VERBOSE,
)


_PASSTHROUGH_RE = re.compile(r"^#|[0-9]")


def tokenize(text: str) -> list[str]:
    """Split a raw tech-log entry into upper-case tokens."""
    return _TOKEN_RE.findall(text.upper())


def is_passthrough(token: str) -> bool:
    """True for tokens that are never rewritten: numbers, part numbers, ``#2``, ATA references."""
    return _PASSTHROUGH_RE.search(token) is not None
