from hypothesis import given, settings
from hypothesis import strategies as st

from aircraft_log_cleaner.distance import DeletionIndex, damerau_levenshtein

words = st.text(alphabet="abc", max_size=6)


def test_known_distances():
    assert damerau_levenshtein("CEHCK", "CHECK") == 1  # transposition
    assert damerau_levenshtein("PRSS", "PRESS") == 1  # insertion
    assert damerau_levenshtein("RPLCD", "REPLACED") == 3
    assert damerau_levenshtein("", "ABC") == 3
    assert damerau_levenshtein("SAME", "SAME") == 0


def test_transposition_costs_one_not_two():
    assert damerau_levenshtein("ab", "ba") == 1
    assert damerau_levenshtein("ca", "abc") == 3  # optimal alignment, not full Damerau


@settings(deadline=None)
@given(words, words)
def test_symmetric_and_bounded(a, b):
    d = damerau_levenshtein(a, b)
    assert d == damerau_levenshtein(b, a)
    assert abs(len(a) - len(b)) <= d <= max(len(a), len(b))
    assert (d == 0) == (a == b)


@settings(deadline=None)
@given(st.lists(words, min_size=1, max_size=25), words)
def test_deletion_index_matches_brute_force(vocab, term):
    index = DeletionIndex(vocab, max_distance=2)
    expected = sorted(
        {
            (w, damerau_levenshtein(term, w))
            for w in set(vocab)
            if damerau_levenshtein(term, w) <= 2
        },
        key=lambda item: (item[1], item[0]),
    )
    assert index.lookup(term) == expected


def test_deletion_index_respects_a_smaller_limit():
    index = DeletionIndex(["check", "chick", "chuck", "checked"], max_distance=2)
    assert [w for w, _ in index.lookup("chack", 1)] == ["check", "chick", "chuck"]
    assert index.lookup("cehck", 1) == [("check", 1)]
