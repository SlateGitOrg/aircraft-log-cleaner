from aircraft_log_cleaner.defects import DefectRecord, assign, find_repeats


def test_longest_component_phrase_wins():
    assert assign("apu oil pressure low".split()) == (49, "apu oil pressure")
    assert assign("left engine oil pressure low".split()) == (79, "oil pressure")
    assert assign("apu generator failed".split()) == (49, "apu generator")
    assert assign("generator failed".split()) == (24, "generator")


def test_keyword_vote_gives_a_chapter_but_no_component():
    assert assign("hydraulic leak at the fitting".split()) == (29, None)
    assert assign("nothing relevant here".split()) == (None, None)


def test_raw_abbreviations_do_not_match_component_phrases():
    assert assign("L/H ENG OIL PRESS IND FLUCT".split()) == (79, None)


def rec(i, tail, day, ata=79, comp="oil pressure"):
    return DefectRecord(i, tail, day, ata, comp)


def test_repeat_window_is_inclusive_at_ten_days_and_chains():
    assert [c.entry_ids for c in find_repeats([rec(1, "A", 0), rec(2, "A", 10)])] == [(1, 2)]
    assert find_repeats([rec(1, "A", 0), rec(2, "A", 11)]) == []
    chain = find_repeats([rec(1, "A", 0), rec(2, "A", 9), rec(3, "A", 18)])
    assert [c.entry_ids for c in chain] == [(1, 2, 3)]
    assert (chain[0].first_day, chain[0].last_day) == (0, 18)


def test_repeats_need_the_same_tail_chapter_and_component():
    records = [
        rec(1, "A", 0),
        rec(2, "B", 1),
        rec(3, "A", 2, comp="oil filter"),
        rec(4, "A", 3, ata=29),
        DefectRecord(5, "A", 4, 79, None),
    ]
    assert find_repeats(records) == []


def test_unsorted_input_gives_a_stable_result():
    a = find_repeats([rec(2, "A", 5), rec(1, "A", 0), rec(3, "B", 0), rec(4, "B", 4)])
    b = find_repeats([rec(4, "B", 4), rec(3, "B", 0), rec(1, "A", 0), rec(2, "A", 5)])
    assert a == b
    assert [(c.tail, c.entry_ids) for c in a] == [("A", (1, 2)), ("B", (3, 4))]
