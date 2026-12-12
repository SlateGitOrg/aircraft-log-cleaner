from hypothesis import given, settings
from hypothesis import strategies as st

from aircraft_log_cleaner.tokenize import is_passthrough, tokenize


def test_slash_forms_position_marks_and_part_numbers_stay_whole():
    text = "L/H ENG #2 OIL PRESS IND FLUCT, REPLD XMTR P/N 3043-221 IAW AMM 79-21-00."
    assert tokenize(text) == [
        "L/H", "ENG", "#2", "OIL", "PRESS", "IND", "FLUCT", "REPLD", "XMTR",
        "P/N", "3043-221", "IAW", "AMM", "79-21-00",
    ]  # fmt: skip


def test_ata_reference_is_one_token_and_text_is_upper_cased():
    assert tokenize("see ata 79-21 and ATA32") == ["SEE", "ATA 79-21", "AND", "ATA32"]


def test_punctuation_is_dropped():
    assert tokenize("OPS CK GOOD; (NO DEFECTS) -- OK!") == [
        "OPS",
        "CK",
        "GOOD",
        "NO",
        "DEFECTS",
        "OK",
    ]


def test_passthrough_classification():
    assert all(is_passthrough(t) for t in ("#2", "79-21-00", "3043-221", "ATA 79", "28V"))
    assert not any(is_passthrough(t) for t in ("L/H", "OIL", "P/N", "W/O"))


@settings(deadline=None)
@given(st.text(alphabet=st.sampled_from("ABCXYZ /#-.,012 "), max_size=40))
def test_tokenising_joined_tokens_is_stable(text):
    once = tokenize(text)
    assert tokenize(" ".join(once)) == once
