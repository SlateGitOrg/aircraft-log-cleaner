import pytest

from aircraft_log_cleaner.decode import BeamDecoder


def words(model, text):
    return model.normalize(text).text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("EGT TEMP HI", "egt temperature high"),
        ("TEMP REPAIR CARRIED OUT", "temporary repair carried out"),
        ("OIL PRESS LO", "oil pressure low"),
        ("WARNING LAMP FAILED PRESS TO TEST", "warning lamp failed press to test"),
        ("HYD PRESS FLUCT", "hydraulic pressure fluctuating"),
    ],
)
def test_context_resolves_ambiguous_abbreviations(model, raw, expected):
    assert words(model, raw) == expected


def test_following_word_resolves_indication_versus_indicator(model):
    assert "indication fluctuating" in words(model, "L/H ENG OIL PRESS IND FLUCT")
    assert "indicator inoperative" in words(model, "OIL PRESS IND INOP")


def test_ref_is_reference_or_refrigerant_by_context(model):
    assert "reference amm task" in words(model, "REPLD XMTR REF AMM TASK 79-21-00")
    assert "refrigerant level low" in words(model, "COOLING UNIT REF LEVEL LOW")


def test_example_entry_from_the_problem_statement(model):
    out = words(model, "L/H ENG OIL PRESS IND FLUCT, REPLD XMTR IAW AMM, OPS CK GOOD")
    assert out == (
        "left engine oil pressure indication fluctuating replaced transmitter "
        "in accordance with amm operational check good"
    )


def test_numbers_and_position_marks_pass_through_unchanged(model):
    out = model.normalize("ENG #2 OIL QTY LO REF AMM 79-21-00")
    assert [c.text for c in out.candidates if c.sources == ("passthrough",)] == ["#2", "79-21-00"]


def test_decoding_is_deterministic_and_handles_empty_input(model):
    a = model.normalize("RH ENG BLD AIR TEMP HI").text
    assert a == model.normalize("RH ENG BLD AIR TEMP HI").text
    assert model.normalize("").text == ""


def test_wider_beam_never_scores_worse_than_greedy(model, dataset):
    greedy = BeamDecoder(model.lm, model.generator, model.lam, beam=1)
    wide = BeamDecoder(model.lm, model.generator, model.lam, beam=5)
    for entry in dataset.entries_for("test")[:60]:
        tokens = [t.observed for t in entry.tokens]
        assert wide.decode(tokens).score >= greedy.decode(tokens).score - 1e-9


def test_large_lambda_trusts_the_channel_and_lambda_zero_is_language_model_only(model):
    tokens = ["OIL", "PRESS", "LO"]
    trusting = model.normalize_tokens(tokens, lam=50.0)
    assert [c.text for c in trusting.candidates] == ["oil", "press", "low"]
    # with the channel switched off the language model alone prefers the full word
    lm_only = model.normalize_tokens(tokens, lam=0.0)
    assert [c.text for c in lm_only.candidates] == ["oil", "pressure", "low"]
