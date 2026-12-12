import math

import pytest

from aircraft_log_cleaner import synth
from aircraft_log_cleaner.channel import (
    PROCESSES,
    ChannelModel,
    skeleton_forms,
    truncation_forms,
    vowel_drop,
    vowel_drop_forms,
)
from aircraft_log_cleaner.lexicon import ABBREVIATIONS_OF


def test_process_forms():
    assert vowel_drop("replaced") == "rplcd"
    assert vowel_drop_forms("oil") == ()  # too short to be a useful skeleton
    assert truncation_forms("press") == ("pre", "pres")
    assert skeleton_forms("pressure") == ("prs", "prss")
    assert skeleton_forms("fan") == ()


def test_weights_are_maximum_likelihood_with_add_one_smoothing():
    pairs = [("OIL", "oil", "identity")] * 3 + [("CEHCK", "check", "typo")]
    pairs += [("PRESS", "pressure", "dictionary")] * 2
    channel = ChannelModel(ABBREVIATIONS_OF).fit(pairs)
    counts = {p: 1 for p in PROCESSES} | {"identity": 4, "typo": 2, "dictionary": 3}
    for p in PROCESSES:
        assert channel.weights[p] == pytest.approx(counts[p] / 12)
    assert sum(channel.weights.values()) == pytest.approx(1.0)


def test_learned_weights_are_within_003_of_the_generator_mixture(dataset, model):
    expected = synth.expected_mixture(dataset, "train")
    for process in PROCESSES:
        assert abs(model.channel.weights[process] - expected[process]) <= 0.03, process


def test_only_feasible_processes_are_mixed():
    channel = ChannelModel(ABBREVIATIONS_OF)
    assert channel.feasible("oil") == ("identity",)
    assert "typo" in channel.feasible("check")
    assert "dictionary" in channel.feasible("replaced")
    assert channel.feasible("in accordance with") == ("dictionary",)
    # a three-letter word can only be written in full, so that reading is certain
    assert channel.log_prob("OIL", "oil") == pytest.approx(0.0)


def test_typo_probability_decays_with_distance():
    channel = ChannelModel(ABBREVIATIONS_OF, epsilon=0.1)
    one = channel.process_probs("CEHCK", "check")["typo"]
    two = channel.process_probs("CEHKC", "check")["typo"]
    assert one == pytest.approx(0.1)
    assert two == pytest.approx(0.01)
    assert channel.process_probs("CHECKEDXX", "check")["typo"] == 0.0


def test_dictionary_probability_is_uniform_over_the_word_forms():
    channel = ChannelModel(ABBREVIATIONS_OF)
    assert channel.process_probs("REPLD", "replaced")["dictionary"] == pytest.approx(0.5)
    assert channel.process_probs("RPLD", "replaced")["dictionary"] == pytest.approx(0.5)
    assert channel.process_probs("REPL", "replaced")["dictionary"] == 0.0


def test_identity_beats_other_readings_of_a_valid_word(model):
    ch = model.channel
    assert ch.log_prob("PRESS", "press") > ch.log_prob("PRESS", "pressure")
    assert math.isfinite(ch.log_prob("ZZZZ", "check"))
    assert ch.explain("REPLD", "replaced").keys() == {"dictionary"}
