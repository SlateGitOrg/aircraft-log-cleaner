from aircraft_log_cleaner.candidates import MAX_CANDIDATES


def texts(model, token):
    return [c.text for c in model.generator.for_token(token)]


def test_replaced_is_in_the_top_three_for_repld(model):
    assert "replaced" in texts(model, "REPLD")[:3]


def test_iaw_expands_to_a_phrase(model):
    cands = model.generator.for_token("IAW")
    assert cands[0].text == "in accordance with"
    assert cands[0].words == ("in", "accordance", "with")


def test_every_source_proposes_what_it_should(model):
    assert {"pressure", "press"} <= set(texts(model, "PRESS"))  # dictionary + prefix
    assert "replaced" in texts(model, "RPLCD")  # consonant skeleton
    assert "pressure" in texts(model, "PRSS")  # truncated skeleton
    assert texts(model, "CEHCK")[0] == "check"  # edit distance 1
    assert {"temperature", "temporary"} <= set(texts(model, "TEMP"))


def test_identity_is_always_a_candidate_for_in_vocabulary_tokens(model):
    for word in model.lm.vocab:
        if word == "<num>":
            continue
        cands = model.generator.for_token(word.upper())
        assert any(c.text == word for c in cands), word
        assert len(cands) <= MAX_CANDIDATES


def test_passthrough_tokens_have_one_unchanged_candidate(model):
    for token in ("#2", "79-21-00", "3043-221"):
        cands = model.generator.for_token(token)
        assert [c.text for c in cands] == [token]
        assert cands[0].channel == 0.0


def test_unknown_word_without_an_abbreviation_reading_can_pass_through(model):
    cands = model.generator.for_token("XYZZYQ")
    assert [c.text for c in cands] == ["xyzzyq"]
    assert cands[0].sources == ("oov",)


def test_candidates_are_ranked_by_channel_score(model):
    cands = model.generator.for_token("TEMP")
    scores = [c.channel for c in cands]
    assert scores == sorted(scores, reverse=True)
