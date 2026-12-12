from collections import Counter

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aircraft_log_cleaner.lm import EOS, KneserNeyLM

FIXTURE = [["check", "oil"], ["check", "oil", "pressure"], ["replace", "oil", "filter"]]


def test_hand_computed_bigram_probabilities():
    lm = KneserNeyLM(order=2, discount=0.75).fit(FIXTURE)
    # P(pressure | oil) = (1 - .75)/3 + .75 * 3/3 * 1/9
    assert lm.prob("pressure", ["oil"]) == pytest.approx(1 / 6, abs=1e-12)
    # P(oil | check) = (2 - .75)/2 + .75 * 1/2 * 2/9
    assert lm.prob("oil", ["check"]) == pytest.approx(17 / 24, abs=1e-12)


def test_end_of_sentence_is_predicted():
    lm = KneserNeyLM(order=2, discount=0.75).fit(FIXTURE)
    # c(oil </s>) = 1: (1 - .75)/3 + .75 * 3/3 * P_cont(</s>) with P_cont = 3/9
    assert lm.prob(EOS, ["oil"]) == pytest.approx(0.25 / 3 + 0.75 / 3, abs=1e-12)


def reference_trigram(sentences, d=0.75):
    """Independent, brute-force interpolated Kneser-Ney trigram probabilities."""
    tri = Counter()
    for s in sentences:
        seq = ["<s>", "<s>", *s, EOS]
        for i in range(2, len(seq)):
            tri[tuple(seq[i - 2 : i + 1])] += 1
    cont2 = Counter()  # (v, w) -> distinct u
    for _u, v, w in tri:
        cont2[(v, w)] += 1
    cont1 = Counter()  # w -> distinct v
    for _v, w in cont2:
        cont1[w] += 1
    total1 = sum(cont1.values())

    def p1(w):
        return cont1[w] / total1

    def p2(w, v):
        row = {x: c for (y, x), c in cont2.items() if y == v}
        total = sum(row.values())
        if total == 0:
            return p1(w)
        return max(row.get(w, 0) - d, 0) / total + d * len(row) / total * p1(w)

    def p3(w, u, v):
        row = {x: c for (a, b, x), c in tri.items() if (a, b) == (u, v)}
        total = sum(row.values())
        if total == 0:
            return p2(w, v)
        return max(row.get(w, 0) - d, 0) / total + d * len(row) / total * p2(w, v)

    return p3


corpora = st.lists(
    st.lists(st.sampled_from(["a", "b", "c", "d"]), min_size=1, max_size=5),
    min_size=1,
    max_size=8,
)


@settings(deadline=None, max_examples=60)
@given(
    corpora, st.sampled_from(["a", "b", "c", "d", "<s>"]), st.sampled_from(["a", "b", "c", "<s>"])
)
def test_trigram_matches_reference_and_sums_to_one(sentences, u, v):
    lm = KneserNeyLM(order=3, discount=0.75).fit(sentences)
    ref = reference_trigram(sentences)
    for w in lm.symbols:
        assert lm.prob(w, [u, v]) == pytest.approx(ref(w, u, v), abs=1e-12)
    assert lm.distribution([u, v]).sum() == pytest.approx(1.0, abs=1e-9)


def test_trained_model_sums_to_one_in_50_random_contexts(model):
    import random

    rng = random.Random(7)
    seen = sorted({g[:2] for g in model.lm.counts})
    contexts = [list(rng.choice(seen)) for _ in range(35)]
    contexts += [[rng.choice(model.lm.vocab), rng.choice(model.lm.vocab)] for _ in range(15)]
    assert len(contexts) == 50
    for ctx in contexts:
        assert model.lm.distribution(ctx).sum() == pytest.approx(1.0, abs=1e-9)


def test_unseen_context_hands_all_mass_to_the_lower_order():
    lm = KneserNeyLM(order=3).fit(FIXTURE)
    # the trigram context (zzz, check) was never seen, so the bigram level answers:
    # P(oil | check) = (1 - .75)/1 + .75 * 1/1 * P_cont(oil), with P_cont(oil) = 2/9
    expected = 0.25 + 0.75 * 2 / 9
    assert lm.prob("oil", ["zzz", "check"]) == pytest.approx(expected, abs=1e-12)
    assert lm.prob("oil", ["yyy", "check"]) == pytest.approx(expected, abs=1e-12)


def test_out_of_vocabulary_word_has_zero_probability_and_a_log_floor():
    lm = KneserNeyLM(order=3).fit(FIXTURE)
    assert lm.prob("nonsense", ["check"]) == 0.0
    assert lm.logprob("nonsense", ["check"]) < -10


def test_round_trip_keeps_every_probability(model):
    from aircraft_log_cleaner.lm import KneserNeyLM as LM

    clone = LM.from_dict(model.lm.to_dict())
    for ctx in (["left", "engine"], ["oil", "pressure"], []):
        assert clone.distribution(ctx).tolist() == model.lm.distribution(ctx).tolist()


def test_in_domain_text_has_lower_perplexity_than_shuffled_text(model, dataset):
    from aircraft_log_cleaner.model import lm_sentences

    held_out = lm_sentences(dataset.clean_sentences("test"))
    shuffled = [list(reversed(s)) for s in held_out]
    assert model.lm.perplexity(held_out) < 0.5 * model.lm.perplexity(shuffled)
