from collections import Counter

from aircraft_log_cleaner import lexicon as lx
from aircraft_log_cleaner import synth
from aircraft_log_cleaner.tokenize import tokenize


def test_same_seed_gives_identical_data_and_a_different_seed_does_not():
    a = synth.generate(seed=5, n_entries=900, n_manual=60)
    b = synth.generate(seed=5, n_entries=900, n_manual=60)
    c = synth.generate(seed=6, n_entries=900, n_manual=60)
    assert [e.tokens for e in a.entries] == [e.tokens for e in b.entries]
    assert a.manual == b.manual
    assert [e.raw for e in a.entries] != [e.raw for e in c.entries]


def test_dataset_shape(dataset):
    assert len(dataset.entries) == 6000
    assert len(dataset.manual) == 2000
    assert len({e.tail for e in dataset.entries}) == 30
    assert {e.day for e in dataset.entries} <= set(range(180))
    assert {m.id for m in dataset.mechanics if m.split == "train"} == set(range(28))
    assert len([m for m in dataset.mechanics if m.split == "dev"]) == 4
    assert len([m for m in dataset.mechanics if m.split == "test"]) == 8
    assert len(dataset.entries_for("test")) == 600
    assert (
        {e.ata for e in dataset.entries}
        == set(lx.ATA_CHAPTERS)
        == {21, 24, 27, 29, 32, 36, 49, 79, 80}
    )
    assert [e.id for e in dataset.entries] == list(range(6000))
    assert dataset.entries == sorted(dataset.entries, key=lambda e: (e.day, e.tail, e.id))


def test_mechanic_styles_differ_and_typo_rates_are_one_to_six_percent(dataset):
    for m in dataset.mechanics:
        assert 0.01 <= m.weights["typo"] <= 0.06
        assert abs(sum(m.weights.values()) - 1.0) < 1e-9
    assert len({round(m.weights["identity"], 3) for m in dataset.mechanics}) > 30
    assert len({m.trunc_len for m in dataset.mechanics}) >= 3
    typo = Counter(t.process for e in dataset.entries for t in e.tokens)
    words = sum(n for p, n in typo.items() if p in synth.PROCESSES)
    assert 0.02 < typo["typo"] / words < 0.05


def test_every_token_round_trips_through_the_tokenizer(dataset):
    for e in dataset.entries:
        assert tokenize(e.raw) == [t.observed for t in e.tokens]


def test_token_labels_are_consistent_with_the_process(dataset):
    for e in dataset.entries[:1500]:
        for t in e.tokens:
            low = t.observed.lower()
            if t.process == "identity":
                assert low == t.intended
            elif t.process == "dictionary":
                assert t.observed in lx.ABBREVIATIONS_OF[t.intended]
            elif t.process == "truncation":
                assert t.intended.startswith(low) and 3 <= len(low) < len(t.intended)
            elif t.process == "vowel_drop":
                assert low[0] == t.intended[0] and not set(low[1:]) & set("aeiou")
            elif t.process == "typo":
                assert low != t.intended


def test_truth_repeats_are_exactly_the_three_planted_defects(dataset):
    clusters = dataset.truth_repeats()
    assert [(c.tail, c.component, len(c.entry_ids)) for c in clusters] == [
        ("AC107", "oil pressure", 3),
        ("AC112", "hydraulic quantity", 3),
        ("AC121", "bleed air temperature", 3),
    ]
    planted = {e.id for e in dataset.entries if e.planted}
    assert planted == {i for c in clusters for i in c.entry_ids}


def test_each_planted_defect_is_written_three_different_ways(dataset):
    for cluster in dataset.truth_repeats():
        entries = [e for e in dataset.entries if e.id in cluster.entry_ids]
        assert len({e.raw for e in entries}) == 3
        assert len({e.mechanic for e in entries}) == 3


def test_ambiguous_abbreviations_occur_in_both_senses(dataset):
    senses = {tok: Counter() for tok in lx.AMBIGUOUS_TOKENS}
    for e in dataset.entries:
        for t in e.tokens:
            if t.observed in senses:
                senses[t.observed][t.intended] += 1
    for tok, counts in senses.items():
        top, *rest = counts.most_common()
        assert len(counts) >= 2, tok
        assert rest[0][1] >= 0.2 * sum(counts.values()), (tok, counts)


def test_seed_dictionary_has_about_120_entries_and_covers_the_vocabulary(dataset, model):
    assert 110 <= len(lx.ABBREVIATIONS_OF) <= 130
    vocab = set(model.lm.vocab)
    for phrase in lx.ABBREVIATIONS_OF:
        assert set(phrase.split(" ")) <= vocab, phrase


def test_manual_corpus_is_clean_lower_case_text(dataset):
    assert all(w == w.lower() for s in dataset.manual for w in s)
    assert min(len(s) for s in dataset.manual) >= 5


def test_files_round_trip(files, dataset):
    loaded = synth.load(files / "data")
    assert [e.tokens for e in loaded.entries] == [e.tokens for e in dataset.entries]
    assert loaded.manual == dataset.manual
    assert [m.weights for m in loaded.mechanics] == [m.weights for m in dataset.mechanics]
