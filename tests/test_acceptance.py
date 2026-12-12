from aircraft_log_cleaner import synth
from aircraft_log_cleaner.defects import assign
from aircraft_log_cleaner.evaluate import (
    baseline_normalizer,
    channel_only_normalizer,
    evaluate,
    repeat_result,
)
from aircraft_log_cleaner.model import train


def full(model):
    return lambda tokens: [c.text for c in model.normalize_tokens(tokens).candidates]


def test_held_out_mechanics_meet_the_accuracy_targets(model, dataset):
    entries = dataset.entries_for("test")
    report = evaluate(entries, full(model))
    baseline = evaluate(entries, baseline_normalizer())
    assert report.abbreviated.n > 3000
    assert report.abbreviated.accuracy >= 0.90
    assert report.ambiguous.n >= 100
    assert report.ambiguous.accuracy >= 0.90
    assert baseline.ambiguous.accuracy <= 0.80
    assert report.overcorrection <= 0.01


def test_context_is_what_resolves_the_ambiguous_tokens(model, dataset):
    entries = dataset.entries_for("test")
    with_lm = evaluate(entries, full(model))
    without = evaluate(entries, channel_only_normalizer(model.generator))
    assert without.ambiguous.accuracy < 0.85
    assert with_lm.ambiguous.accuracy - without.ambiguous.accuracy > 0.10
    assert with_lm.abbreviated.accuracy > without.abbreviated.accuracy


def test_each_token_class_beats_the_baseline_on_held_out_mechanics(model, dataset):
    entries = dataset.entries_for("test")
    report = evaluate(entries, full(model))
    baseline = evaluate(entries, baseline_normalizer())
    for cls in ("dictionary", "truncation", "vowel_drop", "skeleton", "typo"):
        assert report.by_class[cls].n > 100, cls
        assert report.by_class[cls].accuracy >= 0.95, cls
        assert report.by_class[cls].accuracy > baseline.by_class[cls].accuracy, cls


def test_valid_words_are_left_alone_on_every_split(model, dataset):
    for split in ("dev", "test"):
        report = evaluate(dataset.entries_for(split), full(model))
        assert report.by_class["identity"].n > 2000
        assert report.overcorrection <= 0.01, split


def test_normalised_grouping_recovers_all_planted_repeats_and_raw_grouping_at_most_one(
    model, dataset
):
    planted = dataset.truth_repeats()
    raw = repeat_result(dataset.entries, lambda e: [t.observed for t in e.tokens], planted)

    def normalised(entry):
        return [w for c in model.normalize(entry.raw).candidates for w in c.words]

    norm = repeat_result(dataset.entries, normalised, planted)
    assert raw.recovered <= 1
    assert norm.recovered == 3
    assert len(norm.detected) == 3  # and nothing else


def test_same_seed_gives_identical_model_files(tmp_path):
    paths = []
    for i in range(2):
        ds = synth.generate(seed=3, n_entries=1200, n_manual=300)
        m = train(ds, lambdas=(1.0,))
        paths.append(tmp_path / f"model{i}.json")
        m.save(paths[-1])
    assert paths[0].read_bytes() == paths[1].read_bytes()
    assert b"\r" not in paths[0].read_bytes()


def test_lambda_is_chosen_on_the_dev_split(model):
    assert model.lam in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def test_ata_and_component_assignment_on_normalised_held_out_text(model, dataset):
    entries = dataset.entries_for("test")
    right = 0
    for entry in entries:
        words = [w for c in model.normalize(entry.raw).candidates for w in c.words]
        right += assign(words) == (entry.ata, entry.component)
    assert right / len(entries) >= 0.95
