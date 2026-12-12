import json

import pytest

from aircraft_log_cleaner.model import Model


def test_saved_model_decodes_identically_after_loading(files, model):
    loaded = Model.load(files / "model.json")
    assert loaded.lam == model.lam
    assert loaded.channel.weights == model.channel.weights
    for text in (
        "L/H ENG OIL PRESS IND FLUCT, REPLD XMTR IAW AMM, OPS CK GOOD",
        "TEMP REPAIR C/O DEF PER MEL ITEM 21-14",
        "CEHCK HYD PRSS XDCR",
    ):
        assert loaded.normalize(text).text == model.normalize(text).text
        assert loaded.normalize(text).score == model.normalize(text).score


def test_model_file_is_sorted_compact_json(files):
    raw = (files / "model.json").read_text(encoding="utf-8")
    assert raw.endswith("}\n") and "\n" not in raw[:-1]
    data = json.loads(raw)
    assert list(data) == sorted(data)
    assert data["lm"]["order"] == 3 and data["lm"]["discount"] == 0.75


def test_unknown_file_version_is_rejected(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"version": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported model file version"):
        Model.load(path)


def test_explain_marks_the_chosen_candidate_and_adds_up(model):
    rows = model.explain(["OIL", "PRESS", "LO"], top=3)
    assert len(rows) == 3
    for row in rows:
        assert sum(c.chosen for c in row) <= 1
        for c in row:
            assert c.total == pytest.approx(c.lm + model.lam * c.channel)
    assert [next(c.text for c in row if c.chosen) for row in rows] == ["oil", "pressure", "low"]
