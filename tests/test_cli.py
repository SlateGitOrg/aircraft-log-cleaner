import re

from aircraft_log_cleaner.cli import main

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def run(capsys, *argv):
    assert main([str(a) for a in argv]) == 0
    out = ANSI.sub("", capsys.readouterr().out)
    return re.sub(r"[ \t]+", " ", out)


def test_gen_writes_the_same_bytes_as_the_in_process_generator(files, tmp_path, capsys):
    out = run(capsys, "gen", "--out", tmp_path / "again")
    assert "wrote 6000 entries (train 4800, dev 600, test 600)" in out
    for name in ("entries.jsonl", "manual.txt", "meta.json"):
        assert (tmp_path / "again" / name).read_bytes() == (files / "data" / name).read_bytes()


def test_normalize_prints_text_and_candidate_scores(files, capsys):
    out = run(
        capsys, "normalize", "TEMP REPAIR CARRIED OUT", "--model", files / "model.json",
        "--show", "TEMP",
    )  # fmt: skip
    assert "normalised: temporary repair carried out" in out
    assert re.search(r"TEMP \*temporary [-\d.]+ [-\d.]+ [-\d.]+", out)
    assert re.search(r"temperature [-\d.]+ [-\d.]+ [-\d.]+", out)


def test_eval_table_lists_every_class_and_the_baseline(files, capsys):
    out = run(capsys, "eval", "--data", files / "data", "--model", files / "model.json")
    for label in ("identity", "dictionary", "truncation", "vowel_drop", "skeleton", "typo"):
        assert label in out
    assert "channel-only" in out and "dictionary" in out
    assert "ambiguous" in out and "valid words rewritten" in out
    assert re.search(r"test 600 ", out)


def test_repeats_reports_raw_versus_normalised(files, capsys):
    out = run(capsys, "repeats", "--data", files / "data", "--model", files / "model.json")
    assert "planted repeat defects (generator truth): 3" in out
    assert re.search(r"normalised \d+ 3 of 3", out)
    assert re.search(r"raw \d+ [01] of 3", out)
    assert "AC107 ATA 79 oil pressure" in out


def test_version_flag(capsys):
    import pytest

    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "aircraft-log-cleaner 0.1.0" in capsys.readouterr().out


def test_missing_files_and_bad_model_versions_exit_cleanly(files, tmp_path, capsys):
    assert main(["normalize", "OIL PRESS LO", "--model", str(tmp_path / "none.json")]) == 1
    assert (
        main(["eval", "--data", str(tmp_path / "nodata"), "--model", str(files / "model.json")])
        == 1
    )
    bad = tmp_path / "old.json"
    bad.write_text('{"version": 0}\n', encoding="utf-8")
    assert main(["normalize", "OIL PRESS LO", "--model", str(bad)]) == 1
    err = capsys.readouterr().err
    assert err.count("aircraft-log-cleaner: error:") == 3
    assert "unsupported model file version: 0" in err
    assert "Traceback" not in err
