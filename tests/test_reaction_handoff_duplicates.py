"""Fixture-only tests for input validation at the score-reactions CLI."""

import json

import pytest

from synthetic_panel import cli, embeddings, testing


ORIGINAL = "The original positive reaction describes a useful benefit in this fixture."
CONFLICT = "The replacement positive reaction claims a stronger different benefit."
OTHER = "This second independent reaction describes a more limited benefit."


def _sample(index, reaction, *, variant="copy", persona="reader"):
    return {"variant_id": variant, "persona_id": persona, "sample_index": index, "reaction": reaction}


@pytest.fixture
def score_cli(tmp_path, monkeypatch):
    path = tmp_path / "reactions.json"
    calls = []

    def score(reaction, _anchors, *, temperature):
        calls.append(("score", reaction))
        score_value = {ORIGINAL: 4, CONFLICT: 5, OTHER: 1}[reaction]
        return score_value, [1.0 if index == score_value else 0.0 for index in range(1, 6)], "fixture"

    def embed(reactions):
        calls.append(("embed", tuple(reactions)))
        return [[1.0, 0.0] if reaction != OTHER else [0.0, 1.0] for reaction in reactions]

    monkeypatch.setattr(cli, "load_default_anchors", lambda _path: {"fixture": True})
    monkeypatch.setattr(testing, "calculate_ssr_score", score)
    monkeypatch.setattr(embeddings, "get_embeddings_batch", embed)

    def run(first_sample_records):
        records = [*first_sample_records, _sample(1, OTHER)]
        path.write_text(json.dumps({
            "schema_version": testing.PROMPT_SCHEMA_VERSION,
            "variants": {"copy": "Fixture copy"},
            "personas": ["reader"],
            "n_samples": 2,
            "records": records,
        }), encoding="utf-8")
        return cli.main(["score-reactions", str(path), "--json"])

    return run, calls


@pytest.mark.parametrize("reactions", [
    (ORIGINAL, CONFLICT),
    (CONFLICT, ORIGINAL),
    (ORIGINAL, ORIGINAL),
], ids=["conflict", "reversed-conflict", "identical-repeat"])
def test_duplicate_expected_sample_refuses_before_scoring(score_cli, capsys, reactions):
    run, calls = score_cli
    code = run([_sample(0, reaction) for reaction in reactions])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert captured.err.splitlines() == [
        "error: duplicate reaction key: ('copy', 'reader', 0); supply one record per expected sample",
    ]
    assert calls == []


@pytest.mark.parametrize("index", [0, "0", "  +0 "], ids=["integer", "integer-string", "normalized-string"])
def test_unique_expected_samples_keep_the_existing_result(score_cli, capsys, index):
    run, calls = score_cli
    assert run([_sample(index, ORIGINAL)]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    result = json.loads(captured.out)
    assert result["comparability"]["verdict"] == "comparable"
    assert result["ranking"] == [{"rank": 1, "score": 2.5, "variant_id": "copy"}]
    assert calls == [("score", ORIGINAL), ("score", OTHER), ("embed", (ORIGINAL, OTHER))]


@pytest.mark.parametrize("row, message", [
    (None, "invalid reaction record: expected an object"),
    ([], "invalid reaction record: expected an object"),
    (0.5, "invalid reaction record: expected an object"),
    (_sample(0.5, ORIGINAL), "invalid reaction sample_index: expected an integer"),
    (_sample(-0.5, ORIGINAL), "invalid reaction sample_index: expected an integer"),
    (_sample(0.0, ORIGINAL), "invalid reaction sample_index: expected an integer"),
    (_sample(False, ORIGINAL), "invalid reaction sample_index: expected an integer"),
    (_sample(True, ORIGINAL), "invalid reaction sample_index: expected an integer"),
    (_sample(None, ORIGINAL), "invalid reaction sample_index: expected an integer"),
    (_sample("bad", ORIGINAL), "invalid reaction sample_index: expected an integer"),
    (_sample([], ORIGINAL), "invalid reaction sample_index: expected an integer"),
], ids=["null-row", "list-row", "number-row", "fraction", "negative-fraction", "integer-float",
        "false", "true", "null-index", "nonnumeric-string", "list-index"])
def test_invalid_records_refuse_before_scoring(score_cli, capsys, row, message):
    run, calls = score_cli
    assert run([row]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [f"error: {message}"]
    assert calls == []


def test_invalid_later_record_refuses_before_scoring_earlier_valid_record(score_cli, capsys):
    run, calls = score_cli
    assert run([_sample(0, ORIGINAL), _sample(None, CONFLICT)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == ["error: invalid reaction sample_index: expected an integer"]
    assert calls == []


@pytest.mark.parametrize("row", [
    {"variant_id": "copy", "persona_id": "reader", "reaction": ORIGINAL},
    _sample(2, ORIGINAL),
    _sample(0, ORIGINAL, variant="unrelated"),
    _sample(0, ORIGINAL, persona="unrelated"),
], ids=["missing-index", "out-of-range", "other-variant", "other-persona"])
def test_ignored_rows_keep_the_existing_missing_sample_result(score_cli, capsys, row):
    run, calls = score_cli
    assert run([row]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    result = json.loads(captured.out)
    assert result["ranking"] == []
    assert result["comparability"]["verdict"] == "not_comparable"
    assert result["comparability"]["issues"] == [{
        "code": "missing_sample",
        "variant_id": "copy",
        "persona_id": "reader",
        "sample_index": 0,
        "message": "missing expected reaction sample",
    }]
    assert calls == [("score", OTHER), ("embed", (OTHER,))]
