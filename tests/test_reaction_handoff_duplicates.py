"""Fixture-only tests for duplicate sample keys at the score-reactions CLI."""

import json

import pytest

from synthetic_panel import cli, embeddings, testing


ORIGINAL = "The original positive reaction describes a useful benefit in this fixture."
CONFLICT = "The replacement positive reaction claims a stronger different benefit."
OTHER = "This second independent reaction describes a more limited benefit."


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

    def run(first_sample_reactions):
        records = [
            {"variant_id": "copy", "persona_id": "reader", "sample_index": index, "reaction": reaction}
            for index, reaction in [(0, value) for value in first_sample_reactions] + [(1, OTHER)]
        ]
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
    code = run(reactions)
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert captured.err.splitlines() == [
        "error: duplicate reaction key: ('copy', 'reader', 0); supply one record per expected sample",
    ]
    assert calls == []


def test_unique_expected_samples_keep_the_existing_result(score_cli, capsys):
    run, calls = score_cli
    assert run((ORIGINAL,)) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    result = json.loads(captured.out)
    assert result["comparability"]["verdict"] == "comparable"
    assert result["ranking"] == [{"rank": 1, "score": 2.5, "variant_id": "copy"}]
    assert calls == [("score", ORIGINAL), ("score", OTHER), ("embed", (ORIGINAL, OTHER))]
