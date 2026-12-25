"""Every caller of the five-bin distribution average, without a model or network."""

import asyncio
import sys
from types import SimpleNamespace

import pytest

from synthetic_panel import scoring, testing

DISTRIBUTIONS = [
    [0.6, 0.1, 0.2, 0.05, 0.05],
    [0.1, 0.2, 0.1, 0.3, 0.3],
    [0.0, 0.1, 0.2, 0.3, 0.4],
]
MEAN = [sum(row[i] for row in DISTRIBUTIONS) / 3 for i in range(5)]


@pytest.mark.parametrize("mode", ["sync", "async", "batch"])
def test_callers_average_only_successful_distributions(monkeypatch, mode):
    outcomes = [None, *DISTRIBUTIONS]  # the first sample fails to score
    responses = [f"reaction-{i}" for i in range(len(outcomes))]
    iterator = iter(responses)

    def score(response, _anchors):
        row = outcomes[responses.index(response)]
        if row is None:
            raise testing.SSRScoringError("synthetic scoring failure")
        return 2.0, row, "ssr"

    async def generate(*_args):
        return next(iterator)

    monkeypatch.setattr(testing, "calculate_ssr_score", score)
    monkeypatch.setattr(testing, "generate_response", lambda *_args: next(iterator))
    monkeypatch.setattr(testing, "generate_response_async", generate)
    monkeypatch.setattr(testing, "build_persona_prompt", lambda _persona: "persona")
    monkeypatch.setattr(testing, "get_stimulus_prompt", lambda *_args: "stimulus")
    args = (("offline", None), {}, "headline", "copy", {}, len(responses))

    if mode == "batch":
        result = testing._process_batch_results(
            {f"persona_v0_s{i}": response for i, response in enumerate(responses)},
            {},
            ["persona"],
            ["copy"],
            {},
            len(responses),
        )["persona"][0]
    elif mode == "sync":
        result = testing.test_variation(*args)
    else:
        result = asyncio.run(testing.test_variation_async(*args))

    assert result["distribution"] == MEAN
    assert result["scoring_method"] == "ssr_partial"


def test_multi_set_scoring_averages_across_reference_sets(monkeypatch):
    rows = iter(DISTRIBUTIONS)
    monkeypatch.setattr(scoring, "get_embedding", lambda _text: [1.0])
    monkeypatch.setattr(scoring, "is_multi_set_format", lambda _anchors: True)
    monkeypatch.setattr(
        scoring, "_calculate_single_set_distribution", lambda *_args: next(rows)
    )
    _, probs, _ = scoring.calculate_ssr_score("text", {"a": {}, "b": {}, "c": {}}, 1.0)
    assert probs == MEAN


def test_tracking_averages_each_variation_with_the_default_distribution(monkeypatch):
    captured = {}

    class Store:
        def record_test_predictions(self, **kwargs):
            captured.update(kwargs)
            return []

    monkeypatch.setitem(
        sys.modules, "calibration", SimpleNamespace(CalibrationStore=Store)
    )
    monkeypatch.setattr(testing, "get_config_fingerprint", lambda _personas: {})
    testing.track_predictions(
        "id",
        "name",
        "headline",
        ["first", "second"],
        {
            "first": [
                {"content": "one", "score": 2.0, "distribution": DISTRIBUTIONS[0]}
            ],
            "second": [{"content": "one", "score": 4.0}],
        },
    )
    assert captured["results"][0]["distribution"] == [
        (DISTRIBUTIONS[0][i] + 0.2) / 2 for i in range(5)
    ]
