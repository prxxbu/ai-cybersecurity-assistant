import pytest
from app.evaluation import summarize_rankings


def test_rank_metrics():
    report = summarize_rankings([
        ("a", ["a", "b"]), ("b", ["a", "b"]),
        ("c", ["a", "b"]), ("d", []),
    ])
    assert report == {
        "queries": 4, "top1_hits": 1, "top3_hits": 2,
        "mean_reciprocal_rank": 0.375, "abstentions": 1,
    }


def test_hit_beyond_rank_three():
    report = summarize_rankings([("d", ["a", "b", "c", "d"])])
    assert report["top3_hits"] == 0
    assert report["mean_reciprocal_rank"] == 0.25


def test_empty_evaluation_rejected():
    with pytest.raises(ValueError):
        summarize_rankings([])
