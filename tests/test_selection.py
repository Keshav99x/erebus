import pytest
from erebus.selection import choose


def test_random_budget_is_reproducible_and_without_duplicates():
    ids = [str(i) for i in range(50)]
    assert choose(ids, 10, "random", 42) == choose(reversed(ids), 10, "random", 42)
    assert len(set(choose(ids, 10, "random", 42))) == 10
    with pytest.raises(ValueError):
        choose(ids, 51, "random", 42)


def test_diversity_avoids_redundant_high_uncertainty_images():
    scores = {"a": {"uncertainty": 0.9, "feature": [1, 0]},
              "b": {"uncertainty": 0.8, "feature": [1, 0]},
              "c": {"uncertainty": 0.7, "feature": [0, 1]}}
    assert choose(scores, 2, "uncertainty", 42, scores) == ["a", "b"]
    assert choose(scores, 2, "uncertainty-diversity", 42, scores) == ["a", "c"]


def test_unscored_candidates_cannot_enter_experiment():
    with pytest.raises(ValueError, match="Every candidate"):
        choose(["a", "b"], 1, "uncertainty", 42, {"a": {"uncertainty": 0.9}})
