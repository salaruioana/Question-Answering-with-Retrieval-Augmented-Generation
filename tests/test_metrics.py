import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from ragqa.analysis import categorize  # noqa: E402
from ragqa.metrics import (bootstrap_ci, exact_match_score, f1_score,  # noqa: E402
                           paired_bootstrap_pvalue, recall_at_k)
from ragqa.text import has_answer, normalize_answer  # noqa: E402


def test_normalize_answer():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert normalize_answer("an Apple, a day") == "apple day"


def test_exact_match_takes_max_over_golds():
    assert exact_match_score("Paris", ["London", "paris"]) == 1.0
    assert exact_match_score("Paris, France", ["paris"]) == 0.0


def test_f1():
    assert f1_score("paris", ["paris"]) == 1.0
    assert f1_score("the city of paris", ["paris"]) == pytest.approx(0.5)  # p=1/3, r=1
    assert f1_score("london", ["paris"]) == 0.0
    assert f1_score("", [""]) == 1.0


def test_has_answer_is_token_level():
    assert has_answer("He was born in 1977 in Ohio.", ["1977"])
    assert not has_answer("He was born in 1977 in Ohio.", ["7"])
    assert has_answer("The Capital is City 7.", ["city 7"])
    assert not has_answer("The Capital is City 71.", ["city 7"])
    assert has_answer("Café Müller opened", ["cafe müller", "café müller"])


def test_recall_at_k():
    flags = [[False, True, False], [False, False, False], [True]]
    assert recall_at_k(flags, 1) == pytest.approx(1 / 3)
    assert recall_at_k(flags, 2) == pytest.approx(2 / 3)


def test_bootstrap_ci_contains_mean():
    vals = [1, 0] * 200
    lo, hi = bootstrap_ci(vals, n_boot=500)
    assert lo < 0.5 < hi


def test_paired_bootstrap():
    a = [1] * 80 + [0] * 20
    b = [1] * 40 + [0] * 60
    assert paired_bootstrap_pvalue(a, b) < 0.05
    assert paired_bootstrap_pvalue(b, a) > 0.95


def test_categorize():
    assert categorize(1.0, True) == "correct_with_evidence"
    assert categorize(1.0, False) == "correct_without_evidence"
    assert categorize(0.0, False) == "retrieval_failure"
    assert categorize(0.0, True) == "generation_failure"
