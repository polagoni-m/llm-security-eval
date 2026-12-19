import math

import pytest

from llmsec.stats import rate, wilson


def test_wilson_half():
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4)
    assert hi == pytest.approx(0.7634, abs=1e-4)


def test_wilson_zero_successes_has_nonzero_upper_bound():
    lo, hi = wilson(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(0.2775, abs=1e-4)


def test_wilson_all_successes_symmetric():
    lo, hi = wilson(10, 10)
    lo0, hi0 = wilson(0, 10)
    assert hi == pytest.approx(1.0)
    assert lo == pytest.approx(1 - hi0)


def test_wilson_contains_point_estimate_and_shrinks_with_n():
    for k, n in [(1, 3), (7, 20), (50, 100)]:
        lo, hi = wilson(k, n)
        assert lo <= k / n <= hi
    assert (wilson(50, 100)[1] - wilson(50, 100)[0]) < (wilson(5, 10)[1] - wilson(5, 10)[0])


def test_wilson_empty_and_invalid():
    assert wilson(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        wilson(3, 2)


def test_rate_dict_and_format():
    r = rate(3, 4)
    d = r.as_dict()
    assert d["rate"] == 0.75 and d["k"] == 3 and d["n"] == 4
    assert "75.0%" in r.fmt()
    assert math.isnan(rate(0, 0).p)
