import numpy as np
import pytest

from market_microstructure.optimal_execution.parent_replay import replay


@pytest.mark.parametrize("side", [-1, 1])
def test_constant_book_isolates_commission_floor(side):
    times = np.arange(301)
    quotes = np.tile([9.99, 10.01, 100000, 100000], (len(times), 1))
    fine, coarse = [replay(times, quotes, 0, 10, 10, side, slices, 0.1) for slices in [10, 2]]
    assert fine["filled"] == coarse["filled"] == 1000
    assert fine["commission_yuan"] - coarse["commission_yuan"] == 40
    assert fine["shortfall_bp"] - coarse["shortfall_bp"] == pytest.approx(40, abs=0.1)
    assert abs(fine["zero_floor_bp"] - coarse["zero_floor_bp"]) < 0.1


@pytest.mark.parametrize("side", [-1, 1])
def test_unfilled_parent_marked_at_deadline_and_no_early_or_late_fills(side):
    times = np.array([0, 75, 300])
    quotes = np.tile([9.99, 10.01, 100000, 100000], (len(times), 1))
    result = replay(times, quotes, 0, 10, 10.10, side, 2, 0.1)
    assert result["filled"] == 0
    assert result["shortfall_bp"] == pytest.approx(side * 100)
