import numpy as np
import pytest

from hedgerow import black_scholes as bs
from hedgerow import whalley_wilmott as ww
from hedgerow.experiments import band_deltas
from hedgerow.hedging import bs_deltas, hedge_pnl, payoff
from hedgerow.paths import gbm_paths

K = 100.0
T = 30 / 365
VOL = 0.2


def test_halfwidth_matches_the_formula_at_one_point() -> None:
    prices = np.array([[100.0, 101.0]])
    h = ww.ww_halfwidth(prices, K, T, VOL, 0.005, 2.0)
    g = float(bs.gamma(100.0, K, T, VOL))
    assert h[0, 0] == pytest.approx((3 * 0.005 * 100.0 * g**2 / (2 * 2.0)) ** (1 / 3))


def test_no_cost_or_infinite_risk_aversion_is_the_plain_delta() -> None:
    paths = gbm_paths(200, 30, T, VOL, 7)
    delta = bs_deltas(paths, K, T, VOL)
    for cost, g in ((0.0, 1.0), (0.005, float("inf"))):
        np.testing.assert_allclose(ww.ww_holdings(paths, K, T, VOL, cost, g), delta)


def test_constant_width_reduces_to_the_committed_band() -> None:
    paths = gbm_paths(300, 30, T, VOL, 8)
    delta = bs_deltas(paths, K, T, VOL)
    width = np.full(delta.shape, 0.1)
    np.testing.assert_array_equal(ww.band_holdings(delta, width), band_deltas(delta, 0.1))


def test_band_stays_within_width_and_cuts_turnover() -> None:
    paths = gbm_paths(2000, 30, T, VOL, 9)
    delta = bs_deltas(paths, K, T, VOL)
    hold = ww.ww_holdings(paths, K, T, VOL, 0.01, 1.0)
    width = ww.ww_halfwidth(paths, K, T, VOL, 0.01, 1.0)
    assert np.all(np.abs(hold - delta) <= width + 1e-12)
    liab = payoff(paths[:, -1], K)
    plain = hedge_pnl(paths, delta, liab, 0.0, 0.01, maturity=T)
    banded = hedge_pnl(paths, hold, liab, 0.0, 0.01, maturity=T)
    assert banded.turnover.mean() < plain.turnover.mean()
    assert banded.cost.mean() < plain.cost.mean()
    # lower risk aversion means a wider band
    wider = ww.ww_halfwidth(paths, K, T, VOL, 0.01, 0.1)
    assert np.all(wider >= width)
