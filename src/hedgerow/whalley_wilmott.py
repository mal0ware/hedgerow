"""The Whalley-Wilmott no-trade band, as a fourth baseline on Black-Scholes paths.

Whalley and Wilmott's asymptotic analysis of hedging under proportional costs
(small costs, exponential utility with risk aversion ``gamma``) gives a band
around the Black-Scholes delta whose half-width, in shares, is

    H = (3 * k * S * Gamma^2 / (2 * gamma)) ** (1/3)     (zero interest rate)

with ``k`` the one-way cost rate, ``S`` the spot and ``Gamma`` the option's
Black-Scholes gamma. The hedger holds still inside the band and trades to the
nearest edge outside it. Unlike the constant-width band of the main
comparison, the width grows where gamma is large (near the money, near expiry)
and shrinks elsewhere. The risk aversion is the one free number; it is chosen
on validation paths, as the band width was.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from hedgerow import black_scholes as bs
from hedgerow.hedging import time_grid

FloatArray = NDArray[np.float64]

#: risk aversions tried on validation paths; infinity is the plain delta (no band)
GAMMA_GRID: tuple[float, ...] = (*(float(g) for g in np.logspace(-3, 4, 29)), float("inf"))


def ww_halfwidth(
    prices: FloatArray,
    strike: float,
    maturity: float,
    vol: float,
    cost_rate: float,
    risk_aversion: float,
) -> FloatArray:
    """Band half-width in shares at every rebalance date, shape ``(n_paths, n_steps)``."""
    if risk_aversion <= 0:
        raise ValueError("risk_aversion must be positive")
    n_steps = prices.shape[1] - 1
    if cost_rate == 0.0 or np.isinf(risk_aversion):
        return np.zeros((prices.shape[0], n_steps))
    tau = time_grid(n_steps, maturity)[None, :]
    spot = prices[:, :-1]
    g = bs.gamma(spot, strike, tau, vol)
    return np.asarray(
        np.cbrt(3.0 * cost_rate * spot * g**2 / (2.0 * risk_aversion)), dtype=np.float64
    )


def band_holdings(target: FloatArray, halfwidth: FloatArray) -> FloatArray:
    """Hold still while within ``halfwidth`` of ``target``, else trade to the nearest edge.

    The same rule as :func:`hedgerow.experiments.band_deltas`, with a width that
    may change by path and date. The hedger starts with no shares.
    """
    if target.shape != halfwidth.shape:
        raise ValueError("target and halfwidth must have the same shape")
    out = np.empty_like(target)
    prev = np.zeros(target.shape[0])
    for k in range(target.shape[1]):
        prev = np.clip(prev, target[:, k] - halfwidth[:, k], target[:, k] + halfwidth[:, k])
        out[:, k] = prev
    return out


def ww_holdings(
    prices: FloatArray,
    strike: float,
    maturity: float,
    vol: float,
    cost_rate: float,
    risk_aversion: float,
    target_vol: float | None = None,
) -> FloatArray:
    """Holdings of the Whalley-Wilmott hedger.

    The band is centred on the Black-Scholes delta at ``target_vol`` (by default
    ``vol``, as in Whalley and Wilmott; the Leland volatility is the other
    centre tried). The width always uses the gamma at ``vol``.
    """
    n_steps = prices.shape[1] - 1
    tau = time_grid(n_steps, maturity)[None, :]
    centre = vol if target_vol is None else target_vol
    target = bs.delta(prices[:, :-1], strike, tau, centre)
    width = ww_halfwidth(prices, strike, maturity, vol, cost_rate, risk_aversion)
    return band_holdings(np.asarray(target, dtype=np.float64), width)


@dataclass(frozen=True)
class Choice:
    risk_aversion: float
    validation_cvar: float
    target: str = "bs_delta"
