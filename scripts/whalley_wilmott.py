"""Black-Scholes cost sweep with the Whalley-Wilmott band as a fourth baseline.

    uv run python scripts/whalley_wilmott.py          # full-size paths, writes results/
    uv run python scripts/whalley_wilmott.py --fast   # small paths, writes build/results-fast/

No network is trained. The paths are redrawn from the seeds of the committed
run, the constant-width band is chosen again on validation paths (the script
stops unless its target, width and test CVaR, and Leland's, match
results/headline.csv), and the risk aversion of the Whalley-Wilmott band is
chosen on the same validation paths. The networks' test CVaRs per training seed,
and their paired block errors against the band, are read from the committed
results/seeds.csv and results/paired.csv.

The network minus the Whalley-Wilmott band, for one seed, is the committed
network minus band plus the band minus Whalley-Wilmott measured here on the
same test paths. Its path error is taken as the root sum of squares of the two
paired block errors, which ignores their correlation.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import numpy as np

from hedgerow import whalley_wilmott as ww
from hedgerow.experiments import (
    PathSet,
    RunConfig,
    World,
    band_name,
    choose_bands,
    classical_deltas,
    holdout_paths,
    judge,
    score,
    validation_paths,
)
from hedgerow.hedging import leland_vol
from hedgerow.risk import cvar, paired_block_difference

ROOT = Path(__file__).resolve().parents[1]
WORLD: World = "black_scholes"


def choose_risk_aversion(
    cfg: RunConfig, cost_rate: float, val_prices: np.ndarray, targets: tuple[str, ...]
) -> dict[float, ww.Choice]:
    """Risk aversion (and centre) with the lowest validation CVaR at each level."""
    best: dict[float, ww.Choice] = {}
    for target in targets:
        for g in ww.GAMMA_GRID:
            hold = _holdings(cfg, val_prices, cost_rate, g, target)
            loss, _, _ = score(cfg, PathSet(val_prices, None), hold, cost_rate)
            for alpha in cfg.alphas:
                value = cvar(loss, alpha)
                if alpha not in best or value < best[alpha].validation_cvar:
                    best[alpha] = ww.Choice(g, value, target)
    return best


def _holdings(
    cfg: RunConfig, prices: np.ndarray, cost_rate: float, g: float, target: str
) -> np.ndarray:
    dt = cfg.maturity / cfg.n_steps
    centre = leland_vol(cfg.vol, cost_rate, dt) if target == "leland" else cfg.vol
    return ww.ww_holdings(prices, cfg.strike, cfg.maturity, cfg.vol, cost_rate, g, centre)


def _committed(
    root: Path,
) -> tuple[dict[tuple[float, float], list[float]], dict[tuple[float, float], list[float]]]:
    seeds: dict[tuple[float, float], list[float]] = {}
    with (root / "results" / "seeds.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["world"] == WORLD:
                key = (float(row["cost_rate"]), float(row["alpha"]))
                seeds.setdefault(key, []).append(float(row["network_cvar"]))
    block: dict[tuple[float, float], list[float]] = {}
    with (root / "results" / "paired.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["test_world"] == WORLD and row["built_for"] == WORLD and row["versus"] == "band":
                key = (float(row["cost_rate"]), float(row["alpha"]))
                block.setdefault(key, []).append(float(row["block_se"]))
    return seeds, block


def check_headline(root: Path, cost_rate: float, alpha: float, row: dict[str, Any]) -> None:
    """Stop unless the re-chosen band and Leland reproduce the committed headline row."""
    with (root / "results" / "headline.csv").open(encoding="utf-8") as f:
        for h in csv.DictReader(f):
            if (
                h["world"] == WORLD
                and float(h["cost_rate"]) == cost_rate
                and float(h["alpha"]) == alpha
            ):
                same = (
                    h["band_target"] == row["band_target"]
                    and float(h["band_width"]) == row["band_width"]
                    and abs(float(h["band_cvar"]) - row["band_cvar"]) < 1e-9
                    and abs(float(h["leland_cvar"]) - row["leland_cvar"]) < 1e-9
                )
                if not same:
                    raise SystemExit(
                        f"band or Leland at {cost_rate}, {alpha} does not match headline.csv"
                    )
                return
    raise SystemExit(f"no headline row for {cost_rate}, {alpha}")


def fmt(x: object) -> str:
    if isinstance(x, float):
        return f"{x:.6f}"
    return str(x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    cfg = RunConfig.fast() if args.fast else RunConfig.full()
    out = args.out or (ROOT / "build" / "results-fast" if args.fast else ROOT / "results")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    val = validation_paths(cfg, WORLD)
    test = holdout_paths(cfg, WORLD)
    seeds, block = ({}, {}) if args.fast else _committed(ROOT)
    rows = []
    for cost_rate in cfg.cost_rates:
        bands, _ = choose_bands(cfg, WORLD, cost_rate, val)
        classical = classical_deltas(cfg, WORLD, cost_rate, test, bands)
        textbook = choose_risk_aversion(cfg, cost_rate, val.prices, ("bs_delta",))
        choice = choose_risk_aversion(cfg, cost_rate, val.prices, ("bs_delta", "leland"))
        for alpha in cfg.alphas:
            t = textbook[alpha]
            hold = _holdings(cfg, test.prices, cost_rate, t.risk_aversion, t.target)
            ww_bs_loss, _, _ = score(cfg, test, hold, cost_rate)
            c = choice[alpha]
            g = c.risk_aversion
            hold = _holdings(cfg, test.prices, cost_rate, g, c.target)
            ww_loss, _, ww_turn = score(cfg, test, hold, cost_rate)
            band_loss, _, band_turn = score(cfg, test, classical[band_name(alpha)], cost_rate)
            leland_loss, _, _ = score(cfg, test, classical["leland"], cost_rate)
            _, band_minus_ww_se = paired_block_difference(band_loss, ww_loss, alpha, cfg.n_blocks)
            row: dict[str, Any] = {
                "cost_bp": round(cost_rate * 1e4),
                "alpha": alpha,
                "leland_cvar": cvar(leland_loss, alpha),
                "band_cvar": cvar(band_loss, alpha),
                "band_target": bands[alpha].target,
                "band_width": bands[alpha].width,
                "ww_bs_delta_cvar": cvar(ww_bs_loss, alpha),
                "ww_bs_delta_risk_aversion": t.risk_aversion,
                "ww_cvar": cvar(ww_loss, alpha),
                "ww_target": c.target,
                "ww_risk_aversion": g,
                "ww_validation_cvar": c.validation_cvar,
                "band_minus_ww": cvar(band_loss, alpha) - cvar(ww_loss, alpha),
                "band_minus_ww_block_se": band_minus_ww_se,
                "band_turnover": float(band_turn.mean()),
                "ww_turnover": float(ww_turn.mean()),
            }
            if not args.fast:
                check_headline(ROOT, cost_rate, alpha, row)
            key = (cost_rate, alpha)
            if key in seeds:
                net = seeds[key]
                ww_value = cvar(ww_loss, alpha)
                diffs = [n - ww_value for n in net]
                ses = [float(np.hypot(b, band_minus_ww_se)) for b in block[key]]
                mean, seed_sd, path_se, lower = judge(diffs, ses)
                row |= {
                    "network_cvar": float(np.mean(net)),
                    "network_minus_ww": mean,
                    "network_minus_ww_seed_sd": seed_sd,
                    "network_minus_ww_path_se": path_se,
                    "lower_vs_ww": "ww" if lower == "other" else lower,
                }
            rows.append(row)
        print(f"  cost {cost_rate * 1e4:.0f} bp done", flush=True)

    header = list(rows[-1].keys())
    lines = [",".join(header)] + [",".join(fmt(r.get(h, "")) for h in header) for r in rows]
    (out / "whalley_wilmott.csv").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    md = [
        "| Cost (bp) | CVaR level | Leland | Band | WW around the delta | WW, centre chosen "
        "| Centre | Risk aversion | Network | Network minus WW | Lower "
        "| Turnover, band | Turnover, WW |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
        "| ---: |",
    ]
    for r in rows:
        net_cell = f"{r['network_cvar']:.3f}" if "network_cvar" in r else ""
        noise = (
            f"{r['network_minus_ww']:+.3f} +/- "
            f"{float(np.hypot(r['network_minus_ww_seed_sd'], r['network_minus_ww_path_se'])):.3f}"
            if "network_cvar" in r
            else ""
        )
        md.append(
            f"| {r['cost_bp']} | {r['alpha']:.0%} | {r['leland_cvar']:.3f} | {r['band_cvar']:.3f} "
            f"| {r['ww_bs_delta_cvar']:.3f} | {r['ww_cvar']:.3f} | {r['ww_target']} "
            f"| {r['ww_risk_aversion']:.3g} | {net_cell} | {noise} "
            f"| {r.get('lower_vs_ww', '')} | {r['band_turnover']:.2f} | {r['ww_turnover']:.2f} |"
        )
    (out / "whalley_wilmott.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print(f"elapsed: {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
