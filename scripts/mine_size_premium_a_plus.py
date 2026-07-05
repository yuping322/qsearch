#!/usr/bin/env python3
"""Mine A-share size premium candidates with real evaluation and ranking.

This script turns the size-premium theme prompt into an executable mining
workflow:
1. Define a diverse candidate pool for the small-cap theme.
2. Evaluate every candidate with the real Evaluator.
3. Rank by a simple A+ oriented composite score.
4. Emit JSON + Markdown reports with the top 5 candidates.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, asdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qsearch.engine.evaluator import Evaluator
from qsearch.data.provider import DataProvider


@dataclass
class Candidate:
    name: str
    formula: str
    direction: str
    rationale: str
    regime: str
    failure_mode: str
    turnover_guess: str
    hold_period: str
    why_stronger: str


CANDIDATES: list[Candidate] = [
    Candidate(
        name="Industry-neutral raw size",
        formula="indneutralize(rank(-total_mv), industry)",
        direction="Long small-cap names",
        rationale="Remove industry mix and keep pure size exposure.",
        regime="Works best when breadth expands and industry rotation is noisy.",
        failure_mode="Breaks when intra-industry size dispersion collapses.",
        turnover_guess="Low to medium",
        hold_period="5-20 trading days",
        why_stronger="Cleaner than raw market-cap sorting because it strips industry bias.",
    ),
    Candidate(
        name="Size + trend confirmation",
        formula="rank(zscore(-total_mv) + zscore(ts_mean(returns, 20)))",
        direction="Long",
        rationale="Small caps with positive medium-term drift are less likely to be junk traps.",
        regime="Late-cycle recoveries and selective risk-on markets.",
        failure_mode="Mean reversion can dominate in choppy tape.",
        turnover_guess="Low",
        hold_period="10-20 trading days",
        why_stronger="Adds trend confirmation instead of betting on pure cheapness.",
    ),
    Candidate(
        name="Size + trend + low vol",
        formula="rank(zscore(-total_mv) + zscore(ts_mean(returns, 20)) + zscore(-ts_std(returns, 20)))",
        direction="Long",
        rationale="Small caps with improving trend and manageable volatility are the most tradable repair names.",
        regime="Stable or improving macro conditions.",
        failure_mode="Very sharp speculative reversals can undercut low-vol tilt.",
        turnover_guess="Low",
        hold_period="10-20 trading days",
        why_stronger="Adds both confirmation and risk control to pure size.",
    ),
    Candidate(
        name="Size + momentum acceleration",
        formula="rank(zscore(-total_mv) + zscore(ts_delta(ts_mean(returns, 20), 5)))",
        direction="Long",
        rationale="A small-cap winner that is accelerating tends to keep re-rating.",
        regime="Earnings recovery phases and trend-following markets.",
        failure_mode="False accelerations in range-bound markets.",
        turnover_guess="Medium",
        hold_period="10-30 trading days",
        why_stronger="Captures repair and acceleration, not just one-time momentum.",
    ),
    Candidate(
        name="Size + turnover surge",
        formula="rank(zscore(-total_mv) + zscore(ts_mean(turnover_rate_f, 5)))",
        direction="Long",
        rationale="Small caps re-rate when they start trading again.",
        regime="Liquidity recovery and attention rebalance.",
        failure_mode="High turnover can also reflect churn, not real demand.",
        turnover_guess="Low",
        hold_period="5-15 trading days",
        why_stronger="Adds activation/attention instead of dormancy.",
    ),
    Candidate(
        name="Size + low vol repair",
        formula="rank(zscore(-total_mv) + zscore(-ts_std(returns, 20)))",
        direction="Long",
        rationale="Small caps with controlled volatility are more likely to be tradable alpha.",
        regime="Risk-aware risk-on or post-drawdown repair.",
        failure_mode="In strong speculative rallies low vol can lag.",
        turnover_guess="Low",
        hold_period="10-20 trading days",
        why_stronger="Avoids the noisiest part of the small-cap tail.",
    ),
    Candidate(
        name="Size + price repair",
        formula="rank(zscore(-total_mv) + zscore(ts_rank(close / vwap, 20)))",
        direction="Long",
        rationale="Small caps that reclaim VWAP are often early repair candidates.",
        regime="Rebound / mean-reversion phases.",
        failure_mode="Can become short-term momentum and raise turnover.",
        turnover_guess="Medium",
        hold_period="5-15 trading days",
        why_stronger="Requires price repair on top of size.",
    ),
    Candidate(
        name="Industry-relative smallest",
        formula="rank(indneutralize(-total_mv, industry))",
        direction="Long",
        rationale="Pick the relatively smallest names within each industry bucket.",
        regime="Sector-rotational markets.",
        failure_mode="If an industry’s small caps are structurally weak, it can just pick the worst names.",
        turnover_guess="Low",
        hold_period="5-20 trading days",
        why_stronger="Controls sector composition more directly than raw small-cap exposure.",
    ),
    Candidate(
        name="Size + low vol + price repair",
        formula="rank(zscore(-total_mv) + zscore(-ts_std(returns, 20)) + zscore(ts_rank(close / vwap, 20)))",
        direction="Long",
        rationale="Looks for small, calm, and repaired names.",
        regime="Risk-controlled accumulation phases.",
        failure_mode="Can be too conservative in sharp bull runs.",
        turnover_guess="Low",
        hold_period="10-30 trading days",
        why_stronger="Combines structure, risk control, and repair.",
    ),
    Candidate(
        name="Size + price-volume divergence + low vol",
        formula="rank(0.30*zscore(-total_mv) + 0.50*zscore(negate(ts_corr(close, volume, 20))) + 0.20*zscore(-ts_std(returns, 20)))",
        direction="Long",
        rationale="Small-cap names with price-volume divergence and controlled volatility tend to repair better.",
        regime="Risk-aware risk-on or post-drawdown repair.",
        failure_mode="Can miss fast momentum bursts when flow dominates.",
        turnover_guess="Low",
        hold_period="5-15 trading days",
        why_stronger="Keeps the strong divergence leg but adds size and volatility discipline.",
    ),
    Candidate(
        name="Size + weighted divergence blend",
        formula="rank(0.35*zscore(-total_mv) + 0.65*zscore(negate(ts_corr(close, volume, 20))))",
        direction="Long",
        rationale="A light size bias on top of a proven price-volume divergence core.",
        regime="Balanced repair and trend reversion regimes.",
        failure_mode="Pure momentum blow-offs can overpower the divergence signal.",
        turnover_guess="Low",
        hold_period="5-15 trading days",
        why_stronger="Adds size as a non-dominant overlay instead of overpowering the core edge.",
    ),
    Candidate(
        name="Size + trend + volume confirmation",
        formula="rank(zscore(-total_mv) + zscore(ts_mean(returns, 20)) + zscore(ts_mean(volume, 5) / ts_mean(volume, 20)))",
        direction="Long",
        rationale="Small caps with trend and rising participation deserve a higher rerating.",
        regime="Selective risk-on markets.",
        failure_mode="Participation can be noisy in event-driven spikes.",
        turnover_guess="Low to medium",
        hold_period="10-20 trading days",
        why_stronger="Uses confirmation from both price and volume.",
    ),
    Candidate(
        name="Size + trend persistence",
        formula="rank(zscore(-total_mv) + zscore(ts_mean(returns, 20)) + zscore(ts_mean(returns, 60)))",
        direction="Long",
        rationale="Small caps with both medium and longer trend persistence are more robust.",
        regime="Trend-following regimes.",
        failure_mode="Lagging in regime shifts or sharp reversals.",
        turnover_guess="Low",
        hold_period="10-30 trading days",
        why_stronger="Looks at persistence instead of a single horizon.",
    ),
]


def score_candidate(metrics: dict) -> float:
    rank_ic = abs(float(metrics.get("rank_ic", 0.0) or 0.0))
    sharpe = float(metrics.get("sharpe", 0.0) or 0.0)
    turnover = float(metrics.get("turnover", 0.0) or 0.0)
    turnover_bonus = max(0.0, 1.0 - abs(turnover - 0.25) / 0.25)
    return rank_ic * 100.0 + sharpe * 8.0 + turnover_bonus * 5.0


def format_report(rows: list[dict]) -> str:
    lines = ["# Small-Cap A+ Mining Report", ""]
    lines.append("## Top 5")
    for idx, row in enumerate(rows[:5], 1):
        lines.append(
            f"{idx}. **{row['name']}** | score={row['score']:.2f} | "
            f"rank_ic={row['rank_ic']:.4f} | sharpe={row['sharpe']:.2f} | "
            f"turnover={row['turnover']:.3f}"
        )
        lines.append(f"   - formula: `{row['formula']}`")
        lines.append(f"   - rationale: {row['rationale']}")
        lines.append(f"   - failure: {row['failure_mode']}")
    lines.append("")
    lines.append("## Full Results")
    for row in rows:
        lines.append(f"### {row['name']}")
        lines.append(f"- formula: `{row['formula']}`")
        lines.append(f"- direction: {row['direction']}")
        lines.append(f"- score: {row['score']:.2f}")
        lines.append(f"- rank_ic: {row['rank_ic']:.4f}")
        lines.append(f"- sharpe: {row['sharpe']:.2f}")
        lines.append(f"- turnover: {row['turnover']:.3f}")
        lines.append(f"- regime: {row['regime']}")
        lines.append(f"- failure_mode: {row['failure_mode']}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine size premium candidates")
    parser.add_argument("--universe", default="csi1000")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default=date.today().isoformat())
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--output-dir", default="output/size_premium_mining")
    args = parser.parse_args()

    provider = DataProvider()
    evaluator = Evaluator(
        data_provider=provider,
        universe=args.universe,
        start_date=args.start,
        end_date=args.end,
        horizon=args.horizon,
    )

    results = []
    for cand in CANDIDATES:
        entry = evaluator.evaluate(cand.formula, stock_pool=args.universe, horizon=args.horizon)
        metrics = entry.metrics or {}
        row = {
            **asdict(cand),
            "rank_ic": float(metrics.get("rank_ic", 0.0) or 0.0),
            "ic_mean": float(metrics.get("ic_mean", 0.0) or 0.0),
            "sharpe": float(metrics.get("sharpe", 0.0) or 0.0),
            "turnover": float(metrics.get("turnover", 0.0) or 0.0),
            "ic_ir": float(metrics.get("ic_ir", 0.0) or 0.0),
            "score": 0.0,
        }
        row["score"] = score_candidate(row)
        results.append(row)

    results.sort(key=lambda r: r["score"], reverse=True)

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "size_candidates.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (outdir / "size_candidates.md").write_text(
        format_report(results),
        encoding="utf-8",
    )
    print(json.dumps({"top5": results[:5]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
