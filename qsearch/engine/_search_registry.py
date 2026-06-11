"""Search-engine registry and mock implementations for hypothesis types.

Each hypothesis type can have a dedicated mock search engine that returns
results shaped for its evaluator.  The registry is populated at module level.
"""

from __future__ import annotations

from typing import Any


SEARCH_ENGINE_REGISTRY: dict[str, type] = {}
"""Maps ``hypothesis_type`` → search-engine *class* (or callable).

The Research Loop instantiates the class on demand with ``engine.run(config)``.
"""


# ── Default mock (factor type) ──────────────────────────────────


class _MockSearchEngine:
    """Deterministic stand-in for the real search engine.

    Produces 1-3 mock factors with metrics centred around common thresholds.
    Every result carries ``is_mock: True`` so downstream evaluators can
    refuse to issue a verdict based on fake data.
    """

    def run(self, config: dict) -> dict:
        import uuid
        import hashlib

        seed = int(config.get("seed", 42))
        # Deterministic variance hash: use seed + statement fingerprint
        # so different hypotheses get different "mock outcomes"
        hash_input = str(config.get("seed_templates", "")) + str(seed) + config.get("search_type", "mcts")
        h = int(hashlib.md5(hash_input.encode()).hexdigest()[:8], 16)
        
        # Variance factors: whether this run "passes" or not
        variance = (h % 100) / 100.0  # 0..0.99
        # 50% chance strong (confirmed), 25% weak (refuted), 25% marginal (inconclusive)
        if variance < 0.50:
            rank_ic = 0.035 + (h % 11) * 0.003
            ic_ir = 0.40 + (h % 7) * 0.03
            sharpe = 1.2 + (h % 5) * 0.15
        elif variance < 0.75:
            rank_ic = 0.008 + (h % 5) * 0.002
            ic_ir = 0.10 + (h % 4) * 0.03
            sharpe = 0.3 + (h % 3) * 0.15
        else:
            # Marginal — some metrics pass, some fail
            rank_ic = 0.022 + (h % 4) * 0.003
            ic_ir = 0.20 + (h % 6) * 0.03
            sharpe = 0.7 + (h % 4) * 0.15
        turnover = 0.18 + (h % 4) * 0.02

        n_factors = 2 if variance < 0.75 else 3
        factor_ids = [f"mock_{uuid.uuid4().hex[:6]}" for _ in range(n_factors)]
        return {
            "factor_ids": factor_ids,
            "best_factor_id": factor_ids[0],
            "best_metrics": {
                "rank_ic": round(rank_ic, 4),
                "ic_ir": round(ic_ir, 4),
                "sharpe": round(sharpe, 4),
                "turnover": round(turnover, 4),
                "is_mock": True,
            },
            "results": [
                {
                    "factor_id": fid,
                    "rank_ic": round(rank_ic + i * 0.0005, 4),
                    "ic_ir": round(ic_ir + i * 0.005, 4),
                    "sharpe": round(sharpe + i * 0.05, 4),
                    "turnover": round(turnover + i * 0.01, 4),
                    "is_mock": True,
                }
                for i, fid in enumerate(factor_ids)
            ],
        }


SEARCH_ENGINE_REGISTRY["factor"] = _MockSearchEngine


# ── Regime-conditioned mock ─────────────────────────────────────


class _MockRegimeSearchEngine:
    """Mock engine that returns regime-conditioned metrics.

    Each result includes a ``regime_metrics`` dict so the
    :class:`RegimeRuleEvaluator` can perform conditional-IC comparison.
    """

    def run(self, config: dict) -> dict:
        import uuid

        seed = int(config.get("seed", 42))
        base_ic = 0.025 + (seed % 7) * 0.003
        regime_gap = 0.015 + (seed % 3) * 0.005  # high - low gap

        factor_ids = [f"mock_reg_{uuid.uuid4().hex[:6]}" for _ in range(3)]
        results: list[dict[str, Any]] = []
        for i, fid in enumerate(factor_ids):
            offset = i * 0.002
            high_ic = round(base_ic + regime_gap - offset, 4)
            low_ic = round(base_ic - offset * 0.5, 4)
            results.append({
                "factor_id": fid,
                "rank_ic": round((high_ic + low_ic) / 2, 4),
                "ic_ir": round(0.28 + i * 0.02, 4),
                "sharpe": 0.9,
                "turnover": 0.18,
                "is_mock": True,
                "regime_metrics": {
                    "high_vol": {"rank_ic": high_ic, "count": 15},
                    "low_vol": {"rank_ic": low_ic, "count": 15},
                },
            })

        return {
            "factor_ids": factor_ids,
            "best_factor_id": factor_ids[0],
            "best_metrics": results[0],
            "results": results,
        }


SEARCH_ENGINE_REGISTRY["regime_rule"] = _MockRegimeSearchEngine


# ── Stub mocks (selection / meta — re-use factor mock) ─────────


class _StubSearchEngine:
    """Placeholder that delegates to the factor mock."""

    def run(self, config: dict) -> dict:
        return _MockSearchEngine().run(config)


SEARCH_ENGINE_REGISTRY["selection_rule"] = _StubSearchEngine
SEARCH_ENGINE_REGISTRY["meta_rule"] = _StubSearchEngine
