"""Pipeline-level configs — PipelineConfig + MCTS/GA/Smart/LLM/Gate/Data sub-configs."""
from __future__ import annotations
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta

from qsearch.core.thresholds import L0_IC_MIN, L0_IR_MIN, OOS_IC_IR_MIN


@dataclass
class PipelineMCTSConfig:
    target_iters: int = 100000
    max_hours: float = 24
    budget: int = 10
    max_iter_per_search: int = 100
    enable_diff_optimize: bool = False
    diff_iters: int = 2000
    diff_harden_iters: int = 1500
    parallel: bool = True
    workers: int = 4


@dataclass
class GAConfig:
    population_size: int = 200
    n_generations: int = 30
    n_seeds_from_zoo: int = 20
    ic_threshold: float = L0_IC_MIN
    ic_ir_threshold: float = L0_IR_MIN


@dataclass
class SmartConfig:
    n_themes: int = 3
    mcts_probe_iters: int = 2000
    mcts_deep_iters: int = 4000
    mcts_max_rounds: int = 3
    diff_iters: int = 1000
    diff_harden: int = 500
    ga_population: int = 150
    ga_generations: int = 15
    theme_file: str = ""
    skip_diff: bool = False
    skip_ga: bool = False
    skip_gate: bool = False
    skip_mcts: bool = False
    enable_mcts: bool = False
    strict_validation_gate: bool = True
    probe_empty_skip_deep: bool = True
    # P0.4: when True, raise from P6 if any critical phase (P3 MCTS /
    # P4 GA) failed. Default True (flipped 2026-06-05) so degraded
    # pipelines no longer silently produce KB writeback.
    strict_phase_health: bool = True
    resume: str = ""
    no_kb_writeback: bool = False
    # KB dir — set automatically per --db to isolate concurrent runs
    diff_n_per_theme: int = 2
    diff_n_cross: int = 3
    research_seeds: bool = True
    research_seeds_mcts_iters: int = 50
    p5_skip_mcts_outputs: bool = False
    diff_n_new_family: int = 2
    diff_max_targets: int = 12
    mcts_l0_exhausted_rate: float = 0.03
    ga_skip_yield_threshold: float = 0.01
    # P3.5 LLM Agent control
    skip_llm_agent: bool = False
    llm_agent_top_k: int = 8
    llm_agent_variants_per_expr: int = 3
    # GA SignFlip threshold (negative median IC auto-flip)
    ga_sign_flip_threshold: float = -0.003


@dataclass
class LLMConfig:
    primary_type: str = "deepseek"
    secondary_type: str = ""
    concurrent: int = 5
    enable_cross_review: bool = False


@dataclass
class LLMAgentConfig:
    n_rounds: int = 10
    n_per_round: int = 20
    enable_crossover: bool = True
    enable_mutation: bool = True


@dataclass
class GateConfig:
    ic_threshold: float = L0_IC_MIN
    ir_threshold: float = L0_IR_MIN
    level_2_enable: bool = True
    level_0_ic_half_life: float = 15.0
    evaluation_profile: str = "default"

@dataclass
class DataConfig:
    stock_pools: list[str] = field(default_factory=lambda: ["csi500", "csi1000", "small_scale", "csi2000", "sz50"])
    start_date: str = field(
        default_factory=lambda: (datetime.now() - timedelta(days=365*3)).strftime("%Y-%m-%d")
    )
    end_date: str = field(
        default_factory=lambda: datetime.now().strftime("%Y-%m-%d")
    )
    lookback_years: int = 3
    horizon: int = 5
    # R12-3: opt-in to include concept/industry pools in the cross-pool cycle.
    # Default False — production runs only use the base stock_pools.
    # R12 limits: max_concept_pools=5 / max_industry_pools=5 to prevent explosion.
    include_concept_pools: bool = False
    include_industry_pools: bool = False
    max_concept_pools: int = 5
    max_industry_pools: int = 5


# P1.6 (2026-06-05): empirically highest-A-grade-rate config.
# Source: data/alpha_zoo.db SQL aggregation 2026-06-05.
# A-grade defined as |rank_ic|>=0.03 AND |ic_ir|>=0.3.
HIGH_YIELD_POOLS = ("csi2000", "csi1000")
HIGH_YIELD_HORIZONS = (60, 40, 20)


@dataclass
class HighYieldConfig:
    """高 A-grade 率配置预设。CLI 用 --high-yield 启用。

    数据依据 (data/alpha_zoo.db, 2026-06-05 查询):
      - csi2000: 40.3% A-grade (29/72)
      - csi1000: 17.2% (79/459)
      - csi500:  16.5% (69/417)
      - hs300:    9.7% (47/483)
      - horizon=60: 36.4% (64/176), avg|IC|=0.1095
      - horizon=40: 18.2% (20/110)
      - horizon=20: 10.0% (39/390)
      - horizon=5:  15.6% (104/666)

    建议用法: 跑两次（horizon=60 + horizon=40），结果合并入库。
    单次 run 因 DataConfig.horizon 仍是单值,只能选一个 horizon。
    """
    enabled: bool = False
    stock_pools: tuple[str, ...] = HIGH_YIELD_POOLS
    horizons: tuple[int, ...] = HIGH_YIELD_HORIZONS


@dataclass
class PipelineConfig:
    """Global configuration for the unified pipeline run."""

    # Mode
    mode: str = "all"

    # Persistence
    db_path: str = "alpha_zoo.db"
    output_json: str = "candidates.json"

    # LLM
    llm_type: str = "deepseek"
    llm_concurrent: int = 5
    secondary_llm_type: str = ""
    enable_cross_review: bool = False

    # Stage 1: MCTS + DiffSearch
    mcts_target_iters: int = 100000
    mcts_max_hours: float = 8
    mcts_budget: int = 10
    mcts_max_iter_per_search: int = 100
    mcts_enable_diff_optimize: bool = False
    mcts_diff_iters: int = 2000
    mcts_diff_harden_iters: int = 1500
    mcts_parallel: bool = True
    mcts_workers: int = 4

    # Stage 2: GA
    ga_population_size: int = 200
    ga_n_generations: int = 30
    ga_n_seeds_from_zoo: int = 20
    ga_ic_threshold: float = L0_IC_MIN
    ga_ic_ir_threshold: float = L0_IR_MIN
    ga_ic_half_life: float = 15.0
    ga_sign_flip_threshold: float = -0.003
    # Stage 3: LLM Agent
    llm_n_rounds: int = 10
    llm_n_per_round: int = 20
    llm_enable_crossover: bool = True
    llm_enable_mutation: bool = True

    # Gate & Export
    level_0_ic_threshold: float = L0_IC_MIN
    level_0_ir_threshold: float = L0_IR_MIN
    level_2_enable: bool = True
    level_0_ic_half_life: float = 15.0
    evaluation_profile: str = "default"
    # Data
    stock_pools: list[str] = field(
        default_factory=lambda: ["csi500", "hs300"]
    )
    # BUG-R2-11 (2026-06-06): end_date default was an empty string,
    # which broke date parsing in tests and silently disabled
    # end-window clamping in callers that pre-validate via
    # ``strptime``. Use a factory that resolves to today's date —
    # matches ``effective_end_date()`` fallback semantics so a
    # freshly-built PipelineConfig is always date-parseable.
    start_date: str = field(
        default_factory=lambda: (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")
    )
    end_date: str = field(
        default_factory=lambda: datetime.now().strftime("%Y-%m-%d")
    )
    lookback_years: int = 3
    horizon: int = 5

    pool_weights: dict[str, float] = field(default_factory=lambda: {
        "csi500": 2.0,
        "csi1000": 2.0,
        "csi2000": 2.0,
        "hs300": 2.0,
        "sz50": 0.5,
        "small_scale": 0.5,
    })

    # Seed auto-discovery
    max_seeds: int = 20

    # Smart Pipeline params
    smart_n_themes: int = 3
    smart_mcts_probe_iters: int = 200
    smart_mcts_deep_iters: int = 500
    smart_mcts_max_rounds: int = 2
    probe_effectiveness_threshold: float = 0.005  # lenient L0 floor for MCTS probe phase (was: only on SearchConfig)
    smart_diff_iters: int = 600
    smart_diff_harden: int = 400
    smart_ga_population: int = 150
    smart_ga_generations: int = 15
    smart_ga_skip_yield_threshold: float = 0.01
    smart_theme_file: str = ""
    smart_skip_diff: bool = True  # default off (portable). Pass --diff to enable.
    smart_skip_ga: bool = False
    smart_skip_gate: bool = False
    smart_skip_llm_agent: bool = False
    smart_llm_agent_top_k: int = 8
    smart_llm_agent_variants_per_expr: int = 3
    smart_skip_mcts: bool = False
    smart_enable_mcts: bool = False
    smart_strict_validation_gate: bool = True
    smart_probe_empty_skip_deep: bool = True
    smart_dedup_sim_threshold: float = 0.7
    smart_mcts_zero_yield_abort_threshold: int = 2
    smart_mcts_l0_exhausted_rate: float = 0.03
    # P0.4: when True, raise RuntimeError from P6 if any critical upstream
    # phase (P3 MCTS / P4 GA) failed. When False, KB writeback
    # is blocked with a loud ERROR log but the pipeline returns normally.
    # Default flipped to True (2026-06-05) so degraded pipelines no longer
    # silently produce KB writeback. CLI flag --no-smart-strict-phase-health
    # opts out (CLI default = None to detect "not passed" and use this).
    smart_strict_phase_health: bool = True
    smart_p5_skip_mcts_outputs: bool = True
    smart_gate_ir_threshold: float = 0.05  # smart-pipeline gate IR floor; no exact SSOT match in thresholds.py
    smart_gate_dedup_ref_ic: float = 0.02
    smart_gate_placebo_shuffles: int = 30
    smart_gate_oos_ir_min: float = OOS_IC_IR_MIN
    smart_min_factors: int = 50
    smart_resume: str = ""
    
    # ResearchSeedGenerator: run hypothesis-driven research before P3 MCTS
    # to produce empirically-validated seed formulas
    smart_research_seeds: bool = True
    smart_research_seeds_mcts_iters: int = 50  # 50 iters per theme for meaningful validation

    # Q3 (v3 cross-pool): 开启后, P6 在 LLM gate 之前对 top-20 因子跑
    # 13 池跨池验证, 写回 cross_pool_4 列. 默认 off (拖慢 P6 约 4-8 min).
    smart_run_wq_v3_cross_pool: bool = False

    # ── Methodology overrides (0/empty = auto from taxonomy) ──
    methodology_evidence_level: int = 0   # 0=auto, 1-5=override
    methodology_category: str = ""        # ""=auto, else override factor category
    methodology_pool_allocation: str = "" # ""=auto, else override allocation method

    # Multi-round loop: number of P0→P6 cycles (default 1 = single pass)
    smart_max_rounds: int = 1

    no_kb_writeback: bool = False
    # KB dir — per-DB isolation, auto-set from --db
    kb_dir: str = ""

    # Checkpoint dir — per-DB isolation, auto-set from --db
    checkpoint_dir: str = "checkpoints"

    # Smart pipeline: DiffSearch target selection
    smart_diff_n_per_theme: int = 2
    smart_diff_n_cross: int = 3
    smart_diff_n_new_family: int = 2
    smart_diff_max_targets: int = 12

    # Research Loop (Agent 2)
    research_hypothesis: str = ""
    research_hypothesis_type: str = "factor"
    research_type_config: str = "{}"
    research_interactive: bool = False
    research_resume: str = ""
    research_iterations: int = 20
    research_ic_threshold: float | None = None
    research_ir_threshold: float | None = None
    research_use_smart_pipeline: bool = False
    research_max_next_hypotheses: int = 5
    research_pool: str = "small_scale"

    # Seed formulas for MCTS
    # ── R13 P0-B + P1-A + P2-B: 新增 8 条种子 ──
    #   5 条基本面 (估值/盈利): rank(pe) - rank(roe), indneutralize(rank(pb), industry),
    #                          rank(eps) * rank(returns), rank(revenue_yoy), rank(roe - ts_mean(roe, 4))
    #   3 条资金流 (北向/杠杆): sign(north_net_inflow) * rank(returns),
    #                          rank(north_avg_inflow_5d) - rank(turnover_rate),
    #                          rank(margin_balance / volume)
    seed_formulas: list[str] = field(default_factory=lambda: [
        # ── 量价 (R12 之前 16 条) ──
        "rank(close / open - 1)",
        "rank(ts_corr(close, volume, 10))",
        "rank(close - vwap)",
        "ts_delta(close, 5) / close",
        "rank(volume) - rank(ts_mean(volume, 20))",
        "indneutralize(rank(close/ts_mean(close,20)-1), industry)",
        "rank(ts_delta(close,60)/ts_std(close,60))",
        "rank(ts_corr(close,volume,40))",
        "rank(zscore(returns) - zscore(volume))",
        "rank(ts_corr(ts_mean(volume,10), ts_std(returns,10), 10))",
        "rank(ts_delta(ts_std(returns, 20), 20)) * rank(ts_mean(volume, 20))",
        "rank(ts_corr(returns, ts_delta(close, 10), 10))",
        "rank(ts_mean(close, 20) / ts_mean(close, 60) - 1)",
        "rank(-ts_delta(close, 5) / ts_std(returns, 5))",
        "indneutralize(rank(zscore(close) - zscore(vwap)), industry)",
        "rank(ts_std(returns, 20)) * rank(ts_mean(volume, 10))",
        # ── R13 P0-B: 基本面种子 (5 条) ──
        "rank(pe_ttm) - rank(roe)",                                # 估值 vs 盈利 (低估值+高 ROE)
        "indneutralize(rank(pb_lf), industry)",                    # 行业中性估值
        "rank(eps_ttm) * rank(returns)",                           # 基本面盈利 × 动量
        "rank(revenue_yoy)",                                       # 营收同比 (高增长)
        "rank(roe - ts_mean(roe, 4))",                             # 盈利改善 (本期 ROE 超越 4 期均值)
        # ── R13 P1-A: 资金流种子 (3 条) ──
        "sign(north_net_inflow) * rank(returns)",                  # 北向+动量协同
        "rank(north_avg_inflow_5d) - rank(turnover_rate)",         # 北向 5 日均 vs 换手率
        "rank(margin_balance / volume)",                           # 杠杆水平 (融资余额 / 成交量)
    ])

    def effective_start_date(self) -> str:
        """Return the effective start date. Defaults to 3 years ago from the END date."""
        if self.start_date:
            return self.start_date
        end = self.effective_end_date()
        end_dt = datetime.strptime(end, "%Y-%m-%d")
        return (end_dt - timedelta(days=365 * self.lookback_years)).strftime("%Y-%m-%d")

    def effective_end_date(self) -> str:
        """Return the effective end date. Defaults to today."""
        if self.end_date:
            return self.end_date
        return datetime.now().strftime("%Y-%m-%d")

    @classmethod
    def from_groups(
        cls,
        mode: str = "all",
        db_path: str = "alpha_zoo.db",
        output_json: str = "results/candidates.json",
        stock_pools: list[str] | None = None,
        start_date: str = "",
        end_date: str = "",
        lookback_years: int = 3,
        horizon: int = 5,
        max_seeds: int = 20,
        mcts: "PipelineMCTSConfig | None" = None,
        ga: "GAConfig | None" = None,
        llm_agent: "LLMAgentConfig | None" = None,
        smart: "SmartConfig | None" = None,
        llm: "LLMConfig | None" = None,
        gate: "GateConfig | None" = None,
        data: "DataConfig | None" = None,
    ) -> "PipelineConfig":
        cfg = cls()
        cfg.mode = mode
        cfg.db_path = db_path
        cfg.output_json = output_json
        if stock_pools is not None:
            cfg.stock_pools = stock_pools
        cfg.start_date = start_date
        cfg.end_date = end_date
        cfg.lookback_years = lookback_years
        cfg.horizon = horizon
        cfg.max_seeds = max_seeds

        if mcts is not None:
            cfg.mcts_target_iters = mcts.target_iters
            cfg.mcts_max_hours = mcts.max_hours
            cfg.mcts_budget = mcts.budget
            cfg.mcts_max_iter_per_search = mcts.max_iter_per_search
            cfg.mcts_enable_diff_optimize = mcts.enable_diff_optimize
            cfg.mcts_diff_iters = mcts.diff_iters
            cfg.mcts_diff_harden_iters = mcts.diff_harden_iters
            cfg.mcts_parallel = mcts.parallel
            cfg.mcts_workers = mcts.workers

        if ga is not None:
            cfg.ga_population_size = ga.population_size
            cfg.ga_n_generations = ga.n_generations
            cfg.ga_n_seeds_from_zoo = ga.n_seeds_from_zoo
            cfg.ga_ic_threshold = ga.ic_threshold
            cfg.ga_ic_ir_threshold = ga.ic_ir_threshold

        if smart is not None:
            for fld in fields(smart):
                val = getattr(smart, fld.name)
                if val is None:
                    continue
                pc_name = f"smart_{fld.name}"
                if hasattr(cfg, pc_name):
                    setattr(cfg, pc_name, val)
            # Map ga_sign_flip_threshold (shared field)
            _sgt = getattr(smart, 'ga_sign_flip_threshold', None)
            if _sgt is not None and hasattr(cfg, 'ga_sign_flip_threshold'):
                cfg.ga_sign_flip_threshold = _sgt
            # Map P3.5 LLM Agent fields
            for _fld in ('skip_llm_agent', 'llm_agent_top_k', 'llm_agent_variants_per_expr'):
                _val = getattr(smart, _fld, None)
                if _val is not None:
                    cfg_name = f'smart_{_fld}'
                    if hasattr(cfg, cfg_name):
                        setattr(cfg, cfg_name, _val)
            # no_kb_writeback: naming exception (no smart_ prefix in PipelineConfig)
            if smart.no_kb_writeback:
                cfg.no_kb_writeback = True


        if llm_agent is not None:
            cfg.llm_n_rounds = llm_agent.n_rounds
            cfg.llm_n_per_round = llm_agent.n_per_round
            cfg.llm_enable_crossover = llm_agent.enable_crossover
            cfg.llm_enable_mutation = llm_agent.enable_mutation

        if llm is not None:
            cfg.llm_type = llm.primary_type
            cfg.llm_concurrent = llm.concurrent
            cfg.secondary_llm_type = llm.secondary_type
            cfg.enable_cross_review = llm.enable_cross_review

        if gate is not None:
            cfg.level_0_ic_threshold = gate.ic_threshold
            cfg.level_0_ir_threshold = gate.ir_threshold
            cfg.level_2_enable = gate.level_2_enable

        if data is not None:
            cfg.stock_pools = list(data.stock_pools)
            cfg.start_date = data.start_date
            cfg.end_date = data.end_date
            cfg.lookback_years = data.lookback_years
            cfg.horizon = data.horizon

        return cfg


# ─────────────────────────────────────────────────────────────
# Preset overrides — used by runner.py --mode mock / --minimal
# (moved from runner.py; avoids hardcoding mode-specific values
#  in pipeline code.)
# ─────────────────────────────────────────────────────────────

# Mock mode: 纯冒烟测试，不调 LLM，不产真因子
MOCK_OVERRIDES: dict[str, object] = {
    "llm_type": "mock",
    "smart_n_themes": 1,
    "smart_mcts_probe_iters": 2,
    "smart_mcts_deep_iters": 1,
    "smart_mcts_max_rounds": 1,
    "smart_diff_iters": 2,
    "smart_diff_harden": 1,
    "smart_ga_population": 10,
    "smart_ga_generations": 2,
    "ga_population_size": 10,
    "ga_n_generations": 2,
    # 8: v23 从 MCTS 更多种子输入 GA
    "ga_n_seeds_from_zoo": 8,
    "ga_ic_threshold": 0.0,          # mock 无真实 IC，不收窄
    "ga_ic_ir_threshold": 0.0,
    "smart_research_seeds": False,
    "level_0_ic_threshold": 0.0,
    "level_0_ir_threshold": 0.0,
    "stock_pools": ["csi500"],        # 单池，快速验证
    "smart_diff_max_targets": 2,
    "smart_skip_mcts": False,
    "smart_skip_diff": True,          # mock 跳过 DiffSearch
    "mcts_parallel": False,
    "mcts_workers": 1,
    "smart_skip_gate": False,
    "smart_gate_oos_ir_min": 0.03,
    "smart_min_factors": 3,
}

# Minimal Smart 模式 v5: ~10min 批量产出 C 级因子
# 设计原则:
#   1. 全 phase 开启 — 代码路径与 full pipeline 一致，暴露所有瓶颈和 bug
#   2. 目标: 最大化因子产出数量 (C 级入库), 非 full pipeline 的 A 级质量
#   3. 基于 v1~v19 全部 19 轮实验 (2026-06-05) 确认的核心发现:
#      a) MCTS(广度) 因子质量优于 GA(深度): MCTS avgIC=+0.002, GA=-0.024
#         → MCTS 是主力, GA 只需适度深度
#      b) GA 边际收益递减: bootstrap 50×5=250次产20因子, P4 GA 50×15=750次仅+12
#         → GA pop=30, gen=10 足够
#      c) DiffSearch 19 轮实验 0 因子产出 → 算子兼容 + 搜索器失效
#         → 最低配置做代码路径覆盖, 待引擎修复
#      d) skip_gate=True 节省 ~8min, 对因子质量影响有限
#      e) GA 系统性负 IC → 需在引擎层加 sign-flip 修复, 此处只是参数调优
#   4. 参数间协同 (逐一审查):
#      a) GA IC/IR → Gate L0 IC/IR: ga_ic(0.003) ≤ gate_l0_ic(0.003) ✓
#                         ga_ir(0.01) ≤ gate_l0_ir(0.01) ✓
#      b) exhausted_rate(0.5) + abort_threshold(2): 宽松以免过早终止 ✓
#      c) dedup_sim(0.6): 宽松去重 → 更多因子 ✓
#      d) ga_skip_yield(0.002) < ga_ic(0.003): 防 GA 误跳过 ✓
MINIMAL_SMART_OVERRIDES: dict[str, object] = {
    # ═══════════════════════════════════════════════════════════════════
    # 基础开关 — 全开以覆盖全部代码路径
    "stock_pools": ["csi500"],
    "smart_research_seeds": True,
    "smart_skip_mcts": False,
    "smart_skip_diff": True,
    "smart_skip_ga": False,
    "smart_skip_gate": True,         # 跳过 P6 Gate, 节省 ~7-8min (实证: 对质量影响有限)

    # ── 执行: 单 worker 顺序执行 (防 OOM) ──
    "mcts_parallel": False,
    "mcts_workers": 1,
    "mcts_budget": 10,

    # ── Theme & 轮次: 单 theme 单 pass, 减少 LLM 调用 ──
    "smart_n_themes": 1,
    "smart_max_rounds": 1,

    # ── MCTS (P3): 广度探索 — 19 轮实证为 pipeline 质量最优源 ──
    # MCTS avgIC=+0.002 (正偏), GA avgIC=-0.024 (负偏)
    # round_size = min(200, max(5, probe//2, deep//2)) = 5
    # probe=10/5=2 轮 × 5 iters = 10 iters, deep=6/5=1 轮 × 5 iters = 6 iters
    # → ~16 total iters/主题, 配合 max_rounds=2 让 deep 阶段实际运行
    # (max_rounds<2 会在 smart_pipeline.py:3288 跳过 deep)
    # 每 iter ~30-45s → MCTS 总 ~8-12min/主题
    # 18: v23 sign-flip fix + MCTS 主力, 需更多探针迭代
    "smart_mcts_probe_iters": 18,     # 探针: 广撒网找有效算子族 (v22=5 翻倍)
    # 12: v23 deep 翻倍, 在已发现族内深挖
    "smart_mcts_deep_iters": 12,       # 深度: 在已发现族内深挖稳健因子 (v22=3 翻倍)
    "smart_mcts_max_rounds": 2,       # 双轮 — v22=1 时 deep 阶段被跳过
    "smart_mcts_l0_exhausted_rate": 0.5,          # 50% L0 族耗尽才停
    "smart_mcts_zero_yield_abort_threshold": 2,   # 2 个 theme 连续 0 产出才 abort

    # ── Research Seeds (P2.5): 12 次评估 (~1min) 做主题种子验证 ──
    # 25: v23 更多种子评估, 提高种子质量
    "smart_research_seeds_mcts_iters": 25,

    # ── GA (P4): 适度深度 — 过大则边际收益骤降 ──
    # 实证: v19 GA=50×15 比 v18 GA=35×12 只多了 9 个因子
    # 但 v19 总运行时间 ~22min (其中 ~15min 在 P5/P7 空转)
    # Bootstrap: pop=min(50,30)=30, gen=min(5,10)=5 → 150 evals
    # P4 GA: pop=30, gen=10 → 300 evals
    # 总 ~450 evals, 约 3-4min
    "smart_ga_population": 25,            # v21 gen 8 早停
    "smart_ga_generations": 10,
    "ga_population_size": 25,
    "ga_n_generations": 10,
    # 8: v23 从 MCTS 更多种子输入 GA
    "ga_n_seeds_from_zoo": 8,         # 从 F_zoo 取 top5 种子

    # ── DiffSearch (P5): 三 BUG 已修复 (2026-06-05/06) ──
    #   1) _is_diff_compatible 改用 VAR_NAMES SSOT (含 turnover_rate)
    #   2) search_from_seed 的 valid 标志经 verify_formula 双层校验
    #   3) rank/ts_mean/ts_std 等算子采用 surrogate gradient + FD 兜底
    # 回归测试: tests/test_p15_diff_compatible_var_allowlist.py
    # 30: v23 DiffSearch 迭代提升
    "smart_diff_iters": 30,
    "smart_diff_harden": 2,
    "smart_diff_max_targets": 3,          # 修复后回升: 2 per-theme + 1 cross (new_family 仅记账)
    "smart_diff_n_per_theme": 2,          # 1→2 恢复 per-theme 多候选（phase 0 cap）
    "smart_diff_n_cross": 1,              # 修复后回升: cross-pool 现已可工作
    "smart_diff_n_new_family": 1,
    "smart_p5_skip_mcts_outputs": False,

    # ── C 级阈值: 宽松以最大化因子产出量 ──
    # 阈值链: ga_ic(0.003) ≤ gate_l0_ic(0.003) ✓
    #         ga_ir(0.01) ≤ gate_l0_ir(0.01) ✓
    "ga_ic_threshold": 0.003,
    "ga_ic_ir_threshold": 0.01,
    "level_0_ic_threshold": 0.003,
    "level_0_ir_threshold": 0.01,

    # ── 门控参数 (P6 SKIP 后保持一致性) ──
    "smart_gate_ir_threshold": 0.008,
    "smart_gate_oos_ir_min": 0.0,
    "smart_gate_dedup_ref_ic": 0.002,
    "smart_dedup_sim_threshold": 0.6,
    "smart_min_factors": 2,
    "smart_gate_placebo_shuffles": 5,

    # ── GA 跳过阈值: yield<0.002 则跳过 GA (防浪费) ──
    "smart_ga_skip_yield_threshold": 0.002,

    # ── LLM Agent (当前仅 P1 主题 + P6a 打分, 无因子生成) ──
    # 未来: 可加 P3.5 LLM Agent 做因子设计 (逻辑推理+金融常识)
    # P3.5 LLM Agent — logic-guided factor variation from MCTS outputs
    "smart_skip_llm_agent": False,
    "smart_llm_agent_top_k": 8,
    "smart_llm_agent_variants_per_expr": 3,
    # GA SignFlip — auto-flip negative IC expressions
    "ga_sign_flip_threshold": -0.003,

    "smart_strict_validation_gate": False,
    "probe_effectiveness_threshold": 0.003,
}






# Deep Smart 模式: ~1-2h 高质量因子搜索 (A/B 级)
# 介于 minimal (~10min C 级) 和 full default (数天 A 级) 之间。
# 设计原则:
#   1. 全 phase 开启，与 full pipeline 一致
#   2. 迭代量大约是 full 的 10-15%，质量接近 full
#   3. 使用正常的 A 级阈值 (IC>=0.02, IR>=0.3)
DEEP_SMART_OVERRIDES: dict[str, object] = {
    # ── Phase flags — 全开 ──
    "stock_pools": ["csi500"],            # 单池，快速验证
    "smart_research_seeds": True,
    "smart_skip_mcts": False,
    "smart_skip_diff": False,
    "smart_skip_gate": False,
    # ── 执行模式: 单 worker 顺序执行，避免 OOM ──
    "mcts_parallel": False,
    "mcts_workers": 1,
    # ── Theme & 轮次: 2 个 theme 单 pass ──
    "smart_n_themes": 2,
    "smart_mcts_max_rounds": 2,
    # ── MCTS (P3): 探针 200 + 深度 300 = 500 次评估 ──
    "smart_mcts_probe_iters": 200,      # full: 200
    "smart_mcts_deep_iters": 200,       # full: 500
    # ── DiffSearch (P5): 因子精炼 ──
    "smart_diff_iters": 300,            # full: 600
    "smart_diff_harden": 150,           # full: 400
    "smart_diff_max_targets": 6,
    "smart_diff_n_per_theme": 2,
    "smart_diff_n_cross": 2,            # 多 theme → cross-theme 交叉目标
    "smart_diff_n_new_family": 2,
    # ── GA (P4): 80 种群 × 6 代 = 480 次评估 ──
    "smart_ga_population": 80,          # full: 150
    "smart_ga_generations": 15,          # full: 15
    "ga_population_size": 80,
    "ga_n_generations": 15,
    "ga_n_seeds_from_zoo": 10,
    # ── A 级 IC/IR 阈值 ──
    "ga_ic_threshold": 0.02,
    "ga_ic_ir_threshold": 0.3,
    "level_0_ic_threshold": 0.02,
    "level_0_ir_threshold": 0.3,
    "smart_gate_oos_ir_min": 0.15,
    # ── 研究种子 enrichment ──
    "smart_research_seeds_mcts_iters": 25,
    # ── 冷启动容错 ──
    "smart_min_factors": 3,
}
