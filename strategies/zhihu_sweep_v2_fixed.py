#!/usr/bin/env python3
"""
Zhihu Sweep V2 — FIXED.
  Uses DataProvider() + Evaluator(data_provider=dp, universe=pool) instead of
  Evaluator(use_mock_fallback=True) which defaults to small_scale (5 stocks).

  Covers: B_H (量价关系+天量逃顶), NL (非线性组合), B4 (衰减因子),
  ST (散户博傻情绪), ALL (最优复合因子跨池)
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/yuping/Downloads/git/qsearch")

OUTPUT_DIR = "/Users/yuping/Downloads/git/qsearch/output/zhihu_sweep_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============ BLOCKS ============

def C1(mw=20, lw=15):
    return "zscore(ts_mean(returns,%d) * negate(ts_std(returns,%d)))" % (mw, lw)

def C2(vol_win=5, prc_win=60):
    return "zscore(negate(div(volume,ts_mean(volume,%d))) * zscore(div(close,ts_mean(close,%d))))" % (vol_win, prc_win)

def C3(w=5):
    return "zscore(negate(ts_mean(turnover_rate_f,%d)))" % w

def C4(min_w=3, decay_w=20):
    return "zscore(negate(ts_min(returns,%d)) + negate(ts_delta(close,%d)/ts_mean(close,%d)))" % (min_w, decay_w, decay_w)


# ---- Block 1: B_H - 量价关系 + 天量异常逃顶 ----
def block_B_H():
    variants = []
    # B_H1: 天量异常逃顶 — 负volume_ratio×zscore(close/ma_close)
    for vol_w in [5, 10, 15, 20, 30, 60]:
        for prc_w in [5, 10, 20, 60, 120, 180]:
            e = "negate(div(volume,ts_mean(volume,%d))) * zscore(div(close,ts_mean(close,%d)))" % (vol_w, prc_w)
            variants.append(("BH_escape_v%d_p%d" % (vol_w, prc_w), "rank(%s)" % e))

    # B_H2: 量缩看涨 = 缩量 + 上涨
    for vol_w in [5, 10, 20]:
        for mom_w in [5, 10, 20]:
            e = "negate(div(volume,ts_mean(volume,%d))) * zscore(ts_delta(close,%d))" % (vol_w, mom_w)
            variants.append(("BH_shrink_up_v%d_m%d" % (vol_w, mom_w), "rank(%s)" % e))

    # B_H3: 量价背离 = 量价方向相反 (缩量上涨和放量下跌都看涨)
    for vol_w in [5, 10, 20]:
        for prc_w in [5, 10, 20]:
            e = "negate(div(volume,ts_mean(volume,%d)) * zscore(ts_delta(close,%d)))" % (vol_w, prc_w)
            variants.append(("BH_diverg_v%d_m%d" % (vol_w, prc_w), "rank(%s)" % e))

    # B_H4: 量价齐升 = 正方向表达 (volume up × price up)
    for vol_w in [5, 10, 20]:
        for mom_w in [5, 10, 20]:
            e = "zscore(div(volume,ts_mean(volume,%d))) * zscore(ts_delta(close,%d))" % (vol_w, mom_w)
            variants.append(("BH_both_up_v%d_m%d" % (vol_w, mom_w), "rank(%s)" % e))

    # B_H5: 纯缩量（不同窗口）
    for w in [3, 5, 8, 10, 15, 20, 30, 60]:
        e = "negate(div(volume, ts_mean(volume,%d)))" % w
        variants.append(("BH_vol_shrink_w%d" % w, "rank(%s)" % e))

    # B_H6: 量价协方差反转方向 (量价反向=正信号)
    for w in [5, 10, 20]:
        e = "negate(zscore(ts_delta(close,%d)) * zscore(div(volume, ts_mean(volume,%d))))" % (w, w)
        variants.append(("BH_cov_inv_w%d" % w, "rank(%s)" % e))

    return variants


# ---- Block 2: NL - 非线性组合 (div/mul all pairs) ----
def block_nonlinear():
    c1 = C1(20,15)
    c2 = C2(5,60)
    c3 = C3(5)
    c4 = C4(3,20)
    themes = [("C1",c1), ("C2",c2), ("C3",c3), ("C4",c4)]
    variants = []
    # div all pairs
    for i in range(4):
        for j in range(4):
            if i == j: continue
            na, ea = themes[i]
            nb, eb = themes[j]
            variants.append(("NL_div_%s_%s" % (na, nb), "rank(zscore(div(%s, abs(%s)+0.001)))" % (ea, eb)))
    # mul all pairs
    for i in range(4):
        for j in range(i+1, 4):
            na, ea = themes[i]
            nb, eb = themes[j]
            variants.append(("NL_mul_%s_%s" % (na, nb), "rank(zscore(%s * %s))" % (ea, eb)))
    # add all pairs (zscore sum)
    for i in range(4):
        for j in range(i+1, 4):
            na, ea = themes[i]
            nb, eb = themes[j]
            variants.append(("NL_add_%s_%s" % (na, nb), "rank(%s + %s)" % (ea, eb)))
    # triple combos
    variants.append(("NL_add3_C1_C2_C3", "rank(%s + %s + %s)" % (c1, c2, c3)))
    variants.append(("NL_mul3_C1_C2_C3", "rank(zscore(%s * %s * %s))" % (c1, c2, c3)))
    variants.append(("NL_div_C1_C2_div_C1_C3", "rank(zscore(div(%s, abs(%s)+0.001)) + zscore(div(%s, abs(%s)+0.001)))" % (c1, c2, c1, c3)))
    return variants


# ---- Block 3: B4 - 跨池衰减因子参数优化 ----
def block_B4():
    variants = []
    # B4: decay = negate(ts_delta(close,D)/ts_mean(close,D)) for various D
    for D in [30, 60, 90, 120, 180, 240]:
        e_decay = "negate(ts_delta(close,%d)/ts_mean(close,%d))" % (D, D)
        # pure decay
        variants.append(("B4_decay_D%d" % D, "rank(zscore(%s))" % e_decay))
        # decay x vol shrink
        for V in [5, 10]:
            e_vol = "negate(div(volume, ts_mean(volume,%d)))" % V
            e_combo = "zscore(%s) * zscore(%s)" % (e_decay, e_vol)
            variants.append(("B4_decay_D%d_V%d" % (D, V), "rank(%s)" % e_combo))
        # decay + C1 (momentum x lowvol)
        e_c1 = C1(20,15)
        for w in [0.3, 0.5, 0.7]:
            wd = 1 - w
            e = "%.1f*zscore(%s) + %.1f*zscore(%s)" % (w, e_c1, wd, e_decay)
            variants.append(("B4_comb_D%d_mw%.0f" % (D, w*10), "rank(%s)" % e))

    # B4 + crash correlation
    c1 = C1(20,15)
    for D in [60, 120, 180]:
        e_decay = "negate(ts_delta(close,%d)/ts_mean(close,%d))" % (D, D)
        for crash_w in [10, 20]:
            e_crash = "negate(ts_corr(returns, qvix_300, %d))" % crash_w
            e = "0.35*zscore(%s) + 0.30*zscore(%s) + 0.20*zscore(%s) + 0.15*zscore(%s)" % (
                c1, C2(5,180), e_decay, e_crash)
            variants.append(("B4_ens_D%d_cw%d" % (D, crash_w), "rank(%s)" % e))
    return variants


# ---- Block 4: ST - 散户博傻情绪因子 ----
def block_sentiment():
    variants = []
    # ST1: 换手率加速度 -- 换手率突然放大 = 散户涌入
    for w1 in [3, 5, 10]:
        for w2 in [10, 20, 30]:
            e = "div(ts_delta(turnover_rate_f,%d), ts_mean(turnover_rate_f,%d))" % (w1, w2)
            variants.append(("ST_to_accel_w%d_b%d" % (w1, w2), "rank(%s)" % e))
    # ST2: 换手率突变 -- volume_ratio放大
    for w in [5, 10, 20]:
        e = "div(volume_ratio, ts_mean(volume_ratio,%d))" % w
        variants.append(("ST_vr_surge_w%d" % w, "rank(%s)" % e))
    # ST3: 融资余额增速 -- 散户杠杆加速
    for w in [5, 10, 20]:
        e = "div(ts_delta(rzye,%d), ts_mean(abs(rzye)+1,%d))" % (w, w)
        variants.append(("ST_margin_accel_w%d" % w, "rank(%s)" % e))
    # ST4: 小单活跃度 -- 小买单比率（散户看多）
    e = "div(buy_sm_vol, add(buy_sm_vol, sell_sm_vol)+1)"
    variants.append(("ST_small_buy_ratio", "rank(%s)" % e))
    for w in [5, 10]:
        e = "ts_mean(div(buy_sm_vol, add(buy_sm_vol, sell_sm_vol)+1), %d)" % w
        variants.append(("ST_small_buy_mw%d" % w, "rank(%s)" % e))
    # ST5: 大单卖出配合小单买入 = 出货
    e = "div(sell_lg_vol, add(sell_lg_vol, buy_lg_vol)+1) * div(buy_sm_vol, add(buy_sm_vol, sell_sm_vol)+1)"
    variants.append(("ST_lg_sell_sm_buy", "rank(%s)" % e))
    # ST6: 情绪复合 -- 换手加速 + 价格高位
    c4 = C4(3,20)
    for w in [5, 10]:
        e_to = "div(ts_delta(turnover_rate_f,%d), ts_mean(turnover_rate_f,20))" % w
        e = "0.5*zscore(%s) + 0.5*zscore(%s)" % (e_to, c4)
        variants.append(("ST_sentiment_w%d" % w, "rank(%s)" % e))
    # ST7: 天量异常反转 -- 放量下跌后买入机会
    for vol_w in [5, 10]:
        for prc_w in [5, 10]:
            e = "div(volume, ts_mean(volume,%d)) * negate(zscore(ts_delta(close,%d)))" % (vol_w, prc_w)
            variants.append(("ST_crash_vol_v%d_m%d" % (vol_w, prc_w), "rank(%s)" % e))
    # ST8: 博傻预警 -- 换手率高位+价格高位(过热)
    for vol_w in [5, 10]:
        e = "zscore(negate(div(volume, ts_mean(volume,%d)))) * negate(zscore(div(close, ts_mean(close,20))))" % vol_w
        variants.append(("ST_fomo_warn_v%d" % vol_w, "rank(%s)" % e))
    return variants


# ---- Block 5: ALL - cross-pool composites ----
def block_composites():
    c1 = C1(20,15)
    c2_180 = C2(5,180)
    c2_60 = C2(5,60)
    c3 = C3(5)
    c4 = C4(3,20)
    bw = "zscore(negate(div(sub(boll_upper(15,2), boll_lower(15,2)), ts_mean(close,15))))"
    crash = "negate(ts_corr(returns, qvix_300, 20))"
    b4_120 = "zscore(negate(ts_delta(close,120)/ts_mean(close,120)))"
    variants = []
    variants.append(("ALL_ref_best",
        "rank(0.35*zscore(%s) + 0.30*zscore(%s) + 0.20*zscore(%s) + 0.15*%s)" % (c1, c2_180, c4, bw)))
    variants.append(("ALL_c1c2b4bw",
        "rank(0.35*zscore(%s) + 0.30*zscore(%s) + 0.20*%s + 0.15*%s)" % (c1, c2_180, b4_120, bw)))
    variants.append(("ALL_c1c2b4bw_crash",
        "rank(0.30*zscore(%s) + 0.25*zscore(%s) + 0.20*%s + 0.15*%s + 0.10*zscore(%s))" % (c1, c2_180, b4_120, bw, crash)))
    variants.append(("ALL_c1c3_6_4", "rank(0.60*zscore(%s) + 0.40*zscore(%s))" % (c1, c3)))
    variants.append(("ALL_c1c2c3_4_3_3", "rank(0.40*zscore(%s) + 0.30*zscore(%s) + 0.30*zscore(%s))" % (c1, c2_180, c3)))
    variants.append(("ALL_c1c2c4_35_30_35", "rank(0.35*zscore(%s) + 0.30*zscore(%s) + 0.35*zscore(%s))" % (c1, c2_180, c4)))
    return variants


def run_pool(pool, h, variants, mode_name):
    """Fixed: uses DataProvider + universe=pool instead of mock-only."""
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    if not variants:
        return []

    print(f"  [{mode_name}] {pool} h={h}  n={len(variants)}")
    t0 = time.time()
    try:
        dp = DataProvider()
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=h, use_mock_fallback=True)
    except Exception as e:
        print(f"  DataProvider failed: {e}, falling back to mock")
        ev = Evaluator(use_mock_fallback=True)

    names = [n for n, e in variants]
    formulas = [e for n, e in variants]
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=h, max_workers=8)
    elapsed = time.time() - t0

    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": float(m.get("rank_ic", 0) or 0),
            "ic_ir": float(m.get("ic_ir", 0) or 0),
            "sharpe": float(m.get("sharpe", 0) or 0),
            "turnover": float(m.get("turnover", 1.0) or 1.0),
            "metric_path": m.get("metric_path", "mock")
        })
    full = [r for r in output if r.get('metric_path') == 'full']
    full.sort(key=lambda x: -x['rank_ic'])
    out_file = os.path.join(OUTPUT_DIR, "%s_%s_h%d.json" % (mode_name, pool, h))
    with open(out_file, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": {"pool": pool, "horizon": h, "mode": mode_name, "n": len(variants)},
            "results": sorted(output, key=lambda x: -x['rank_ic'])
        }, f, indent=2)
    print(f"    {len(full)}/{len(output)} full | {elapsed:.0f}s")
    for r in full[:5]:
        print(f"      {r['name']:<35s} IC={r['rank_ic']:.5f}  IR={r['ic_ir']:.4f}  TO={r['turnover']:.4f}")
    return full

def main():
    print("=" * 70)
    print("  Zhihu Sweep V2 (FIXED) -- Comprehensive gap-filling")
    print("  Using DataProvider + universe=pool for real data")
    print("=" * 70)

    # Block 1: B_H
    print("\n--- Block 1: B_H (量价关系+天量逃顶) ---")
    bh = block_B_H()
    run_pool("csi2000", 20, bh, "BH")
    run_pool("csi1000", 20, bh, "BH")
    run_pool("csi500", 20, bh, "BH")

    # Block 2: NL
    print("\n--- Block 2: NL (非线性组合) ---")
    nl = block_nonlinear()
    run_pool("csi2000", 20, nl, "NL")
    run_pool("csi1000", 20, nl, "NL")

    # Block 3: B4
    print("\n--- Block 3: B4 (衰减因子参数优化) ---")
    b4 = block_B4()
    run_pool("csi2000", 20, b4, "B4")
    run_pool("csi1000", 20, b4, "B4")
    run_pool("csi500", 20, b4, "B4")

    # Block 4: ST
    print("\n--- Block 4: ST (散户博傻情绪因子) ---")
    st = block_sentiment()
    run_pool("csi2000", 20, st, "ST")
    run_pool("csi1000", 20, st, "ST")

    # Block 5: ALL
    print("\n--- Block 5: ALL (最优复合因子跨池) ---")
    ag = block_composites()
    for pool in ["csi2000", "csi1000", "csi500", "hs300"]:
        run_pool(pool, 20, ag, "ALL")

    print("\nDone! Output in:", OUTPUT_DIR)
if __name__ == "__main__":
    main()

