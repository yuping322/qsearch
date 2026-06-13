#!/usr/bin/env python3
"""Quick MACD-only re-run on CSI1000 with fixed macd(close, N) syntax."""
import sys, os, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def G(sig):
    return ("rank(zscore(" + sig + ") + zscore(negate(gdhs_change_pct)) "
            "+ zscore(negate(trade_count)) + zscore(negate(market_cap)))")
def H(sig_a, sig_b):
    return ("rank(zscore(" + sig_a + ") + zscore(" + sig_b + ") "
            "+ zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) "
            "+ zscore(negate(market_cap)))")

EXPRESSIONS = [
    ("macd10_neg_gdhs",       G("negate(macd(close, 10))")),
    ("macd10_vwap_gdhs",      H("negate(macd(close, 10))", "div(vwap, close)")),
    ("macd10_boll_gdhs",      H("negate(macd(close, 10))", "negate(div(close, boll_mid(close, 20)))")),
    ("macd20_neg_gdhs",       G("negate(macd(close, 20))")),
    ("macd20_vwap_gdhs",      H("negate(macd(close, 20))", "div(vwap, close)")),
    ("macd20_boll_gdhs",      H("negate(macd(close, 20))", "negate(div(close, boll_mid(close, 20)))")),
    ("tanh_ema_macd10_gdhs",  H("tanh(negate(div(close, ema(close, 20))))", "negate(macd(close, 10))")),
]

from qsearch.engine.evaluator import Evaluator
from qsearch.data.provider import DataProvider
t0 = time.time()

dp = DataProvider()
ev = Evaluator(data_provider=dp, universe='csi1000',
               start_date='2024-01-01', end_date='2025-06-01',
               horizon=5, use_mock_fallback=True)
print(f"Init: {time.time()-t0:.1f}s", flush=True)

formulas = [e[1] for e in EXPRESSIONS]
names = [e[0] for e in EXPRESSIONS]
t0 = time.time()
results = ev.batch_evaluate(formulas, stock_pool='csi1000', horizon=5, max_workers=8)
print(f"Eval: {time.time()-t0:.1f}s", flush=True)

entries = []
for i, entry in enumerate(results):
    m = entry.metrics if hasattr(entry, "metrics") else {}
    d = {"name": names[i], "expression": formulas[i],
         "rank_ic": m.get("rank_ic", 0) or 0,
         "ic_ir": m.get("ic_ir", 0) or 0,
         "sharpe": m.get("sharpe", 0) or 0,
         "turnover": m.get("turnover", 1.0) or 1.0,
         "metric_path": m.get("metric_path", "mock")}
    entries.append(d)

out_path = os.path.join(OUTPUT_DIR, "aplus_mining_v10_macd_csi1000_h5.json")
with open(out_path, "w") as ff:
    json.dump({"generated_at": time.strftime('%Y-%m-%dT%H:%M:%S'),
               "n_factors": len(entries),
               "results": entries}, ff, indent=2)

for d in sorted(entries, key=lambda r: -abs(r["rank_ic"])):
    print(f'{d["name"]:<30s} IC={d["rank_ic"]:>+8.4f}  Sharpe={d["sharpe"]:>+8.2f}  TO={d["turnover"]:.2f}  {d["metric_path"]}')
