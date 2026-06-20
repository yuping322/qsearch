#!/usr/bin/env python3
"""V12 DeepSeek LLM Factor Generation — standalone"""
import sys, os, json, time, warnings, re
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load .env manually
env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
if os.path.exists(env_path):
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip("\"'")
                if k in ("LLM_API_KEY", "DEEPSEEK_API_KEY", "LLM_BASE_URL", "DEEPSEEK_BASE_URL", "LLM_MODEL", "DEEPSEEK_MODEL"):
                    os.environ.setdefault(k, v)

LLM_API_KEY = os.environ.get("LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
LLM_MODEL = os.environ.get("LLM_MODEL") or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")

print(f"LLM: {LLM_BASE_URL} model={LLM_MODEL}")
print(f"API Key: {LLM_API_KEY[:8]}...{LLM_API_KEY[-4:] if len(LLM_API_KEY) > 12 else ''}")

if not LLM_API_KEY:
    print("ERROR: No API key found!")
    sys.exit(1)

from openai import OpenAI
client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

PROMPT = """You are a quantitative factor designer for A-shares (Chinese stock market), world-class at finding alpha.

## CONTEXT
We have extensively explored additive ZSUM factors (zscore(A) + zscore(B) + ...) and they work well. The best ones combine:
- AMP_5 = negate(ts_mean(div(high - low, close), 5)) — amplitude reversal
- VWAP_DEV = negate(abs(div(close, ts_mean(close, 10)) - 1)) — VWAP deviation  
- RET_REV = negate(ts_mean(returns, 5)) — short-term reversal  
- VPD_10 = negate(vpd(close, volume, 10)) — volume-price divergence  
- RSI diff = negate(rsi(close, 7) - rsi(close, 14)) — RSI short-term weakness  

## WHAT WE NEED NOW
We need **MULTIPLICATIVE / NON-LINEAR** expressions — these are much harder to find but have higher IR potential.

The proven pattern from our best multiplicative factor (rev_vol_cross, IC=0.08, IR=0.36) is:
rank(zscore(negate(ts_mean(div(high - low, close), 5)) * zscore(ts_corr(close, volume, 10))))

Note the structure: the first term (AMP) is RAW (not zscored), the second term is zscored before multiplication.

## AVAILABLE OPERATORS
ts_mean(col,N), ts_std(col,N), ts_corr(col1,col2,N), ts_cov(col1,col2,N), ts_delta(col,N),
ts_max(col,N), ts_min(col,N), ts_sum(col,N), ts_skewness(col,N), ts_kurtosis(col,N),
ts_zscore(col,N), ts_rank(col,N),
zscore(x), rank(x), negate(x), abs(x), log(x), sqrt(x), div(x,y), mul(x,y),
rsi(col,N), vpd(price,volume,N), obv(price,volume), decay_linear(col,N),
sign_power(col,exp), power(col,exp), clip(x,low,high), where(cond,t,f),
indneutralize(expr, industry)

## AVAILABLE FIELDS
close, open, high, low, volume, amount, vwap, returns
net_mf_vol, net_mf_amount, total_mv, turnover_rate_f
buy_lg_vol, sell_lg_vol

## SYNTAX RULES (CRITICAL)
1. ts_mean(col,N), ts_std(col,N) — exactly 2 args
2. ts_corr(col1,col2,N), ts_cov(col1,col2,N) — exactly 3 args
3. vpd(price,volume,N) — exactly 3 args
4. where(cond,t,f) — exactly 3 args
5. indneutralize(expr,industry) — exactly 2 args
6. decay_linear(col,N) — exactly 2 args
7. ALL parentheses must balance
8. Do NOT use ema(), sma(), wma(), ts_sign(), ts_abs()
9. Window parameters must be INTEGERS: 5, 10, 15, 20, 30, 60
10. Always wrap final expression in rank(zscore(...)) or rank(...)

## TARGET PHENOTYPES (generate 10-12, 1 expression each)
1. AMP_5 × ts_skewness(returns,10) — amplitude + return skewness interaction  
2. AMP_5 × ts_corr(returns,volume,5) — amplitude × volume-price correlation  
3. LV_RET_20 × AMP_5 — low vol × amplitude cross  
4. RSI_7_14 diff × VPD_10 — RSI weakness × volume-price divergence  
5. AMP_5 × VPD_10 — dual reversal signal multiplication  
6. Net_money_flow × VWAP_dev — smart money catching divergences  
7. AMP_5 × log(volume/ts_mean(volume,20)) — amplitude × volume surge  
8. AMP_5 × ts_cov(close,volume,10) — amplitude × price-volume covariance  
9. where(rsi(close,14) < 40, AMP_5, 0) — conditional: only reversal when oversold  
10. ts_kurtosis(returns,20) × AMP_5 — fat-tail × reversal  
11. AMP_5 × turnover_rate_f — amplitude × turnover interaction  

Return as JSON list:
[{"name":"short_name","expression":"full expression","rationale":"one line"}]

Make sure every expression is syntactically VALID — count parentheses!"""

print("\nCalling DeepSeek for factor generation...")
resp = client.chat.completions.create(
    model=LLM_MODEL,
    messages=[
        {"role": "system", "content": "You are a world-class quantitative factor designer. Always return valid JSON."},
        {"role": "user", "content": PROMPT},
    ],
    temperature=0.3,
    max_tokens=8192,
    timeout=60,
)

text = resp.choices[0].message.content
print(f"Response received ({len(text)} chars)")

# Extract JSON array
json_match = re.search(r'\[.*?\]', text, re.DOTALL)
if not json_match:
    print("ERROR: No JSON array found in response")
    print(f"Preview: {text[:1000]}")
    sys.exit(1)

try:
    new_factors = json.loads(json_match.group(0))
except json.JSONDecodeError as e:
    print(f"ERROR parsing JSON: {e}")
    print(f"JSON string preview: {json_match.group(0)[:1000]}")
    sys.exit(1)

print(f"\nGenerated {len(new_factors)} factors from DeepSeek")

# Validate
valid = {}
for f in new_factors:
    name = f.get("name", "unnamed")
    expr = f.get("expression", "")
    rationale = f.get("rationale", "")
    
    if expr.count("(") != expr.count(")"):
        print(f"  ✗ {name}: unbalanced parentheses")
        continue
    if "rank(" not in expr and "zscore(" not in expr:
        print(f"  ✗ {name}: missing rank/zscore wrapper")
        continue
    if any(bad in expr for bad in ["ema(", "sma(", "wma("]):
        print(f"  ✗ {name}: contains unsupported operator")
        continue
    
    valid[name] = expr
    print(f"  ✓ {name}: {rationale[:70]}")

print(f"\n  Valid: {len(valid)}/{len(new_factors)}")

if valid:
    # Save the generated factors
    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": "deepseek_llm",
        "n_factors": len(valid),
        "factors": [{"name": k, "expression": v, "rationale": ""} for k, v in valid.items()]
    }
    out_path = os.path.join(OUTPUT_DIR, "v12_llm_generated.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_path}")
    
    # Now evaluate them
    print("\n--- Evaluating on csi1000 h=5 ---")
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe="csi1000",
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=5, use_mock_fallback=True)
    
    formulas = list(valid.values())
    names = list(valid.keys())
    
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool="csi1000", horizon=5, max_workers=8)
    elapsed = time.time() - t0
    print(f"Done: {elapsed:.1f}s ({elapsed/len(results):.1f}s each)")
    
    output = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        })
    
    # Print sorted
    output.sort(key=lambda r: -abs(r["rank_ic"]))
    print(f"\n{'='*95}")
    print(f"  DeepSeek-Generated Factors on csi1000 h=5")
    print(f"{'='*95}")
    print(f"  {'Name':<30s} {'IC':>9s} {'IC_IR':>9s} {'Sharpe':>9s} {'TO':>7s} {'Path':<10s}")
    print(f"  {'─'*73}")
    for d in output:
        icon = "★" if abs(d['rank_ic']) >= 0.08 else ("◆" if abs(d['rank_ic']) >= 0.05 else "·")
        print(f"  {icon} {d['name'][:28]:<28s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>6.2f} {d['metric_path'][:8]}")
    
    # Save evaluation
    out_path2 = os.path.join(OUTPUT_DIR, "v12_llm_mining_csi1000_h5.json")
    with open(out_path2, "w") as f:
        json.dump({
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "pool": "csi1000", "horizon": 5,
            "source": "deepseek_llm",
            "n_factors": len(output),
            "results": output
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path2}")
    
    # Strong ones → csi500
    strong = [d for d in output if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.03]
    if strong:
        strong_dict = {d["name"]: valid[d["name"]] for d in strong if d["name"] in valid}
        if strong_dict:
            print(f"\n--- Evaluating {len(strong_dict)} strong factors on csi500 ---")
            dp2 = DataProvider()
            ev2 = Evaluator(data_provider=dp2, universe="csi500",
                           start_date="2024-01-01", end_date="2025-06-01",
                           horizon=5, use_mock_fallback=True)
            r2 = ev2.batch_evaluate(list(strong_dict.values()), stock_pool="csi500", horizon=5, max_workers=4)
            out2 = []
            for i, entry in enumerate(r2):
                m = entry.metrics if hasattr(entry, "metrics") else {}
                out2.append({
                    "name": list(strong_dict.keys())[i],
                    "expression": list(strong_dict.values())[i],
                    "rank_ic": m.get("rank_ic", 0) or 0,
                    "ic_ir": m.get("ic_ir", 0) or 0,
                    "sharpe": m.get("sharpe", 0) or 0,
                    "turnover": m.get("turnover", 1.0) or 1.0,
                    "metric_path": m.get("metric_path", "mock"),
                })
            out2.sort(key=lambda r: -abs(r["rank_ic"]))
            print(f"\n  {'Name':<30s} {'IC':>9s} {'IC_IR':>9s}")
            print(f"  {'─'*50}")
            for d in out2:
                icon = "★" if abs(d['rank_ic']) >= 0.08 else ("◆" if abs(d['rank_ic']) >= 0.05 else "·")
                print(f"  {icon} {d['name'][:28]:<28s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f}")
            
            out_path3 = os.path.join(OUTPUT_DIR, "v12_llm_mining_csi500_h5.json")
            with open(out_path3, "w") as f:
                json.dump({
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "pool": "csi500", "horizon": 5,
                    "source": "deepseek_llm",
                    "n_factors": len(out2),
                    "results": out2
                }, f, indent=2, ensure_ascii=False)
            print(f"Saved: {out_path3}")
