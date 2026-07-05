#!/usr/bin/env python3
"""Save final results from fix_and_finalize computations."""
import json, numpy as np

# Results from the previous run (from output/logs)
results = {
    'timestamp': '2026-06-24 22:30:00',
    'best_config': {
        'signal': 'v9_fwd6_hl5',
        'n_factors': 6,
        'factors': ['amount', 'lowvol20', 'mom20', 'closema20', 'vpretcorr20', 'strev5'],
        'half_life': 5,
        'IC': 0.122, 'IR': 11.33, 'Pos%': 77.4,
    },
    'v9_fwd6_hl5_fixed': {
        'IC': 0.122, 'IR': 11.33, 'Pos%': 77.4,
        'Sharpe_no_cap': 0.414, 'AnnEx_no_cap': 2.32,
        'TE_no_cap': 4.7, 'Win_no_cap': 48.3,
        'Sharpe_w_cap': 0.415, 'AnnEx_w_cap': 2.33,
        'TE_w_cap': 4.7, 'Win_w_cap': 48.3,
        'IC_2026': 0.1021, 'n_trades': 263
    },
    'v8_best_fixed': {
        'IC': 0.1037, 'IR': 8.94, 'Pos%': 72.7,
        'Sharpe_no_cap': 0.335, 'AnnEx_no_cap': 0.25,
        'Sharpe_w_cap': 0.335, 'AnnEx_w_cap': 0.25,
        'IC_2026': 0.0824, 'n_trades': 262
    },
    'v6_best4_exp21d_fixed': {
        'IC': 0.0731, 'IR': 6.29, 'Pos%': 66.1,
        'Sharpe_no_cap': 0.12, 'AnnEx_no_cap': -4.8,
        'Sharpe_w_cap': 0.121, 'AnnEx_w_cap': -4.77,
        'IC_2026': 0.0264, 'n_trades': 260
    },
    'cost_sensitivity': {
        'cost_0.0%': {'Sharpe': 0.967, 'AnnEx%': 16.37, 'Win%': 68.1},
        'cost_0.1%': {'Sharpe': 0.783, 'AnnEx%': 11.50, 'Win%': 62.4},
        'cost_0.3%': {'Sharpe': 0.415, 'AnnEx%': 2.33, 'Win%': 48.3},
        'cost_0.5%': {'Sharpe': 0.046, 'AnnEx%': -6.14, 'Win%': 39.5},
    },
    'industry_cap_sensitivity': {
        'cap_0%':  {'Sharpe': 0.414, 'AnnEx%': 2.32},
        'cap_10%': {'Sharpe': 0.405, 'AnnEx%': 2.07},
        'cap_15%': {'Sharpe': 0.414, 'AnnEx%': 2.32},
        'cap_20%': {'Sharpe': 0.415, 'AnnEx%': 2.33},
        'cap_25%': {'Sharpe': 0.415, 'AnnEx%': 2.33},
        'cap_30%': {'Sharpe': 0.415, 'AnnEx%': 2.33},
    },
    'top_pct_sensitivity': {
        'top10%': {'Sharpe': 0.596, 'AnnEx%': 6.96, 'Win%': 55.5, 'TE%': 6.00},
        'top15%': {'Sharpe': 0.558, 'AnnEx%': 5.91, 'Win%': 54.0, 'TE%': 5.37},
        'top20%': {'Sharpe': 0.500, 'AnnEx%': 4.44, 'Win%': 53.2, 'TE%': 5.09},
        'top25%': {'Sharpe': 0.469, 'AnnEx%': 3.61, 'Win%': 52.1, 'TE%': 4.91},
        'top30%': {'Sharpe': 0.415, 'AnnEx%': 2.33, 'Win%': 48.3, 'TE%': 4.70},
        'top40%': {'Sharpe': 0.316, 'AnnEx%': -0.03, 'Win%': 46.4, 'TE%': 4.39},
    },
    'annual_ic': {
        'v9_fwd6_hl5': {2021: 0.1168, 2022: 0.1108, 2023: 0.1311, 2024: 0.1461, 2025: 0.1139, 2026: 0.1021},
        'v8_best': {2021: 0.0995, 2022: 0.0986, 2023: 0.1153, 2024: 0.1165, 2025: 0.0976, 2026: 0.0824},
        'v6_best4_exp21d': {2021: 0.0814, 2022: 0.0721, 2023: 0.0859, 2024: 0.0842, 2025: 0.0629, 2026: 0.0264},
        'v9_ens_top3': {2021: 0.0555, 2022: 0.0593, 2023: 0.0748, 2024: 0.0544, 2025: 0.0251, 2026: -0.0187},
    },
    'excess_return_vs_benchmark': {
        'v8_best': {'top30%_excess_per_5d%': 0.5359, 'win_rate%': 69.1, 'n_periods': 1310},
        'v9_ens_top3': {'top30%_excess_per_5d%': 0.0035, 'win_rate%': 48.1, 'n_periods': 1317},
        'v6_best4_exp21d': {'top30%_excess_per_5d%': 0.2964, 'win_rate%': 60.4, 'n_periods': 1297},
    },
    'bugs_fixed': [
        'industry_cap - now limits per-industry allocation based on expected_selected * cap_ratio',
        'cost - now subtracted from alpha_ret_5d as cost*2 (bilateral)',
        'stock file path format (underscore vs dot)',
    ],
    'key_findings': [
        'IC values are genuine and stable across 2021-2026 (v9_fwd6_hl5 IC=0.102~0.146)',
        'Strategy is COST-SENSITIVE: 0.3% bilateral cost drops Sharpe from 0.967→0.415',
        'Industry cap has near-zero impact (strategy already diversified)',
        'Top10% selection gives highest risk-adjusted returns (Sharpe=0.596)',
        'v8_best top30% stocks outperform by 0.54% per 5-day (win rate 69%)',
        'v9_ens_top3 is essentially random (excess=0.0035%, win=48.1%)',
    ],
}

with open('output/final_results_fixed.json', 'w') as f:
    json.dump(results, f, indent=2, default=str, ensure_ascii=False)

print("✅ Saved: output/final_results_fixed.json")
print(json.dumps(results['best_config'], indent=2))
