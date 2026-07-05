"""Fast factor computation without interactive output."""
import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')

ROOT = '/Users/yuping/Downloads/git/qsearch'
OUT = os.path.join(ROOT, 'output', 'new_factor_mining')
os.makedirs(OUT, exist_ok=True)

def main():
    # Load
    panel = pd.read_parquet(os.path.join(ROOT, 'data', 'panel_with_correct_returns_extended.parquet'))
    panel['trade_date'] = pd.to_datetime(panel['trade_date'])
    
    rp = pd.read_parquet(os.path.join(ROOT, 'data', 'returns_panel.parquet'))
    rp['trade_date'] = pd.to_datetime(rp['trade_date'])
    
    # Subset
    panel_stocks = set(panel['stock_code'].unique())
    rp_sub = rp[rp['stock_code'].isin(panel_stocks)].copy()
    rp_sub = rp_sub.sort_values(['stock_code','trade_date']).reset_index(drop=True)
    print(f"Data: panel={len(panel):,}, rp_sub={len(rp_sub):,}")
    
    # Past returns
    for window, label in [(1,'1d'),(2,'2d'),(3,'3d'),(5,'5d'),(10,'10d'),(20,'20d'),(60,'60d')]:
        rp_sub[f'pa_ret_{label}'] = rp_sub.groupby('stock_code')['pct_change'].transform(
            lambda x: x.shift(1).rolling(window, min_periods=window).sum()
        )
    
    # Volatility
    for window, label in [(5,'5d'),(10,'10d'),(20,'20d'),(60,'60d')]:
        rp_sub[f'pa_vol_{label}'] = rp_sub.groupby('stock_code')['pct_change'].transform(
            lambda x: x.shift(1).rolling(window, min_periods=int(window*0.7)).std(ddof=0)
        )
    
    # Weighted returns
    for window, label in [(3,'3d'),(5,'5d'),(10,'10d'),(20,'20d')]:
        w_lin = np.arange(1, window+1, dtype=np.float64)
        w_lin /= w_lin.sum()
        w_exp = np.array([0.5**(window-i-1) for i in range(window)], dtype=np.float64)
        w_exp /= w_exp.sum()
        
        def make_weighted(w):
            def _f(x):
                result = np.full(len(x), np.nan)
                arr = x.shift(1).values
                wl = len(w)
                for i in range(wl-1, len(arr)):
                    win = arr[i-wl+1:i+1]
                    if np.isnan(win).any(): continue
                    result[i] = np.dot(win, w)
                return result
            return _f
        
        rp_sub[f'pa_ret_lin_{label}'] = rp_sub.groupby('stock_code')['pct_change'].transform(make_weighted(w_lin))
        rp_sub[f'pa_ret_exp_{label}'] = rp_sub.groupby('stock_code')['pct_change'].transform(make_weighted(w_exp))
    
    # Acceleration  
    for a, b in [('3d','1d'),('5d','3d'),('5d','20d'),('10d','20d'),('3d','20d')]:
        rp_sub[f'pa_accel_{a}_{b}'] = rp_sub[f'pa_ret_{a}'] - rp_sub[f'pa_ret_{b}']
    
    # Interactions
    for wr, wv in [('3d','5d'),('5d','10d'),('10d','20d'),('20d','20d')]:
        rp_sub[f'pa_risk_mom_{wr}_{wv}'] = rp_sub[f'pa_ret_{wr}'] / (rp_sub[f'pa_vol_{wv}'] + 0.01)
        rp_sub[f'pa_retXvol_{wr}_{wv}'] = rp_sub[f'pa_ret_{wr}'] * rp_sub[f'pa_vol_{wv}']
    
    # Pos ratio
    for window, label in [(5,'5d'),(10,'10d'),(20,'20d')]:
        def _pos(x):
            s = x.shift(1)
            return s.rolling(window, min_periods=window).apply(lambda v: (v>0).mean(), raw=True)
        rp_sub[f'pa_pos_pct_{label}'] = rp_sub.groupby('stock_code')['pct_change'].transform(_pos)
    
    rp_sub.rename(columns={'pct_change':'daily_ret'}, inplace=True)
    
    # Merge to panel
    raw_cols = [c for c in rp_sub.columns if c not in ['trade_date','stock_code','daily_ret']]
    panel_ext = panel.merge(rp_sub[['trade_date','stock_code']+raw_cols], on=['trade_date','stock_code'], how='left')
    print(f"Merged: {panel_ext.shape}")
    
    # Factor configs
    configs = []
    for w in ['1d','2d','3d','5d','10d','20d','60d']:
        configs.append({'n':f'mom_{w}','c':f'pa_ret_{w}','up':True,'d':f'动量{w}'})
        configs.append({'n':f'rev_{w}','c':f'pa_ret_{w}','up':False,'d':f'反转{w}'})
    for w in ['3d','5d','10d','20d']:
        configs.append({'n':f'mom_lin_{w}','c':f'pa_ret_lin_{w}','up':True,'d':f'线性加权动量{w}'})
        configs.append({'n':f'mom_exp_{w}','c':f'pa_ret_exp_{w}','up':True,'d':f'指数加权动量{w}'})
        configs.append({'n':f'rev_lin_{w}','c':f'pa_ret_lin_{w}','up':False,'d':f'线性加权反转{w}'})
        configs.append({'n':f'rev_exp_{w}','c':f'pa_ret_exp_{w}','up':False,'d':f'指数加权反转{w}'})
    for w in ['5d','10d','20d','60d']:
        configs.append({'n':f'r_vol_{w}','c':f'pa_vol_{w}','up':True,'d':f'高波动{w}'})
        configs.append({'n':f'r_low_vol_{w}','c':f'pa_vol_{w}','up':False,'d':f'低波动{w}'})
    for a,b in [('3d','1d'),('5d','3d'),('5d','20d'),('10d','20d'),('3d','20d')]:
        configs.append({'n':f'r_accel_{a}_{b}','c':f'pa_accel_{a}_{b}','up':True,'d':f'加速{a}/{b}'})
        configs.append({'n':f'r_decel_{a}_{b}','c':f'pa_accel_{a}_{b}','up':False,'d':f'减速{a}/{b}'})
    for wr,wv in [('3d','5d'),('5d','10d'),('10d','20d'),('20d','20d')]:
        configs.append({'n':f'risk_mom_{wr}_{wv}','c':f'pa_risk_mom_{wr}_{wv}','up':True,'d':f'风险调整动量{wr}/{wv}'})
        configs.append({'n':f'r_retXvol_{wr}_{wv}','c':f'pa_retXvol_{wr}_{wv}','up':True,'d':f'高波高收{wr}×{wv}'})
        # Also add reversal versions for retXvol
        configs.append({'n':f'r_revXvol_{wr}_{wv}','c':f'pa_retXvol_{wr}_{wv}','up':False,'d':f'高波反转{wr}×{wv}'})
    for w in ['5d','10d','20d']:
        configs.append({'n':f'r_pos_pct_{w}','c':f'pa_pos_pct_{w}','up':True,'d':f'上涨占比{w}'})
        configs.append({'n':f'r_neg_pct_{w}','c':f'pa_pos_pct_{w}','up':False,'d':f'下跌占比{w}'})
    
    print(f"Factor configs: {len(configs)}")
    
    # Pre-allocate columns
    for cfg in configs:
        panel_ext[cfg['n']] = np.nan
    
    # Cross-sectional ranks
    dates = sorted(panel_ext['trade_date'].unique())
    print(f"Ranking across {len(dates)} dates...")
    
    for di, d in enumerate(dates):
        mask = panel_ext['trade_date'].values == d
        idx = np.where(mask)[0]
        
        for cfg in configs:
            vals = panel_ext[cfg['c']].values[idx]
            good = ~np.isnan(vals)
            n_good = good.sum()
            if n_good < 10:
                continue
            
            valid_vals = vals[good]
            if cfg['up']:
                ranked = pd.Series(valid_vals).rank(pct=True).values
            else:
                ranked = pd.Series(-valid_vals).rank(pct=True).values
            
            # Assign
            panel_ext.loc[panel_ext.index[idx[good]], cfg['n']] = ranked
        
        if (di+1) % 300 == 0:
            print(f"  [{di+1}/{len(dates)}]")
    
    print("  Done!")
    
    # Verify
    for c in ['mom_3d','rev_5d','r_vol_5d','r_accel_3d_1d','r_retXvol_3d_5d','r_pos_pct_5d','risk_mom_3d_5d','mom_1d']:
        if c in panel_ext.columns:
            n = panel_ext[c].isna().sum()
            print(f"  {c:30s}: NaN={n}/{len(panel_ext)} ({n/len(panel_ext)*100:.1f}%)")
    
    # Save
    panel_ext.to_parquet(os.path.join(OUT, 'panel_with_new_factors.parquet'))
    print(f"Saved to {OUT}/panel_with_new_factors.parquet")

if __name__ == '__main__':
    main()
