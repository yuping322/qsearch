#!/usr/bin/env python3
"""
Generate Interactive HTML Dashboard for Factor Improvement Detection

Reads latest_report.json and produces a standalone HTML file with:
  - Interactive IC time-series charts for top factors
  - Improvement score bar charts with filtering
  - Family comparison heatmap
  - Cross-pool comparison (when available)
  - Factor detail drill-down

Usage:
  python factor/dashboard_improvement.py
  python factor/dashboard_improvement.py --from-report output/daily_improvement/latest_report.json
  python factor/dashboard_improvement.py --port 8080          # Also serve with http.server
"""

import json
import argparse
import base64
import webbrowser
from pathlib import Path
from datetime import datetime
from http.server import HTTPServer, SimpleHTTPRequestHandler

# ── Paths ──
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
REPORT_PATH = ROOT / "output" / "daily_improvement" / "latest_report.json"
OUT_DIR = ROOT / "output" / "daily_improvement"

# ── Colors matching the report ──
STATUS_COLORS = {
    "STRONG_UP": "#2ecc71",
    "IMPROVING": "#3498db",
    "RECOVERING": "#9b59b6",
    "STABLE": "#95a5a6",
    "WEAKENING": "#f39c12",
    "WEAK": "#e74c3c",
}
FAMILY_COLORS = [
    "#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6",
    "#1abc9c", "#e67e22", "#2980b9", "#27ae60", "#8e44ad",
    "#d35400", "#2c3e50", "#16a085", "#c0392b", "#7f8c8d",
]

# ── HTML Template ──
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>因子改善检测仪表板</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  background: #0f1923;
  color: #e0e6ed;
  padding: 20px;
  min-height: 100vh;
}
.header {
  background: linear-gradient(135deg, #1a2a3a 0%, #0f1923 100%);
  padding: 24px 32px;
  border-radius: 12px;
  margin-bottom: 24px;
  border: 1px solid #2a3a4a;
}
.header h1 { font-size: 24px; margin-bottom: 8px; }
.header .meta { display: flex; gap: 24px; flex-wrap: wrap; font-size: 14px; color: #8899aa; }
.stat-row { display: flex; gap: 12px; margin: 16px 0; flex-wrap: wrap; }
.stat-card {
  background: #1a2a3a;
  padding: 16px 24px;
  border-radius: 8px;
  border: 1px solid #2a3a4a;
  flex: 1;
  min-width: 120px;
  text-align: center;
}
.stat-card .num { font-size: 28px; font-weight: bold; }
.stat-card .label { font-size: 12px; color: #8899aa; margin-top: 4px; }
.stat-card.strong_up { border-color: #2ecc71; } .stat-card.strong_up .num { color: #2ecc71; }
.stat-card.improving { border-color: #3498db; } .stat-card.improving .num { color: #3498db; }
.stat-card.recovering { border-color: #9b59b6; } .stat-card.recovering .num { color: #9b59b6; }
.stat-card.weakening { border-color: #f39c12; } .stat-card.weakening .num { color: #f39c12; }
.stat-card.weak { border-color: #e74c3c; } .stat-card.weak .num { color: #e74c3c; }
.grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }
.grid-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 20px; margin-bottom: 20px; }
@media (max-width: 900px) { .grid-2, .grid-3 { grid-template-columns: 1fr; } }
.chart-box {
  background: #1a2a3a;
  border-radius: 8px;
  padding: 16px;
  border: 1px solid #2a3a4a;
}
.chart-box h3 { font-size: 14px; margin-bottom: 12px; color: #8899aa; }
.factor-row {
  display: flex;
  align-items: center;
  padding: 8px 12px;
  border-bottom: 1px solid #1a2a3a;
  cursor: pointer;
  gap: 12px;
  font-size: 13px;
}
.factor-row:hover { background: #1e3040; }
.factor-row .score-bar { height: 6px; border-radius: 3px; flex: 1; min-width: 60px; }
.factor-row .score { font-weight: bold; width: 36px; text-align: right; }
.factor-row .name { width: 140px; }
.factor-row .family { width: 60px; font-size: 11px; color: #8899aa; }
.pool-header { display: flex; gap: 16px; align-items: center; padding: 8px 12px; background: #1e3040; border-radius: 4px; margin: 4px 0; }
.legend { display: flex; gap: 16px; flex-wrap: wrap; margin: 8px 0; font-size: 12px; }
.legend-item { display: flex; align-items: center; gap: 4px; }
.legend-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.filters {
  display: flex; gap: 8px; flex-wrap: wrap; margin: 12px 0;
}
.filter-btn {
  padding: 4px 12px; border-radius: 12px; border: 1px solid #2a3a4a;
  background: transparent; color: #e0e6ed; cursor: pointer; font-size: 12px;
}
.filter-btn:hover { border-color: #3498db; }
.filter-btn.active { background: #3498db; border-color: #3498db; }
.tooltip { font-size: 12px; background: #0f1923; border: 1px solid #2a3a4a; padding: 8px; border-radius: 4px; }
#detail-modal {
  display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%;
  background: rgba(0,0,0,0.7); z-index: 1000; align-items: center; justify-content: center;
}
#detail-modal.show { display: flex; }
#detail-modal .modal-content {
  background: #1a2a3a; border-radius: 12px; padding: 24px;
  max-width: 700px; width: 90%; max-height: 80vh; overflow-y: auto;
  border: 1px solid #2a3a4a;
}
#detail-modal .close { float: right; cursor: pointer; font-size: 20px; color: #8899aa; }
.metric-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: 16px 0; }
.metric-item { padding: 8px 12px; background: #0f1923; border-radius: 6px; }
.metric-item .val { font-size: 18px; font-weight: bold; }
.metric-item .lbl { font-size: 11px; color: #8899aa; }
</style>
</head>
<body>
<div id="app">
  <div class="header" id="header"></div>
  <div class="stat-row" id="stat-row"></div>
  <div class="filters" id="filters"></div>
  <div class="grid-2" id="main-charts">
    <div class="chart-box"><h3>🟢 改善得分 Top 因子</h3><div id="bar-improving"></div></div>
    <div class="chart-box"><h3>🔴 衰减得分 Bottom 因子</h3><div id="bar-decaying"></div></div>
  </div>
  <div class="chart-box" style="margin-bottom:20px">
    <h3>📈 IC时间序列 — 选择因子查看趋势 (点击因子行)</h3>
    <div id="ic-timeseries"></div>
  </div>
  <div class="grid-2">
    <div class="chart-box"><h3>📊 因子族改善对比</h3><div id="family-chart"></div></div>
    <div class="chart-box"><h3>🍩 状态分布</h3><div id="status-pie"></div></div>
  </div>
  <div class="chart-box" id="factor-list-box">
    <h3>📋 全部因子列表 (点击查看IC趋势)</h3>
    <div id="factor-list"></div>
  </div>
</div>

<div id="detail-modal">
  <div class="modal-content">
    <span class="close" onclick="closeModal()">&times;</span>
    <h2 id="modal-title"></h2>
    <div class="metric-grid" id="modal-metrics"></div>
    <div id="modal-ic-chart"></div>
  </div>
</div>

<script>
// ── DATA ──────────────────────────────────────────────────
const REPORT = REPORT_DATA;
const DATA = REPORT;
const FACTORS = DATA.all_factors || {};
const FACTOR_NAMES = Object.keys(FACTORS).sort((a,b) => (FACTORS[b].improvement_score||0) - (FACTORS[a].improvement_score||0));
const TOP_IMP = DATA.top_improving || [];
const TOP_DEC = DATA.top_decaying || [];

// ── Render Header ──
function renderHeader() {
  const h = document.getElementById('header');
  const pools = (DATA.pools_analyzed || ['csi500']).join(', ');
  h.innerHTML = `
    <h1>📈 每日因子改善检测报告</h1>
    <div class="meta">
      <span>📅 ${DATA.report_date}</span>
      <span>📊 ${pools} | h=${DATA.forward_horizon||1}d</span>
      <span>🔢 ${DATA.n_factors_valid}/${DATA.n_factors_total} 有效因子</span>
      <span>📁 ${DATA.data_period || ''}</span>
    </div>`;
}

function renderStats() {
  const s = DATA.summary || {};
  document.getElementById('stat-row').innerHTML = `
    <div class="stat-card strong_up"><div class="num">${s.n_improving||0}</div><div class="label">🟢 强势改善</div></div>
    <div class="stat-card recovering"><div class="num">${s.n_recovering||0}</div><div class="label">🟣 恢复中</div></div>
    <div class="stat-card improving"><div class="num">${(s.n_improving||0)+(s.n_recovering||0)}</div><div class="label">🔵 改善+恢复</div></div>
    <div class="stat-card weakening"><div class="num">${s.n_weakening||0}</div><div class="label">🟡🔴 衰减</div></div>
    <div class="stat-card weak"><div class="num">${s.n_stable||0}</div><div class="label">⚪ 稳定</div></div>`;
}

// ── Bar Charts ──
function renderBars() {
  // Top improving
  const impNames = TOP_IMP.map(f => f.cn_name.substring(0, 10));
  const impScores = TOP_IMP.map(f => f.improvement_score);
  const impColors = TOP_IMP.map(f => STATUS_COLORS[f.status] || '#95a5a6');
  const impStatus = TOP_IMP.map(f => f.status);

  const traceImp = {
    type: 'bar', x: impScores, y: impNames, orientation: 'h',
    marker: { color: impColors },
    text: impScores.map(v => v.toFixed(1)),
    textposition: 'outside',
    hovertemplate: '%{y}<br>得分: %{x}<br>状态: %{customdata}<extra></extra>',
    customdata: impStatus,
  };
  Plotly.newPlot('bar-improving', [traceImp], {
    margin: { l: 110, r: 40, t: 10, b: 30 }, height: 320,
    xaxis: { range: [0, 105], title: 'Improvement Score' },
    yaxis: { automargin: true },
    paper_bgcolor: '#1a2a3a', plot_bgcolor: '#1a2a3a',
    font: { color: '#e0e6ed', size: 11 },
    hovermode: 'y',
    shapes: [
      { type: 'line', x0: 60, x1: 60, y0: 0, y1: 1, xref: 'x', yref: 'paper', line: { color: '#2ecc71', width: 1, dash: 'dash' } },
      { type: 'line', x0: 40, x1: 40, y0: 0, y1: 1, xref: 'x', yref: 'paper', line: { color: '#e74c3c', width: 1, dash: 'dash' } },
    ]
  }, { responsive: true });

  // Top decaying
  const decNames = TOP_DEC.map(f => f.cn_name.substring(0, 10));
  const decScores = TOP_DEC.map(f => f.improvement_score);
  const decColors = TOP_DEC.map(f => STATUS_COLORS[f.status] || '#95a5a6');
  const decStatus = TOP_DEC.map(f => f.status);

  const traceDec = {
    type: 'bar', x: decScores, y: decNames, orientation: 'h',
    marker: { color: decColors },
    text: decScores.map(v => v.toFixed(1)),
    textposition: 'outside',
    hovertemplate: '%{y}<br>得分: %{x}<br>状态: %{customdata}<extra></extra>',
    customdata: decStatus,
  };
  Plotly.newPlot('bar-decaying', [traceDec], {
    margin: { l: 110, r: 40, t: 10, b: 30 }, height: 320,
    xaxis: { range: [0, 105], title: 'Improvement Score' },
    yaxis: { automargin: true },
    paper_bgcolor: '#1a2a3a', plot_bgcolor: '#1a2a3a',
    font: { color: '#e0e6ed', size: 11 },
    hovermode: 'y',
    shapes: [
      { type: 'line', x0: 60, x1: 60, y0: 0, y1: 1, xref: 'x', yref: 'paper', line: { color: '#2ecc71', width: 1, dash: 'dash' } },
      { type: 'line', x0: 40, x1: 40, y0: 0, y1: 1, xref: 'x', yref: 'paper', line: { color: '#e74c3c', width: 1, dash: 'dash' } },
    ]
  }, { responsive: true });
}

// ── Family chart ──
function renderFamilyChart() {
  const fam = DATA.family_stats || {};
  const names = Object.keys(fam).sort((a,b) => (fam[b].avg_score||0) - (fam[a].avg_score||0));
  const scores = names.map(n => fam[n].avg_score || 0);
  const improving = names.map(n => fam[n].improving || 0);
  const weakening = names.map(n => fam[n].weakening || 0);

  const trace1 = { type: 'bar', name: '改善', x: scores, y: names, orientation: 'h',
    marker: { color: '#2ecc71' }, text: scores.map(v => v.toFixed(1)), textposition: 'outside' };
  Plotly.newPlot('family-chart', [trace1], {
    margin: { l: 90, r: 40, t: 10, b: 30 }, height: 350,
    xaxis: { range: [0, 100] },
    paper_bgcolor: '#1a2a3a', plot_bgcolor: '#1a2a3a',
    font: { color: '#e0e6ed', size: 11 },
    hovermode: 'y',
  }, { responsive: true });
}

// ── Status Pie ──
function renderStatusPie() {
  const statuses = ['STRONG_UP', 'IMPROVING', 'RECOVERING', 'STABLE', 'WEAKENING', 'WEAK'];
  const labels = ['STRONG_UP', 'IMPROVING', 'RECOVERING', 'STABLE', 'WEAKENING', 'WEAK'];
  const counts = statuses.map(s => {
    return FACTOR_NAMES.filter(n => FACTORS[n].improvement_status === s).length;
  });
  const colors = statuses.map(s => STATUS_COLORS[s] || '#95a5a6');

  const trace = {
    type: 'pie', labels, values: counts, marker: { colors },
    textinfo: 'label+percent', textposition: 'outside',
    hole: 0.4,
    hovertemplate: '%{label}<br>%{value} 因子 (%{percent})<extra></extra>',
  };
  Plotly.newPlot('status-pie', [trace], {
    margin: { t: 10, b: 10, l: 10, r: 10 }, height: 320,
    paper_bgcolor: '#1a2a3a', font: { color: '#e0e6ed', size: 11 },
    showlegend: false,
  }, { responsive: true });
}

// ── Factor List ──
let selectedFactors = [];
function renderFactorList() {
  const container = document.getElementById('factor-list');
  const filter = document.getElementById('status-filter')?.value || 'all';
  
  let filtered = FACTOR_NAMES;
  if (filter !== 'all') {
    filtered = FACTOR_NAMES.filter(n => FACTORS[n].improvement_status === filter);
  }
  // Search
  const search = document.getElementById('factor-search')?.value?.toLowerCase() || '';
  if (search) {
    filtered = filtered.filter(n =>
      n.toLowerCase().includes(search) ||
      (FACTORS[n].cn_name || '').toLowerCase().includes(search)
    );
  }

  let html = '<div style="display:flex;gap:8px;margin-bottom:8px;align-items:center;flex-wrap:wrap">';
  html += `<input id="factor-search" type="text" placeholder="搜索因子..." oninput="renderFactorList()" style="padding:4px 8px;border-radius:4px;border:1px solid #2a3a4a;background:#0f1923;color:#e0e6ed;font-size:12px;width:200px">`;
  html += `<select id="status-filter" onchange="renderFactorList()" style="padding:4px 8px;border-radius:4px;border:1px solid #2a3a4a;background:#0f1923;color:#e0e6ed;font-size:12px">`;
  html += `<option value="all">全部 (${FACTOR_NAMES.length})</option>`;
  for (const s of ['STRONG_UP','IMPROVING','RECOVERING','STABLE','WEAKENING','WEAK']) {
    const cnt = FACTOR_NAMES.filter(n => FACTORS[n].improvement_status === s).length;
    if (cnt > 0) html += `<option value="${s}">${s} (${cnt})</option>`;
  }
  html += '</select>';
  html += `<span style="font-size:12px;color:#8899aa">${filtered.length} 个因子</span>`;
  html += '</div>';

  // Header
  html += '<div class="factor-row" style="font-weight:bold;color:#8899aa;font-size:11px">';
  html += '<span class="name">因子名</span><span class="family">族</span><span style="width:40px">得分</span><span style="width:60px">状态</span><span style="flex:1">改善分数条</span><span style="text-align:right;width:60px">IC_20d</span>';
  html += '</div>';

  for (const name of filtered) {
    const f = FACTORS[name];
    const score = f.improvement_score || 0;
    const status = f.improvement_status || '';
    const color = STATUS_COLORS[status] || '#95a5a6';
    const ic20d = f.ic_mean_20d || 0;
    const icon = f.status_icon || '';
    html += `<div class="factor-row" onclick="showFactorDetail('${name}')">
      <span class="name">${(f.cn_name||name).substring(0,16)}</span>
      <span class="family">${f.family||''}</span>
      <span class="score" style="color:${color}">${score.toFixed(0)}</span>
      <span style="width:60px;font-size:11px">${icon}${status.substring(0,8)}</span>
      <div class="score-bar" style="background:#0f1923"><div style="height:100%;width:${score}%;background:${color};border-radius:3px"></div></div>
      <span style="text-align:right;width:60px;font-size:12px;color:${ic20d > 0 ? '#2ecc71' : '#e74c3c'}">${ic20d > 0 ? '+' : ''}${ic20d.toFixed(4)}</span>
    </div>`;
  }

  container.innerHTML = html;
}

// ── Factor Detail Modal ──
function showFactorDetail(name) {
  const f = FACTORS[name];
  if (!f) return;
  
  document.getElementById('modal-title').textContent = `${f.status_icon||''} ${f.cn_name||name} (${name})`;
  
  const metrics = [
    { label: '改善得分', val: (f.improvement_score||0).toFixed(1), color: STATUS_COLORS[f.improvement_status] },
    { label: '状态', val: f.improvement_status || '-', color: STATUS_COLORS[f.improvement_status] },
    { label: 'IC_20d', val: (f.ic_mean_20d||0).toFixed(4), color: (f.ic_mean_20d||0) > 0 ? '#2ecc71' : '#e74c3c' },
    { label: 'IC_5d', val: (f.ic_mean_5d||0).toFixed(4), color: '#3498db' },
    { label: '速度5d', val: (f.ic_velocity_5d||0).toFixed(4), color: (f.ic_velocity_5d||0) > 0 ? '#2ecc71' : '#e74c3c' },
    { label: '速度10d', val: (f.ic_velocity_10d||0).toFixed(4), color: '#3498db' },
    { label: '趋势5d', val: (f.ic_trend_5d||0).toFixed(4), color: '#9b59b6' },
    { label: '趋势20d', val: (f.ic_trend_20d||0).toFixed(4), color: '#9b59b6' },
    { label: '族', val: f.family || '-', color: '#8899aa' },
    { label: '恢复信号', val: (f.recovery_signal||0).toFixed(1), color: '#9b59b6' },
  ];
  
  document.getElementById('modal-metrics').innerHTML = metrics.map(m =>
    `<div class="metric-item"><div class="val" style="color:${m.color}">${m.val}</div><div class="lbl">${m.label}</div></div>`
  ).join('');
  
  // ---- IC time series ----
  const icDates = f.ic_series_dates || [];
  const icValues = f.ic_series_values || [];
  const haveIcData = icDates.length > 0;

  const traces = [];
  if (haveIcData) {
    traces.push({
      type: 'scatter', mode: 'lines',
      x: icDates, y: icValues,
      name: '日度IC',
      line: { color: '#3498db', width: 1 },
    });
    if (icValues.length >= 20) {
      const ma20 = [];
      for (let i = 0; i < icValues.length; i++) {
        if (i < 19) { ma20.push(null); }
        else {
          let sum = 0;
          for (let j = i-19; j <= i; j++) sum += icValues[j];
          ma20.push(sum / 20);
        }
      }
      traces.push({
        type: 'scatter', mode: 'lines',
        x: icDates, y: ma20,
        name: 'MA20',
        line: { color: '#f39c12', width: 2 },
      });
    }
    traces.push({
      type: 'scatter', mode: 'lines',
      x: [icDates[0], icDates[icDates.length-1]],
      y: [0, 0],
      name: '零轴',
      line: { color: '#e74c3c', width: 1, dash: 'dash' },
    });
  } else {
    traces.push({
      type: 'scatter', mode: 'lines',
      x: [1,2,3,4,5,6,7,8,9,10],
      y: [0,0,0,0,0,0,0,0,0,0],
      line: { color: '#3498db' },
    });
  }

  Plotly.newPlot('modal-ic-chart', traces, {
    title: { text: haveIcData ?
      'IC时间序列 (' + icDates[0] + ' ~ ' + icDates[icDates.length-1] + ')' :
      'IC时间序列 (无完整数据)', font: { color: '#8899aa', size: 12 } },
    height: 250,
    paper_bgcolor: '#0f1923', plot_bgcolor: '#0f1923',
    font: { color: '#8899aa', size: 11 },
    legend: { orientation: 'h', y: 1.1, font: { color: '#8899aa', size: 10 } },
    margin: { t: 40, b: 30, l: 40, r: 20 },
    xaxis: { gridcolor: '#1a2a3a', zeroline: false },
    yaxis: { gridcolor: '#1a2a3a', zeroline: false, tickformat: '.3f' },
    hovermode: 'x unified',
  }, { responsive: true });
  
  document.getElementById('detail-modal').classList.add('show');
}

function closeModal() {
  document.getElementById('detail-modal').classList.remove('show');
}

// ── Cross-pool comparison ──
function renderCrossPool() {
  const cp = DATA.cross_pool_comparison;
  if (!cp) return;
  
  const container = document.getElementById('cross-pool');
  if (!container) {
    // inject after header
    const h = document.getElementById('header');
    const div = document.createElement('div');
    div.id = 'cross-pool';
    div.className = 'chart-box';
    div.style.marginBottom = '20px';
    h.parentNode.insertBefore(div, h.nextSibling);
  }
  
  let html = `<h3>🌐 跨池对比: ${cp.pools.join(' vs ')} (公共因子: ${cp.n_common_factors})</h3>`;
  html += '<div class="stat-row" style="margin:8px 0">';
  for (const p of cp.pools) {
    const s = cp.summary[p] || {};
    html += `<div class="stat-card" style="min-width:100px;padding:10px 16px"><div class="num" style="font-size:20px">${s.improving||0}</div><div class="label">${p} 改善</div></div>`;
  }
  html += '</div>';
  
  // Disagreement table
  const disagree = cp.factor_agreement?.slice(0, 5) || [];
  if (disagree.length > 0) {
    html += '<div style="margin-top:8px"><b>跨池分歧最大的因子:</b></div>';
    for (const d of disagree) {
      const scores = cp.pools.map(p => `${p}=${d.scores[p]?.toFixed(0) || '-'}`).join('  ');
      html += `<div style="font-size:12px;padding:4px 8px;display:flex;gap:12px;border-bottom:1px solid #0f1923">
        <span style="width:160px">${d.cn_name}</span>
        <span style="color:#9b59b6">一致性:${d.agreement.toFixed(3)}</span>
        <span style="color:#8899aa">${scores}</span>
      </div>`;
    }
  }
  
  document.getElementById('cross-pool').innerHTML = html;
}

// ── Cross-pool chart ──
function renderCrossPoolChart() {
  const cp = DATA.cross_pool_comparison;
  if (!cp || cp.pools.length < 2) return;
  
  // Build grouped bar chart for top factors across pools
  const common = cp.factor_agreement?.slice(0, 15) || [];
  if (common.length === 0) return;
  
  const factorLabels = common.map(d => d.cn_name.substring(0, 12));
  const traces = cp.pools.map((p, i) => ({
    type: 'bar', name: p,
    x: factorLabels,
    y: common.map(d => d.scores[p] || 0),
    marker: { color: FAMILY_COLORS[i % FAMILY_COLORS.length] },
  }));
  
  Plotly.newPlot('cross-pool-chart', traces, {
    barmode: 'group', height: 300,
    margin: { b: 80, l: 40, r: 20, t: 10 },
    paper_bgcolor: '#1a2a3a', plot_bgcolor: '#1a2a3a',
    font: { color: '#e0e6ed', size: 11 },
    yaxis: { title: 'Improvement Score' },
  }, { responsive: true });
}

// ── Init ──
function init() {
  renderHeader();
  renderStats();
  renderBars();
  renderFamilyChart();
  renderStatusPie();
  renderFactorList();
  renderCrossPool();
  
  // Cross-pool chart container
  const cp = DATA.cross_pool_comparison;
  if (cp && cp.pools.length >= 2) {
    const grid3 = document.createElement('div');
    grid3.className = 'grid-2';
    grid3.innerHTML = '<div class="chart-box" id="cross-pool-chart-box"><h3>🌐 跨池改善得分对比</h3><div id="cross-pool-chart"></div></div><div class="chart-box"><h3>🍩 跨池分布</h3><div id="cross-pool-pie"></div></div>';
    document.querySelector('.grid-2').after(grid3);
    renderCrossPoolChart();
    
    // Cross-pool pie
    const trace = cp.pools.map((p, i) => {
      const s = cp.summary[p] || {};
      return {
        type: 'pie', name: p,
        labels: ['改善', '衰减', '恢复'],
        values: [s.improving||0, s.weakening||0, s.recovering||0],
        domain: { row: 0, column: i },
        title: { text: p, font: { color: '#e0e6ed', size: 11 } },
        marker: { colors: ['#2ecc71','#e74c3c','#9b59b6'] },
        hole: 0.4,
      };
    });
    Plotly.newPlot('cross-pool-pie', trace, {
      grid: { rows: 1, columns: cp.pools.length },
      paper_bgcolor: '#1a2a3a', font: { color: '#e0e6ed', size: 10 },
      height: 280,
    }, { responsive: true });
  }
  
  // Close modal on background click
  document.getElementById('detail-modal').addEventListener('click', function(e) {
    if (e.target === this) closeModal();
  });
}

document.addEventListener('DOMContentLoaded', init);
</script>
</body>
</html>
"""


def generate_dashboard(report_path: Path, output_path: Path):
    """Read report JSON and generate standalone HTML dashboard"""
    print(f"[加载] 报告: {report_path}")
    with open(report_path) as f:
        report = json.load(f)

    # Embed report data into HTML
    report_json_str = json.dumps(report, ensure_ascii=False, indent=None)
    html = HTML_TEMPLATE.replace("const REPORT = REPORT_DATA;", f"const REPORT = {report_json_str};")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[完成] HTML仪表板: {output_path}")
    print(f"       在浏览器中打开此文件查看交互式图表")

    return output_path


def serve_dashboard(html_path: Path, port: int = 8080):
    """Serve the dashboard with a simple HTTP server"""
    import os
    os.chdir(html_path.parent)

    handler = SimpleHTTPRequestHandler

    print(f"[服务] 启动 HTTP 服务于 http://localhost:{port}")
    print(f"       Ctrl+C 停止服务")
    webbrowser.open(f"http://localhost:{port}/{html_path.name}")

    server = HTTPServer(("0.0.0.0", port), handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[服务] 已停止")
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description="Generate HTML Dashboard for Factor Improvement")
    parser.add_argument("--from-report", default=str(REPORT_PATH), help="输入JSON报告路径")
    parser.add_argument("--output", default=str(OUT_DIR / "dashboard.html"), help="输出HTML路径")
    parser.add_argument("--port", type=int, default=0, help="HTTP服务端口 (0=不启动服务)")
    args = parser.parse_args()

    report_path = Path(args.from_report)
    output_path = Path(args.output)

    if not report_path.exists():
        print(f"[错误] 报告不存在: {report_path}")
        print(f"  请先运行: python factor/daily_improvement_detector.py")
        return

    dashboard_path = generate_dashboard(report_path, output_path)

    if args.port:
        serve_dashboard(dashboard_path, args.port)


if __name__ == "__main__":
    main()
