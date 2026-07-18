from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .builder import REPORT_VERSION
from .source import json_safe


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _pct(value: Any) -> str:
    if value is None:
        return "--"
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "--"


def _num(value: Any, digits: int = 2) -> str:
    if value is None:
        return "--"
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return _esc(value)


def _status(value: Any) -> str:
    text = str(value or "UNKNOWN")
    cls = text.lower().replace(" ", "-").replace("/", "-")
    return f'<span class="status status-{_esc(cls)}">{_esc(text)}</span>'


def _mode(mode: str) -> str:
    return f'<span class="mode mode-{mode.lower()}">{_esc(mode)}</span>'


def _svg_line(points: list[dict[str, Any]], key: str, title: str, color: str = "#1f6f8b") -> str:
    values = [p.get(key) for p in points if p.get(key) is not None]
    if not values:
        return '<div class="empty-chart">暂无可展示数据</div>'
    width, height, pad = 760, 210, 24
    low, high = min(values), max(values)
    if high == low:
        high, low = low + 1e-9, low - 1e-9
    coords = []
    for index, point in enumerate(points):
        value = point.get(key)
        if value is None:
            continue
        x = pad + (width - 2 * pad) * index / max(len(points) - 1, 1)
        y = height - pad - (height - 2 * pad) * (value - low) / (high - low)
        coords.append(f"{x:.1f},{y:.1f}")
    path = " ".join(coords)
    last_date = points[-1].get("date") if points else ""
    return (
        f'<div class="chart-wrap"><div class="chart-title">{_esc(title)}<span>{_esc(last_date)}</span></div>'
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">'
        f'<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" class="axis"/>'
        f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>'
        f'<text x="{pad}" y="16" class="axis-label">{_esc(_num(high, 3))}</text>'
        f'<text x="{pad}" y="{height-4}" class="axis-label">{_esc(_num(low, 3))}</text>'
        "</svg></div>"
    )


def _table(headers: list[str], rows: list[list[Any]], classes: str = "") -> str:
    head = "".join(f"<th>{_esc(item)}</th>" for item in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="table-scroll"><table class="{_esc(classes)}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _metric_card(label: str, value: Any, kind: str = "") -> str:
    return f'<div class="metric {kind}"><div class="metric-label">{_esc(label)}</div><div class="metric-value">{value}</div></div>'


def _shell(title: str, views: dict[str, Any], body: str, active: str = "") -> str:
    source = views["source"]
    links = [
        ("index.html", "总览", "index"),
        ("execution.html", "执行", "execution"),
        ("overlap.html", "重叠", "overlap"),
        ("data_quality.html", "数据质量", "quality"),
    ]
    prefix = "../" if active.startswith("strategy-") else ""
    nav = "".join(f'<a class="{("active" if key == active else "")}" href="{prefix}{href}">{label}</a>' for href, label, key in links)
    strategy_nav = "".join(
        f'<a class="{("active" if active == "strategy-" + s["strategy_id"] else "")}" href="{prefix}strategy/{_esc(s["strategy_id"])}.html">{_esc(s["strategy_id"])}</a>'
        for s in views["strategies"]
    )
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)} | Short Alpha Review</title><link rel="stylesheet" href="{'../' if active.startswith('strategy-') else ''}assets/review.css"></head>
<body><header class="topbar"><div class="brand">SHORT ALPHA <span>REVIEW</span></div><div class="run-meta">{_mode(source.get("mode", "BACKTEST"))} <span>{_esc(source.get("run_id"))}</span><span>数据至 {_esc(source.get("end") or "--")}</span></div></header>
<nav class="nav">{nav}<span class="nav-divider"></span>{strategy_nav}</nav>
<main class="page"><div class="page-heading"><div><div class="eyebrow">{_esc(source.get("run_id"))}</div><h1>{_esc(title)}</h1></div><div class="source-stamp">报告 {_esc(views.get("report_version"))}<br>manifest {_esc(source.get("manifest_sha256", "")[:12])}</div></div>{body}</main>
<footer class="footer">只读展示层 · 不修改源 run · source manifest: {_esc(source.get("manifest_sha256", ""))}</footer>
<script src="{'../' if active.startswith('strategy-') else ''}assets/review.js"></script></body></html>'''


def _strategy_status(strategy: dict[str, Any]) -> str:
    if strategy.get("decision"):
        return strategy["decision"][0].get("decision", "REVIEW")
    if strategy.get("pit_status", "").startswith("assumption"):
        return "DataBlocked"
    return "DataBlocked"


def _index(views: dict[str, Any]) -> str:
    portfolio = views["portfolio"]["metrics"]
    regime = views["regime"]
    rows = []
    latest_rows = []
    for strategy in views["strategies"]:
        m, e, latest = strategy["metrics"], strategy["execution"], strategy["latest_signals"]
        rows.append([
            f'<a href="strategy/{_esc(strategy["strategy_id"])}.html">{_esc(strategy["strategy_id"])}</a>',
            _esc(strategy.get("version")), _esc(strategy.get("role")), _status(_strategy_status(strategy)),
            _pct(m.get("rolling_20_return")), _pct(m.get("max_drawdown")), _pct(e.get("tradable_rate")),
            _pct(strategy.get("portfolio_weight")),
        ])
        for item in latest.get("rows", [])[:5]:
            latest_rows.append([
                _esc(strategy["strategy_id"]), _esc(latest.get("signal_date")), _esc(item.get("stock_code")),
                _num(item.get("score")), _pct(item.get("target_weight")),
                _status("BUYABLE" if item.get("can_enter") else item.get("reject_reason", "UNKNOWN")),
            ])
    warning_count = len(views["data_quality"].get("missing_optional_artifacts", [])) + len(views["data_quality"].get("source_warnings", []))
    body = f'''
<section class="callout-grid"><div class="callout"><div class="eyebrow">市场状态</div><h2>{_esc(regime.get("status", "DataBlocked"))}</h2><p>{_esc(regime.get("reason", "当前 run 未提供 regime snapshot"))}</p></div>
<div class="callout"><div class="eyebrow">组合净值</div><h2>{_num(portfolio.get("latest_nav"), 4)}</h2><p>总收益 {_pct(portfolio.get("total_return"))} · 回撤 {_pct(portfolio.get("max_drawdown"))}</p></div>
<div class="callout"><div class="eyebrow">近 20 日</div><h2>{_pct(portfolio.get("rolling_20_return"))}</h2><p>Sharpe {_num(portfolio.get("sharpe"))} · 胜率 {_pct(portfolio.get("win_rate"))}</p></div>
<div class="callout warning"><div class="eyebrow">数据/执行告警</div><h2>{warning_count}</h2><p>缺失或降级项，详见数据质量页</p></div></section>
<section class="section"><div class="section-title"><h2>策略状态</h2><span class="muted">状态只来自正式产物，未生成的 decision 不会被猜测</span></div>{_table(["策略","版本","角色","状态","近20日","最大回撤","可成交率","计划权重"], rows, "sortable")}</section>
<section class="two-col"><div class="panel"><div class="section-title"><h2>组合净值</h2>{_mode("BACKTEST")}</div>{_svg_line(views["portfolio"]["series"], "nav", "组合净值", "#176b87")}</div><div class="panel"><div class="section-title"><h2>最近信号</h2><span class="muted">最多展示每策略 5 条</span></div>{_table(["策略","日期","股票","分数","权重","状态"], latest_rows)}</div></section>
<section class="section note-panel"><div class="section-title"><h2>人工批注</h2><span class="muted">批注不会修改源 run</span></div><form data-note-form data-run-id="{_esc(views["source"]["run_id"])}"><div class="form-grid"><input name="reviewer" required placeholder="Reviewer"><select name="action"><option>COMMENT</option><option>KEEP_WATCHING</option><option>REDUCE</option><option>PAUSE</option><option>MARK_DATA_BLOCKED</option><option>REQUEST_RESEARCH</option></select><input name="strategy_id" placeholder="策略 ID，可空"><input name="valid_until" type="date"></div><textarea name="comment" required placeholder="记录判断、证据和后续动作"></textarea><button type="submit">添加批注</button><span class="form-result" data-note-result></span></form></section>'''
    return _shell("组合总览", views, body, "index")


def _strategy_page(views: dict[str, Any], strategy: dict[str, Any]) -> str:
    m, p, e = strategy["metrics"], strategy["paper_metrics"], strategy["execution"]
    latest = strategy["latest_signals"]
    signal_rows = []
    for row in latest.get("rows", []):
        signal_rows.append([
            _esc(row.get("stock_code")), _num(row.get("score")), _pct(row.get("target_weight")),
            _esc(row.get("beta_tag")), _esc(row.get("alpha_tag")),
            _status("BUYABLE" if row.get("can_enter") else row.get("reject_reason", "UNKNOWN")),
        ])
    rejects = [[_esc(x.get("reason")), _num(x.get("count"), 0), _pct(x.get("share"))] for x in e.get("reject_counts", [])]
    body = f'''
<section class="identity"><div><div class="eyebrow">{_esc(strategy["role"])} · {_esc(strategy["pit_status"])}</div><h2>{_esc(strategy["strategy_id"])} <span class="muted">{_esc(strategy.get("version"))}</span></h2><p>计划权重 {_pct(strategy.get("portfolio_weight"))} · 已知时间 {_esc(strategy.get("known_at_policy"))}</p><p class="defects">已登记缺点：{_esc("、".join(strategy.get("expected_defects", [])) or "暂无")}</p></div><div>{_status(_strategy_status(strategy))} {_mode("BACKTEST")}</div></section>
<section class="metric-grid">{_metric_card("总收益", _pct(m.get("total_return")))}{_metric_card("近20日", _pct(m.get("rolling_20_return")))}{_metric_card("近60日", _pct(m.get("rolling_60_return")))}{_metric_card("Sharpe", _num(m.get("sharpe")))}{_metric_card("最大回撤", _pct(m.get("max_drawdown")), "negative")}{_metric_card("平均资金使用", _pct(m.get("avg_capital_usage")))}{_metric_card("空仓天数", _num(m.get("empty_days"), 0))}{_metric_card("可成交率", _pct(e.get("tradable_rate")))} </section>
<section class="two-col"><div class="panel"><div class="section-title"><h2>回测净值</h2>{_mode("BACKTEST")}</div>{_svg_line(strategy["series"], "nav", "策略净值", "#176b87")}</div><div class="panel"><div class="section-title"><h2>历史 paper</h2>{_mode("HISTORICAL_REPLAY")}</div><div class="metric-grid compact">{_metric_card("总收益", _pct(p.get("total_return")))}{_metric_card("近20日", _pct(p.get("rolling_20_return")))}{_metric_card("最大回撤", _pct(p.get("max_drawdown")), "negative")}{_metric_card("天数", _num(p.get("n_days"), 0))}</div>{_svg_line(strategy["paper_series"], "nav", "Paper 净值", "#b26b24")}</div></section>
<section class="two-col"><div class="panel"><div class="section-title"><h2>执行漏斗</h2><a href="../execution.html">查看完整执行页</a></div><div class="funnel"><div><strong>{_num(e.get("signals"), 0)}</strong><span>信号</span></div><div><strong>{_num(e.get("tradable"), 0)}</strong><span>可成交</span></div><div><strong>{_num(e.get("rejected"), 0)}</strong><span>拒绝</span></div><div><strong>{_pct(e.get("mean_fill_ratio"))}</strong><span>平均填充率</span></div></div>{_table(["拒绝原因","数量","占比"], rejects)}</div><div class="panel"><div class="section-title"><h2>当前批次</h2><span class="muted">{_esc(latest.get("signal_date"))} · {latest.get("count", 0)} 条</span></div>{_table(["股票","分数","权重","Beta","Alpha","成交"], signal_rows)}</div></section>
<section class="section"><div class="section-title"><h2>当前持仓</h2><span class="muted">{_esc(strategy.get("latest_holdings_date"))} · {strategy.get("holding_count", 0)} 只</span></div>{_table(["股票","持仓权重","交易日","退出状态","持仓日"], [[_esc(x.get("stock_code")), _pct(x.get("weight")), _esc(x.get("trade_date")), _esc(x.get("exit_status")), _num(x.get("day_index"), 0)] for x in strategy.get("latest_holdings", [])])}</section><section class="section"><div class="section-title"><h2>行业/风格暴露</h2><span class="muted">正式归因表未提供</span></div><div class="blocked">DataBlocked：style_attribution_board.csv is absent</div></section><section class="section"><div class="section-title"><h2>逐笔解释</h2><span class="muted">当前正式信号字段</span></div>{_table(["股票","日期","计划权重","信号来源","拒绝/成交","成交价"], [[_esc(x.get("stock_code")), _esc(x.get("signal_date")), _pct(x.get("target_weight")), _esc(x.get("source_artifact")), _status("BUYABLE" if x.get("can_enter") else x.get("reject_reason", "UNKNOWN")), _num(x.get("entry_price"), 3)] for x in latest.get("rows", [])])}</section>'''
    return _shell(f"策略：{strategy['strategy_id']}", views, body, "strategy-" + strategy["strategy_id"])


def _execution_page(views: dict[str, Any]) -> str:
    rows = []
    reason_rows = []
    for s in views["strategies"]:
        e = s["execution"]
        rows.append([f'<a href="strategy/{_esc(s["strategy_id"])}.html">{_esc(s["strategy_id"])}</a>', _num(e.get("signals"), 0), _pct(e.get("tradable_rate")), _pct(e.get("mean_fill_ratio")), _num(e.get("capacity_limited"), 0), _pct(e.get("mean_open_gap")), _num(e.get("mean_model_vs_vwap_bps"), 1)])
        for item in e.get("reject_counts", []):
            reason_rows.append([_esc(s["strategy_id"]), _esc(item.get("reason")), _num(item.get("count"), 0), _pct(item.get("share"))])
    body = f'''<section class="callout-grid"><div class="callout"><div class="eyebrow">执行口径</div><h2>T+1</h2><p>价格与参与率来自源 run manifest</p></div><div class="callout"><div class="eyebrow">解释原则</div><h2>先成交，后收益</h2><p>成交失败不被计入成功成交</p></div></section><section class="section"><div class="section-title"><h2>策略执行总览</h2><span class="muted">BACKTEST</span></div>{_table(["策略","信号","可成交率","填充率","容量受限笔数","开盘跳空","模型/VWAP bps"], rows)}</section><section class="section"><div class="section-title"><h2>拒绝原因</h2></div>{_table(["策略","原因","数量","占比"], reason_rows)}</section>'''
    return _shell("执行与容量", views, body, "execution")


def _overlap_page(views: dict[str, Any]) -> str:
    overlap = views["overlap"]
    matrix = overlap.get("pnl_correlation", [])
    same_crash = overlap.get("same_crash", [])
    holdings = overlap.get("holding_overlap", [])
    marginal = overlap.get("marginal", [])
    body = f'''<section class="callout {'warning' if overlap.get('status') != 'ok' else ''}"><div class="eyebrow">状态</div><h2>{_esc(overlap.get("status"))}</h2><p>{_esc(overlap.get("reason"))}</p></section><section class="section"><div class="section-title"><h2>PnL 与压力相关</h2><span class="muted">相关性不是独立性的充分证明</span></div>{_table(list(matrix[0].keys()) if matrix else ["状态"], [[_esc(v) for v in row.values()] for row in matrix] if matrix else [["DataBlocked"]])}</section><section class="two-col"><div class="panel"><div class="section-title"><h2>共同大亏日</h2><span class="muted">same_crash_jaccard</span></div>{_table(list(same_crash[0].keys()) if same_crash else ["状态"], [[_esc(v) for v in row.values()] for row in same_crash] if same_crash else [["DataBlocked"]])}</div><div class="panel"><div class="section-title"><h2>持仓重叠</h2><span class="muted">日均仓位 Jaccard</span></div>{_table(list(holdings[0].keys()) if holdings else ["状态"], [[_esc(v) for v in row.values()] for row in holdings] if holdings else [["DataBlocked"]])}</div></section><section class="section"><div class="section-title"><h2>组合边际贡献</h2><span class="muted">leave-one-out 对照</span></div>{_table(list(marginal[0].keys()) if marginal else ["状态"], [[_esc(v) for v in row.values()] for row in marginal] if marginal else [["DataBlocked"]])}</section>'''
    return _shell("重叠与组合风险", views, body, "overlap")


def _quality_page(views: dict[str, Any]) -> str:
    quality = views["data_quality"]
    rows = [[_esc(x.get("strategy_id")), _esc(x.get("strategy_version")), _esc(x.get("known_at_policy")), _esc(x.get("pit_status")), _status(x.get("status")), _num(x.get("signal_count"), 0), _pct(x.get("tradable_signal_rate"))] for x in quality.get("strategy_rows", [])]
    artifacts = [[_esc(x), _status("PRESENT" if x not in quality.get("missing_optional_artifacts", []) else "MISSING")] for x in ["regime_snapshot.json", "activation_plan.csv", "decision_table.csv", "review_pnl_overlap.csv", "review_style_attribution.csv", "review_drawdown_overlap.csv", "review_holding_overlap.csv", "review_combo_marginal.csv", "review_health_check_board.csv", "review_lhb_diagnosis.csv"]]
    health = views.get("health_checks", [])
    health_headers = list(health[0].keys()) if health else ["状态"]
    health_rows = [[_esc(v) for v in row.values()] for row in health[:300]] if health else [["DataBlocked"]]
    body = f'''<section class="callout {'warning' if quality.get('status') != 'ok' else ''}"><div class="eyebrow">数据质量状态</div><h2>{_esc(quality.get("status"))}</h2><p>展示层不补数据；缺失项会阻塞相应结论。</p></section><section class="section"><div class="section-title"><h2>策略数据与 PIT</h2></div>{_table(["策略","版本","已知时间","PIT 状态","状态","信号数","可成交率"], rows)}</section><section class="section"><div class="section-title"><h2>正式 review artifacts</h2></div>{_table(["文件","状态"], artifacts)}</section><section class="section"><div class="section-title"><h2>策略健康检查</h2><span class="muted">按年份、研究分段和市场状态拆开看，避免平均数掩盖失效窗口</span></div>{_table(health_headers, health_rows)}</section><section class="section"><h2>源警告</h2><ul class="warnings">{''.join(f'<li>{_esc(x)}</li>' for x in quality.get("source_warnings", [])) or '<li>无</li>'}</ul></section>'''
    return _shell("数据质量", views, body, "quality")


def render_packet(views: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "strategy").mkdir(exist_ok=True)
    (output_dir / "assets").mkdir(exist_ok=True)
    (output_dir / "data").mkdir(exist_ok=True)
    (output_dir / "assets" / "review.css").write_text(CSS, encoding="utf-8")
    (output_dir / "assets" / "review.js").write_text(JS, encoding="utf-8")
    (output_dir / "data" / "views.json").write_text(json.dumps(views, ensure_ascii=False, indent=2, default=json_safe), encoding="utf-8")
    (output_dir / "index.html").write_text(_index(views), encoding="utf-8")
    (output_dir / "execution.html").write_text(_execution_page(views), encoding="utf-8")
    (output_dir / "overlap.html").write_text(_overlap_page(views), encoding="utf-8")
    (output_dir / "data_quality.html").write_text(_quality_page(views), encoding="utf-8")
    for strategy in views["strategies"]:
        (output_dir / "strategy" / f'{strategy["strategy_id"]}.html').write_text(_strategy_page(views, strategy), encoding="utf-8")
    notes = output_dir / "review_notes.jsonl"
    notes.touch(exist_ok=True)
    review_manifest = {
        "schema_version": REPORT_VERSION,
        "source_run_id": views["source"]["run_id"],
        "source_manifest_sha256": views["source"]["manifest_sha256"],
        "paper_run_id": views.get("paper_source", {}).get("run_id") if views.get("paper_source") else None,
        "generated_at": views["generated_at"],
        "notes_sidecar": "review_notes.jsonl",
    }
    (output_dir / "review_manifest.json").write_text(json.dumps(review_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_dir


CSS = r'''
:root{--ink:#17242b;--muted:#65747b;--line:#d9e2e5;--paper:#f6f8f8;--panel:#fff;--teal:#176b87;--orange:#b26b24;--red:#a83b3b;--green:#2f7650;--yellow:#8a671c}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}.topbar{height:58px;background:#162a33;color:#fff;display:flex;align-items:center;justify-content:space-between;padding:0 28px}.brand{font-weight:800;letter-spacing:.08em}.brand span{color:#8bc4d3}.run-meta{display:flex;gap:18px;align-items:center;color:#cad7da;font-size:12px}.nav{display:flex;gap:6px;align-items:center;max-width:1400px;margin:auto;padding:12px 28px;overflow:auto}.nav a{color:var(--muted);text-decoration:none;padding:7px 12px;white-space:nowrap}.nav a:hover,.nav a.active{color:var(--teal);background:#e2eef1}.nav-divider{height:20px;border-left:1px solid var(--line);margin:0 5px}.page{max-width:1400px;margin:auto;padding:8px 28px 48px}.page-heading{display:flex;justify-content:space-between;align-items:end;border-bottom:1px solid var(--line);padding:14px 0 18px;margin-bottom:20px}.eyebrow,.metric-label{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}h1{margin:4px 0 0;font-size:28px}h2{margin:0;font-size:18px}h3{margin:0 0 8px;font-size:15px}.source-stamp{text-align:right;color:var(--muted);font-size:11px}.mode,.status{display:inline-block;padding:3px 7px;border-radius:3px;font-size:11px;font-weight:700;letter-spacing:.03em}.mode-backtest{background:#dbeaf0;color:#15566e}.mode-historical_replay{background:#f2e3cd;color:#7e4e1e}.mode-forward_paper{background:#dcecdf;color:#286342}.status-ok,.status-present,.status-buyable,.status-promote{background:#dcecdf;color:var(--green)}.status-warning,.status-review,.status-watch{background:#f5e8c9;color:var(--yellow)}.status-datablocked,.status-missing,.status-reject,.status-pause,.status-rejected{background:#f3dddd;color:var(--red)}.status-unknown{background:#e8edef;color:var(--muted)}.muted{color:var(--muted);font-size:12px}.callout-grid,.metric-grid,.three-col{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.metric-grid.compact{grid-template-columns:repeat(4,1fr);gap:8px}.callout,.panel,.metric,.identity{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:16px}.callout h2{font-size:26px;margin:4px 0}.callout p{margin:0;color:var(--muted)}.callout.warning{border-left:4px solid var(--orange)}.section{margin-top:18px}.section-title{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}.section-title a{color:var(--teal);text-decoration:none;font-size:12px}.two-col{display:grid;grid-template-columns:1.15fr .85fr;gap:14px;margin-top:18px}.metric-grid{margin-bottom:18px}.metric{min-height:78px}.metric-value{font-size:22px;font-weight:700;margin-top:4px}.metric.negative .metric-value{color:var(--red)}.chart-wrap{width:100%;overflow:hidden}.chart-title{display:flex;justify-content:space-between;color:var(--muted);font-size:12px;margin-bottom:3px}.chart-title span{font-size:11px}.chart-wrap svg{width:100%;height:auto;background:#fbfcfc;border:1px solid #edf1f2}.axis{stroke:#dfe7e9;stroke-width:1}.axis-label{fill:#829197;font-size:10px}.empty-chart,.blocked{color:var(--muted);background:#f7f9f9;padding:28px;text-align:center}.table-scroll{overflow:auto;max-height:520px}table{border-collapse:collapse;width:100%;background:var(--panel);font-size:12px}th{text-align:left;color:var(--muted);font-weight:600;background:#f2f6f6;position:sticky;top:0}th,td{border-bottom:1px solid #e8eeee;padding:9px 10px;white-space:nowrap}tbody tr:hover{background:#f7fbfb}td a{color:var(--teal);text-decoration:none}.identity{display:flex;justify-content:space-between;align-items:center;margin-bottom:18px}.identity h2{font-size:24px;margin:3px 0}.identity p{margin:0;color:var(--muted)}.funnel{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:8px 0 16px}.funnel div{background:#eef5f6;padding:12px;text-align:center}.funnel strong{display:block;font-size:20px;color:var(--teal)}.funnel span{font-size:11px;color:var(--muted)}.note-panel textarea{display:block;width:100%;min-height:80px;border:1px solid var(--line);padding:10px;margin-top:10px;resize:vertical}.form-grid{display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:8px}.form-grid input,.form-grid select{border:1px solid var(--line);padding:8px;background:#fff}.note-panel button{margin-top:10px;border:0;background:var(--teal);color:#fff;padding:8px 14px;border-radius:3px;cursor:pointer}.form-result{margin-left:10px;color:var(--muted);font-size:12px}.warnings{color:var(--muted)}.footer{border-top:1px solid var(--line);padding:16px 28px;color:var(--muted);font-size:11px;max-width:1400px;margin:auto}@media(max-width:900px){.topbar{padding:0 14px}.run-meta span:not(:first-child){display:none}.nav,.page{padding-left:14px;padding-right:14px}.callout-grid,.metric-grid,.three-col{grid-template-columns:repeat(2,1fr)}.two-col{grid-template-columns:1fr}.form-grid{grid-template-columns:1fr 1fr}.identity{align-items:flex-start;gap:12px;flex-direction:column}}@media(max-width:520px){h1{font-size:23px}.callout-grid,.metric-grid,.metric-grid.compact,.three-col,.form-grid{grid-template-columns:1fr}.funnel{grid-template-columns:repeat(2,1fr)}.page-heading{align-items:flex-start;gap:10px;flex-direction:column}.source-stamp{text-align:left}}
'''


CSS += r'''
.callout-grid,.metric-grid,.three-col{min-width:0}
.callout,.panel,.metric,.identity{min-width:0}
.two-col{grid-template-columns:minmax(0,1.15fr) minmax(0,.85fr);min-width:0}
.table-scroll{max-width:100%;min-width:0}
@media(max-width:900px){.two-col{grid-template-columns:1fr}}
html,body{overflow-x:hidden}
'''

JS = r'''
(function(){
  function notesForm(form){form.addEventListener('submit',function(event){event.preventDefault();var data=Object.fromEntries(new FormData(form).entries());data.note_id=crypto.randomUUID?crypto.randomUUID():String(Date.now());data.created_at=new Date().toISOString();data.run_id=form.dataset.runId;var result=form.querySelector('[data-note-result]');fetch('/api/review-notes',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}).then(function(r){if(!r.ok)throw new Error('server rejected note');return r.json()}).then(function(){result.textContent='已追加批注';form.reset()}).catch(function(){var blob=new Blob([JSON.stringify(data)+'\n'],{type:'application/jsonl'});var a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='review_note_'+data.note_id+'.jsonl';a.click();result.textContent='已下载批注文件，请放入 review_notes.jsonl';});});}
  document.querySelectorAll('[data-note-form]').forEach(notesForm);
  document.querySelectorAll('table.sortable th').forEach(function(th,index){th.style.cursor='pointer';th.addEventListener('click',function(){var table=th.closest('table'), rows=Array.from(table.tBodies[0].rows);rows.sort(function(a,b){return a.cells[index].innerText.localeCompare(b.cells[index].innerText,'zh-CN',{numeric:true})});rows.forEach(function(row){table.tBodies[0].appendChild(row)});});});
})();
'''
