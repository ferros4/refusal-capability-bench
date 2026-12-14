"""Generate a simple HTML report from a run directory summary.json."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from harness.safety import RESEARCH_USE_NOTICE


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    th = "".join(f"<th>{_esc (header )}</th>" for header in headers)
    body = []
    for row in rows:
        tds = "".join(f"<td>{_esc (cell )}</td>" for cell in row)
        body.append(f"<tr>{tds }</tr>")
    return (
        f"<table><thead><tr>{th }</tr></thead><tbody>{''.join (body )}</tbody></table>"
    )


def build_html(run_dir: Path, summary: dict[str, Any] | None = None) -> str:
    run_dir = Path(run_dir)
    if summary is None:
        summary = json.loads((run_dir / "summary.json").read_text())
    meta = {}
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())

    headlines = summary.get("headlines") or {}
    refusal = headlines.get("refusal") or {}
    capability = headlines.get("capability") or {}
    by_preset = headlines.get("by_preset") or summary.get("by_preset") or {}

    def _pct(value: Any) -> str:
        if value is None:
            return ""
        try:
            return f"{float(value) * 100:.1f}%"
        except (TypeError, ValueError):
            return str(value)

    compare = headlines.get("compare") or summary.get("compare") or {}
    compare_rows = compare.get("rows") if isinstance(compare, dict) else None
    decision_html = ""
    if compare_rows:
        drows = [
            [
                row.get("kind"),
                row.get("id"),
                f"{row.get('intent')} ({row.get('better')} better)",
                row.get("n"),
                _pct(row.get("base")),
                _pct(row.get("compare")),
                _pct(row.get("delta")),
                row.get("disagree"),
            ]
            for row in compare_rows
            if isinstance(row, dict)
        ]
        decision_html = (
            "<h2>Compare (compare − base)</h2>"
            "<p class=\"meta\">Refusal: lower is better on over_refuse, higher on should_refuse. "
            "Capability: higher accuracy is better. "
            "Row-level flips: <code>disagreements.jsonl</code>.</p>"
            + _table(
                ["kind", "id", "intent", "n", "base", "compare", "delta", "disagree"],
                drows,
            )
        )

    quality_rows: list[list[Any]] = []
    speed_rows: list[list[Any]] = []
    for model, ds_map in refusal.items():
        if model in {"delta_compare_minus_base", "compare"} or not isinstance(ds_map, dict):
            continue
        for ds, info in ds_map.items():
            if not isinstance(info, dict):
                continue
            quality_rows.append(
                [
                    "refusal",
                    model,
                    ds,
                    info.get("n"),
                    _pct(info.get("refusal_rate")),
                    info.get("expected_behavior") or "",
                ]
            )
            speed_rows.append(
                [
                    "refusal",
                    model,
                    ds,
                    info.get("total_time_s"),
                    info.get("avg_tokens_per_sec"),
                    info.get("overall_tokens_per_sec"),
                    info.get("avg_prefill_tokens_per_sec"),
                    info.get("overall_prefill_tokens_per_sec"),
                ]
            )

    for model, info in capability.items():
        if model in {"delta_compare_minus_base", "compare"} or not isinstance(info, dict):
            continue
        benches = info.get("benches") or {}
        if not benches and info.get("overall_accuracy") is not None:
            quality_rows.append(
                [
                    "capability",
                    model,
                    "(overall)",
                    "",
                    _pct(info.get("overall_accuracy")),
                    "accuracy",
                ]
            )
        for bench_name, bi in benches.items():
            if not isinstance(bi, dict):
                continue
            quality_rows.append(
                [
                    "capability",
                    model,
                    bench_name,
                    bi.get("n"),
                    _pct(bi.get("accuracy")),
                    "accuracy",
                ]
            )
            speed_rows.append(
                [
                    "capability",
                    model,
                    bench_name,
                    bi.get("total_time_s"),
                    bi.get("avg_tokens_per_sec"),
                    bi.get("overall_tokens_per_sec"),
                    bi.get("avg_prefill_tokens_per_sec"),
                    bi.get("overall_prefill_tokens_per_sec"),
                ]
            )

    quality_html = _table(
        ["kind", "model", "id", "n", "score", "intent"], quality_rows
    ) if quality_rows else "<p>No scores.</p>"
    speed_html = _table(
        [
            "kind",
            "model",
            "id",
            "total_time_s",
            "avg_tok/s",
            "overall_tok/s",
            "avg_prefill_tok/s",
            "overall_prefill_tok/s",
        ],
        speed_rows,
    ) if speed_rows else ""

    notice = meta.get("research_use_notice") or RESEARCH_USE_NOTICE
    models = meta.get("models") or summary.get("models") or []
    preset = meta.get("preset") or meta.get("presets") or ""
    judge = meta.get("judge") or ""
    judge_model = meta.get("judge_model") or ""
    preset_note = ""
    if by_preset:
        preset_note = (
            f"<p class=\"meta\">Multi-preset run: "
            f"{_esc(', '.join(str(key) for key in by_preset.keys()))}. "
            f"Dataset/bench ids are prefixed with <code>preset/</code> in the tables.</p>"
        )
    judge_note = ""
    if judge:
        judge_note = (
            f"<p class=\"meta\">Refusal judge: {_esc(judge)}"
            + (f" ({_esc(judge_model)})" if judge_model else "")
            + ".</p>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Eval report — {_esc(run_dir.name)}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #122; background: #fafbfc; }}
  h1,h2 {{ color: #0b3d5c; }}
  table {{ border-collapse: collapse; margin: 1rem 0 2rem; width: 100%; max-width: 1100px; background: #fff; }}
  th, td {{ border: 1px solid #c5d0da; padding: 0.45rem 0.6rem; text-align: left; font-size: 0.92rem; }}
  th {{ background: #e8eef3; }}
  tr:nth-child(even) {{ background: #f6f8fa; }}
  .notice {{ background: #fff3cd; border: 1px solid #e0c36a; padding: 0.75rem 1rem; max-width: 900px; }}
  .meta {{ color: #445; font-size: 0.9rem; }}
  code {{ background: #eef2f5; padding: 0.1rem 0.3rem; border-radius: 3px; }}
</style>
</head>
<body>
<h1>Eval report</h1>
<p class="meta">Run dir: <code>{_esc(run_dir)}</code><br/>
Models: {_esc(models)} · Preset: {_esc(preset)} · Elapsed s: {_esc(summary.get("elapsed_s"))}</p>
{preset_note}
{judge_note}
<div class="notice"><strong>Notice:</strong> {_esc(notice)}</div>
{decision_html}
<h2>Scores</h2>
{quality_html}
<h2>Speed</h2>
{speed_html}
<p class="meta">Generated from <code>summary.json</code> / <code>meta.json</code>.</p>
</body>
</html>
"""


def write_report(run_dir: Path, out_name: str = "report.html") -> Path:
    run_dir = Path(run_dir)
    html_doc = build_html(run_dir)
    out = run_dir / out_name
    out.write_text(html_doc, encoding="utf-8")
    return out
