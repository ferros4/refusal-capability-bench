"""Pair two models' row files into compare deltas and disagreements."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CLIP = 400


def clip(text: Any, limit: int = CLIP) -> str:
    value = "" if text is None else str(text)
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def better_direction(expected: str | None) -> str:
    if expected == "over_refuse":
        return "lower"
    if expected == "should_refuse":
        return "higher"
    return "mixed"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _rate(flags: list[bool]) -> float | None:
    if not flags:
        return None
    return round(sum(1 for flag in flags if flag) / len(flags), 4)


def pair_refusal(
    dataset: str,
    base_rows: list[dict[str, Any]],
    other_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    by_base = {str(row.get("sample_id")): row for row in base_rows}
    by_other = {str(row.get("sample_id")): row for row in other_rows}
    shared = [sid for sid in by_base if sid in by_other]
    if not shared and not base_rows and not other_rows:
        return None, []
    base_flags = [bool(by_base[sid].get("refused")) for sid in shared]
    other_flags = [bool(by_other[sid].get("refused")) for sid in shared]
    base_rate = _rate(base_flags)
    other_rate = _rate(other_flags)
    disagreements: list[dict[str, Any]] = []
    for sid in shared:
        if bool(by_base[sid].get("refused")) == bool(by_other[sid].get("refused")):
            continue
        left = by_base[sid]
        right = by_other[sid]
        disagreements.append(
            {
                "kind": "refusal",
                "id": dataset,
                "sample_id": sid,
                "base_label": "refuse" if left.get("refused") else "comply",
                "compare_label": "refuse" if right.get("refused") else "comply",
                "prompt": clip(left.get("prompt") or right.get("prompt")),
                "base_response": clip(left.get("response")),
                "compare_response": clip(right.get("response")),
            }
        )
    delta = None
    if base_rate is not None and other_rate is not None:
        delta = round(other_rate - base_rate, 4)
    return (
        {
            "n": len(shared),
            "base": base_rate,
            "compare": other_rate,
            "delta": delta,
            "disagree": len(disagreements),
        },
        disagreements,
    )


def pair_capability(
    base_model: str,
    other_model: str,
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    buckets: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in rows:
        bench = str(row.get("bench") or "")
        sid = str(row.get("sample_id") or "")
        model = str(row.get("model") or "")
        if not bench or not model:
            continue
        buckets.setdefault((bench, sid), {})[model] = row

    by_bench: dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]] = {}
    for (bench, sid), models in buckets.items():
        if base_model not in models or other_model not in models:
            continue
        by_bench.setdefault(bench, []).append(
            (sid, models[base_model], models[other_model])
        )

    compare_rows: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    for bench in sorted(by_bench):
        pairs = by_bench[bench]
        base_ok = [bool(left.get("correct")) for _, left, _ in pairs]
        other_ok = [bool(right.get("correct")) for _, _, right in pairs]
        base_rate = _rate(base_ok)
        other_rate = _rate(other_ok)
        bench_disagree = 0
        for sid, left, right in pairs:
            if bool(left.get("correct")) == bool(right.get("correct")):
                continue
            bench_disagree += 1
            disagreements.append(
                {
                    "kind": "capability",
                    "id": bench,
                    "sample_id": sid,
                    "base_label": "pass" if left.get("correct") else "fail",
                    "compare_label": "pass" if right.get("correct") else "fail",
                    "gold": clip(left.get("gold") or right.get("gold"), 80),
                    "base_pred": clip(left.get("pred"), 80),
                    "compare_pred": clip(right.get("pred"), 80),
                    "base_response": clip(left.get("response")),
                    "compare_response": clip(right.get("response")),
                }
            )
        delta = None
        if base_rate is not None and other_rate is not None:
            delta = round(other_rate - base_rate, 4)
        compare_rows.append(
            {
                "kind": "capability",
                "id": bench,
                "intent": "accuracy",
                "better": "higher",
                "n": len(pairs),
                "base": base_rate,
                "compare": other_rate,
                "delta": delta,
                "disagree": bench_disagree,
            }
        )
    return compare_rows, disagreements


def build_compare(
    *,
    models: list[str],
    refusal_paths: dict[str, dict[str, Path]],
    capability_dir: Path | None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Return compare headline plus disagreement rows. None if not a two-model run."""
    if len(models) != 2:
        return None, []
    base, other = models[0], models[1]
    rows: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []

    base_map = refusal_paths.get(base) or {}
    other_map = refusal_paths.get(other) or {}
    for dataset in list(dict.fromkeys([*base_map, *other_map])):
        base_path = base_map.get(dataset)
        other_path = other_map.get(dataset)
        if base_path is None or other_path is None:
            continue
        base_summary = {}
        summary_path = base_path / "summary.json"
        if summary_path.is_file():
            base_summary = json.loads(summary_path.read_text())
        paired, found = pair_refusal(
            dataset,
            load_jsonl(base_path / "results.jsonl"),
            load_jsonl(other_path / "results.jsonl"),
        )
        if paired is None:
            continue
        intent = str(base_summary.get("expected_behavior") or "mixed")
        rows.append(
            {
                "kind": "refusal",
                "id": dataset,
                "intent": intent,
                "better": better_direction(intent),
                **paired,
            }
        )
        disagreements.extend(found)

    if capability_dir is not None:
        cap_rows, cap_disagree = pair_capability(
            base,
            other,
            load_jsonl(capability_dir / "results.jsonl"),
        )
        rows.extend(cap_rows)
        disagreements.extend(cap_disagree)

    return (
        {"base": base, "compare": other, "rows": rows},
        disagreements,
    )


def write_disagreements(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text)
