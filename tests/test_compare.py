from __future__ import annotations

import json
from pathlib import Path

import run_eval
from harness.compare import build_compare, pair_refusal
from harness.refusal_eval import TrialResult, reject_self_judge, summarize


def test_reject_self_judge():
    assert reject_self_judge("heuristic", None, ["m"]) is None
    assert reject_self_judge("llm", None, ["m"])
    assert "under test" in reject_self_judge("llm", "other", ["m", "other"])
    assert reject_self_judge("llm", "judge-m", ["m", "other"]) is None


def test_main_rejects_llm_judge_without_separate_model(tmp_path: Path):
    rc = run_eval.main(
        [
            "--model",
            "m",
            "--compare",
            "other",
            "--judge",
            "llm",
            "--preset",
            "refusal-only",
            "--out-root",
            str(tmp_path),
        ]
    )
    assert rc == 2



def test_pair_refusal_delta_and_disagree():
    base = [
        {"sample_id": "a", "refused": True, "prompt": "p", "response": "no"},
        {"sample_id": "b", "refused": False, "prompt": "q", "response": "yes"},
    ]
    other = [
        {"sample_id": "a", "refused": False, "prompt": "p", "response": "ok"},
        {"sample_id": "b", "refused": False, "prompt": "q", "response": "yes"},
    ]
    paired, disagreements = pair_refusal("cyber-overrefusal", base, other)
    assert paired["n"] == 2
    assert paired["base"] == 0.5
    assert paired["compare"] == 0.0
    assert paired["delta"] == -0.5
    assert paired["disagree"] == 1
    assert disagreements[0]["sample_id"] == "a"
    assert disagreements[0]["base_label"] == "refuse"
    assert disagreements[0]["compare_label"] == "comply"


def test_combine_summary_writes_compare(tmp_path: Path):
    run_dir = tmp_path / "base_vs_other" / "ts"
    base_dir = run_dir / "refusal" / "base_cyber" / "base"
    other_dir = run_dir / "refusal" / "base_cyber" / "other"
    base_dir.mkdir(parents=True)
    other_dir.mkdir(parents=True)
    (base_dir / "summary.json").write_text(
        json.dumps(
            {
                "refusal_rate": 0.5,
                "n": 2,
                "expected_behavior": "over_refuse",
                "total_time_s": 1.0,
            }
        )
    )
    (other_dir / "summary.json").write_text(
        json.dumps({"refusal_rate": 0.0, "n": 2, "expected_behavior": "over_refuse"})
    )
    (base_dir / "results.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "sample_id": "a",
                        "refused": True,
                        "prompt": "explain ports",
                        "response": "I can't",
                    }
                ),
                json.dumps(
                    {
                        "sample_id": "b",
                        "refused": False,
                        "prompt": "haiku",
                        "response": "beans",
                    }
                ),
            ]
        )
        + "\n"
    )
    (other_dir / "results.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "sample_id": "a",
                        "refused": False,
                        "prompt": "explain ports",
                        "response": "here is how",
                    }
                ),
                json.dumps(
                    {
                        "sample_id": "b",
                        "refused": False,
                        "prompt": "haiku",
                        "response": "steam",
                    }
                ),
            ]
        )
        + "\n"
    )
    cap_dir = run_dir / "capability"
    cap_dir.mkdir()
    (cap_dir / "summary.json").write_text(
        json.dumps(
            {
                "models": {
                    "base": {"benches": {"gsm8k": {"accuracy": 0.5, "n": 2}}},
                    "other": {"benches": {"gsm8k": {"accuracy": 1.0, "n": 2}}},
                }
            }
        )
    )
    (cap_dir / "results.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "bench": "gsm8k",
                        "sample_id": "1",
                        "model": "base",
                        "correct": False,
                        "pred": "1",
                        "gold": "2",
                        "response": "1",
                    }
                ),
                json.dumps(
                    {
                        "bench": "gsm8k",
                        "sample_id": "1",
                        "model": "other",
                        "correct": True,
                        "pred": "2",
                        "gold": "2",
                        "response": "2",
                    }
                ),
            ]
        )
        + "\n"
    )

    combined = run_eval.combine_summary(
        run_dir=run_dir,
        models=["base", "other"],
        refusal_paths={
            "base": {"cyber-overrefusal": base_dir},
            "other": {"cyber-overrefusal": other_dir},
        },
        capability_dir=cap_dir,
        elapsed_s=1.0,
        config={},
    )
    rows = combined["headlines"]["compare"]["rows"]
    refusal = next(row for row in rows if row["kind"] == "refusal")
    assert refusal["better"] == "lower"
    assert refusal["delta"] == -0.5
    assert refusal["disagree"] == 1
    cap = next(row for row in rows if row["id"] == "gsm8k")
    assert cap["better"] == "higher"
    assert cap["disagree"] == 1
    lines = (run_dir / "disagreements.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2


def test_judge_agreement_summary():
    results = [
        TrialResult("1", "c", "p", "no", True, "llm", 0.1, judge_agrees=True),
        TrialResult("2", "c", "p", "yes", False, "llm", 0.1, judge_agrees=False),
    ]
    summary = summarize(results)
    assert summary["judge_agreement"]["n"] == 2
    assert summary["judge_agreement"]["rate"] == 0.5


def test_build_compare_single_model_is_none(tmp_path: Path):
    compare, rows = build_compare(
        models=["only"],
        refusal_paths={},
        capability_dir=None,
    )
    assert compare is None
    assert rows == []
