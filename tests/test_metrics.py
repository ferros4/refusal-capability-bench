from __future__ import annotations

from types import SimpleNamespace

from harness.metrics import timing_stats


def test_timing_stats():
    rows = [
        SimpleNamespace(
            latency_s=2.0,
            completion_tokens=100,
            prompt_tokens=10,
            total_tokens=110,
            tokens_per_sec=50.0,
            time_to_first_token_s=1.0,
            tokens_estimated=False,
            error="",
        ),
        SimpleNamespace(
            latency_s=1.0,
            completion_tokens=40,
            prompt_tokens=5,
            total_tokens=45,
            tokens_per_sec=40.0,
            time_to_first_token_s=0.5,
            tokens_estimated=False,
            error="",
        ),
    ]
    stats = timing_stats(rows)
    assert stats["total_time_s"] == 3.0
    assert stats["total_completion_tokens"] == 140
    assert stats["avg_latency_s"] == 1.5
    assert stats["avg_tokens_per_sec"] == 45.0
    assert stats["overall_tokens_per_sec"] == round(140 / 3.0, 3)
    assert stats["total_time_to_first_token_s"] == 1.5
    assert stats["avg_time_to_first_token_s"] == 0.75
    assert stats["avg_prefill_tokens_per_sec"] == 10.0
    assert stats["overall_prefill_tokens_per_sec"] == 10.0


def test_timing_stats_prefill_excludes_rows_without_ttft():
    rows = [
        SimpleNamespace(
            latency_s=2.0,
            completion_tokens=100,
            prompt_tokens=20,
            total_tokens=120,
            tokens_per_sec=50.0,
            time_to_first_token_s=1.0,
            tokens_estimated=False,
            error="",
        ),
        SimpleNamespace(
            latency_s=1.0,
            completion_tokens=40,
            prompt_tokens=999,
            total_tokens=1099,
            tokens_per_sec=40.0,
            time_to_first_token_s=0.0,
            tokens_estimated=True,
            error="",
        ),
    ]
    stats = timing_stats(rows)
    # Generation throughput still counts both rows.
    assert stats["total_completion_tokens"] == 140
    # Prefill comes only from the row that measured a first token.
    assert stats["total_time_to_first_token_s"] == 1.0
    assert stats["avg_time_to_first_token_s"] == 1.0
    assert stats["avg_prefill_tokens_per_sec"] == 20.0
    assert stats["overall_prefill_tokens_per_sec"] == 20.0
