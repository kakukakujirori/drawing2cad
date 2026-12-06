import json
import sys
from pathlib import Path
from typing import Any

import pytest

from zeroshot.evaluation import aggregate_run
from zeroshot.evaluation.aggregate_run import (
    SampleRow,
    Terminal,
    Tokens,
    collect,
    format_report,
    headline_columns,
    notes,
    read_events,
    summarize,
)
from zeroshot.evaluation.run_scoring import Headline, StepScorer

HEADLINES = StepScorer.headlines()


def _event(name: str, timestamp_ms: int = 0, **data: Any) -> dict[str, Any]:
    return {"event": name, "timestamp_ms": timestamp_ms, "data": data}


def _ai(usage: dict[str, Any] | None = None) -> dict[str, Any]:
    return _event(
        "message", node="model", messages=[{"type": "ai", "usage_metadata": usage}]
    )


def _write_sample(
    run_dir: Path,
    sample_id: str,
    events: list[dict[str, Any]],
    score: dict[str, Any] | None = None,
) -> Path:
    sample_dir = run_dir / sample_id
    (sample_dir / ".hydra").mkdir(parents=True)
    (sample_dir / ".hydra" / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    (sample_dir / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    if score is not None:
        (sample_dir / "score.json").write_text(json.dumps(score), encoding="utf-8")
    return sample_dir


def _completed_events(usage: dict[str, Any] | None) -> list[dict[str, Any]]:
    return [
        _event("run_started"),
        _event("node_started", timestamp_ms=1000, node="model"),
        _ai(usage),
        _event("node_finished", timestamp_ms=3000, node="model"),
        _event("tool_started", tool_name="run_shell", caller="model"),
        _event("node_started", timestamp_ms=3000, node="verify_final"),
        _event("verification", node="verify_final", report={"status": "VERIFIED"}),
        _event("stop_reason", node="coder", role="coder", reason="COMPLETED"),
        _event("node_finished", timestamp_ms=3500, node="verify_final"),
        _event("run_completed", duration_ms=4000),
    ]


_USAGE = {
    "input_tokens": 100,
    "output_tokens": 20,
    "input_token_details": {"cache_read": 64},
    "output_token_details": {"reasoning": 8},
}


def test_read_events_reports_what_the_run_did(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text(
        "".join(json.dumps(e) + "\n" for e in _completed_events(_USAGE)),
        encoding="utf-8",
    )

    row = read_events(path, "000364")

    assert row.sample_id == "000364"
    assert row.terminal is Terminal.COMPLETED
    assert row.verify == "VERIFIED"
    assert row.stop_reasons == {"coder": "COMPLETED"}
    assert row.agent_turns == 1
    assert row.model_calls == 1
    assert row.tool_calls == {"run_shell:model": 1}
    assert row.tokens.input == 100
    assert row.tokens.cache_read == 64
    assert row.tokens.reasoning == 8
    assert row.wall_ms == 4000
    assert row.node_ms == {"model": 2000, "verify_final": 500}


def test_a_compaction_is_a_model_call_with_tokens_but_no_agent_turn(
    tmp_path: Path,
) -> None:
    events = _completed_events(_USAGE)
    events.insert(-1, _event("compaction", usage=_USAGE, finish_reason="stop"))
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")

    row = read_events(path, "000364")

    assert (row.agent_turns, row.model_calls, row.calls_with_usage) == (1, 2, 2)
    assert (row.tokens.input, row.tokens.output, row.tokens.reasoning) == (200, 40, 16)


def test_a_backend_that_reports_no_usage_is_not_recorded_as_free(
    tmp_path: Path,
) -> None:
    """Some backends return no usage at all; a zero would read as a free run."""
    path = tmp_path / "events.jsonl"
    path.write_text(
        "".join(json.dumps(e) + "\n" for e in _completed_events(None)),
        encoding="utf-8",
    )

    row = read_events(path, "quiet")

    assert row.model_calls == 1
    assert row.calls_with_usage == 0
    assert row.tokens.input is None
    assert row.tokens.output is None


def test_read_events_counts_nested_execution_report_as_verified(tmp_path: Path) -> None:
    from zeroshot.pipeline.event_logging.projections import _safe_value
    from zeroshot.pipeline.stages.coding.verify import VerifyOutputResult
    from zeroshot.pipeline.verification.run_cadquery import (
        CadQueryExecutionReport,
        ExecutionStatus,
    )

    report = VerifyOutputResult(
        exec_report=CadQueryExecutionReport(status=ExecutionStatus.VERIFIED)
    )
    sample = _write_sample(
        tmp_path,
        "nested",
        [
            _event("verification", report=_safe_value(report)),
            _event("run_completed", duration_ms=100),
        ],
    )

    row = read_events(sample / "events.jsonl", "nested")

    assert row.verify == "VERIFIED"
    assert summarize([row]).execution_success == 1


def test_a_crashed_sample_is_a_row_not_an_omission(tmp_path: Path) -> None:
    """Dropping it would let every rate flatter itself by shrinking its own
    denominator."""
    _write_sample(tmp_path, "ok", _completed_events(_USAGE), {"status": "OK"})
    _write_sample(
        tmp_path,
        "crashed",
        [
            _event("run_started"),
            _ai(_USAGE),
            _event("run_failed", duration_ms=900, error="APIConnectionError"),
        ],
    )

    rows = collect(tmp_path)
    summary = summarize(rows)

    assert [row.sample_id for row in rows] == ["crashed", "ok"]
    assert rows[0].terminal is Terminal.FAILED
    assert rows[0].error == "APIConnectionError"
    assert rows[0].verify is None
    assert summary.samples == 2
    assert summary.execution_success == 1
    assert summary.terminal == {"failed": 1, "completed": 1}


def test_the_two_metric_means_answer_different_questions(tmp_path: Path) -> None:
    """One is shape quality, the other is the system's score. Only reporting
    `mean_scored` would hide that half the samples produced nothing."""
    _write_sample(
        tmp_path,
        "scored",
        _completed_events(_USAGE),
        {"status": "OK", "metrics": {"mesh_iou": 0.5}, "build_valid": True},
    )
    _write_sample(
        tmp_path,
        "empty",
        _completed_events(_USAGE),
        {"status": "NO_PREDICTION", "metrics": {}, "build_valid": False},
    )

    summary = summarize(collect(tmp_path))

    assert summary.scored == 1
    assert summary.metrics["mesh_iou"].scored == 0.5
    assert summary.metrics["mesh_iou"].overall == 0.25


def test_a_directory_without_events_is_not_a_sample(tmp_path: Path) -> None:
    _write_sample(tmp_path, "ok", _completed_events(_USAGE), {"status": "OK"})
    (tmp_path / "multirun.yaml").write_text("x: 1\n", encoding="utf-8")
    (tmp_path / "stray").mkdir()

    assert [row.sample_id for row in collect(tmp_path)] == ["ok"]


def test_notes_carry_the_exceptions_the_table_leaves_out(tmp_path: Path) -> None:
    budget = _completed_events(_USAGE)
    budget[7] = _event(
        "stop_reason", node="coder", role="coder", reason="BUDGET_EXHAUSTED"
    )
    _write_sample(tmp_path, "budget", budget, {"status": "OK"})
    _write_sample(tmp_path, "slow", _completed_events(_USAGE), {"status": "TIMEOUT"})
    _write_sample(tmp_path, "quiet", _completed_events(None), {"status": "OK"})

    rows = collect(tmp_path)
    lines = notes(rows)

    assert any("budget exhausted: coder" in line for line in lines)
    assert any("score TIMEOUT" in line for line in lines)
    assert any("no token usage" in line for line in lines)
    assert summarize(rows).budget_exhausted == 1


def test_the_table_stays_narrow_enough_to_read(tmp_path: Path) -> None:
    _write_sample(
        tmp_path,
        "000364",
        _completed_events(_USAGE),
        {"status": "OK", "metrics": {"eccv_surface_f1": 0.04, "mesh_iou": 0.113}},
    )

    rows = collect(tmp_path)
    report = format_report(rows, summarize(rows), headline_columns(rows, HEADLINES))
    table = [
        line
        for line in report.splitlines()
        if line.lstrip().startswith(("sample", "000364"))
    ]

    assert len(table[0].split()) == 7
    assert all(len(line) < 80 for line in report.splitlines())
    assert "0.040" in table[1]


@pytest.mark.parametrize(
    ("inputs", "expected_mean", "expected_median", "expected_n"),
    [
        ([], "-", "-", "0"),
        ([None, None], "-", "-", "0"),
        ([0, None], "0", "0", "1"),
        ([101, 202, None], "152", "152", "2"),
        ([100, 200, 900, None], "400", "200", "3"),
        ([1_000, 2_000, 9_000, None], "4,000", "2,000", "3"),
    ],
)
def test_input_token_stats_include_failed_samples_and_exclude_missing_usage(
    inputs, expected_mean, expected_median, expected_n
) -> None:
    rows = [
        SampleRow(str(i), Terminal.FAILED, tokens=Tokens(input=value))
        for i, value in enumerate(inputs)
    ]

    report = format_report(rows, summarize(rows), {})
    stats = {
        label: next(
            line.split()[1:]
            for line in report.splitlines()
            if line.split() and line.split()[0] == label
        )
        for label in ("mean", "median", "n", "mean_all", "median_all")
    }

    assert stats == {
        "mean": [expected_mean],
        "median": [expected_median],
        "n": [expected_n],
        "mean_all": [],
        "median_all": [],
    }


def test_the_report_shows_the_f1_breakdown_and_distances_to_six_places(
    tmp_path: Path,
) -> None:
    metrics = {
        "eccv_topology_f1": 0.2,
        "eccv_vertex_f1": 0.4,
        "eccv_edge_f1": 0.6,
        "eccv_surface_f1": 0.8,
        "eccv_mean_f1": 0.5,
        "hausdorff": 0.0123456789,
        "chamfer": 0.0011252817,
        "unlisted_metric": 0.7,
    }
    _write_sample(
        tmp_path,
        "000364",
        _completed_events(_USAGE),
        {"status": "OK", "metrics": metrics},
    )

    rows = collect(tmp_path)
    report = format_report(rows, summarize(rows), headline_columns(rows, HEADLINES))
    header, _, row = report.splitlines()[:3]

    assert header.split()[3:10] == [
        "chamfer",
        "hausdorff",
        "eccv_mean_f1",
        "surface",
        "edge",
        "vertex",
        "topology",
    ]
    assert row.split()[3:10] == [
        "0.001125",
        "0.012346",
        "0.500",
        "0.800",
        "0.600",
        "0.400",
        "0.200",
    ]
    median = next(line for line in report.splitlines() if line.split()[0] == "median")
    assert median.split()[1:4] == ["0.001125", "0.012346", "0.500"]
    assert "unlisted_metric" not in report


def test_columns_follow_the_scorer_not_the_score() -> None:
    """Not by the order a score happens to list them, and not by a list kept here."""
    rows = [
        SampleRow(
            sample_id="s",
            terminal=Terminal.COMPLETED,
            metrics={"zeta_f1": 0.2, "iou_score": 0.3},
        )
    ]
    headlines = {"iou_score": Headline("iou"), "zeta_f1": Headline("f1")}

    assert list(headline_columns(rows, headlines)) == ["iou_score", "zeta_f1"]


def test_a_headline_no_sample_has_takes_no_column() -> None:
    """A family can fail on its own without emptying the table."""
    rows = [
        SampleRow(sample_id="s", terminal=Terminal.COMPLETED, metrics={"mesh_iou": 0.3})
    ]

    assert list(headline_columns(rows, HEADLINES)) == ["mesh_iou"]


def test_the_scorer_decides_which_metrics_the_table_shows(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """A second list of metric names here would drift the moment the scorer's does.

    Adding, renaming or reordering a headline has to move the column with no
    edit in this module.
    """
    _write_sample(
        tmp_path,
        "000364",
        _completed_events(_USAGE),
        {"status": "OK", "metrics": {"renamed_iou": 0.25}},
    )

    class OneHeadlineScorer:
        @staticmethod
        def headlines() -> dict[str, Headline]:
            return {"renamed_iou": Headline("renamed")}

    monkeypatch.setattr(aggregate_run, "StepScorer", OneHeadlineScorer)
    monkeypatch.setattr(sys, "argv", ["aggregate_run", "--run-dir", str(tmp_path)])

    aggregate_run.main()

    header = capsys.readouterr().out.splitlines()[0]
    assert "renamed" in header
    assert not any(headline.label in header for headline in HEADLINES.values())
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))


def test_no_metric_name_is_written_into_this_module() -> None:
    """The scorer owns them; a literal here is a duplicate by definition."""
    source = Path(aggregate_run.__file__).read_text(encoding="utf-8")

    assert not [name for name in HEADLINES if name in source]


def test_cli_preserves_mixed_library_protocols_and_warning(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    protocols = [
        {"reference_extent": 1.8, "trimesh_version": version}
        for version in ["5.0.0", "5.1.0"]
    ]
    for i, protocol in enumerate(protocols):
        _write_sample(
            tmp_path,
            str(i),
            _completed_events(_USAGE),
            {
                "status": "OK",
                "build_valid": True,
                "metrics": {"chamfer_diag": 0, "mesh_iou": 0.5 + i * 0.5},
                "protocol": protocol,
            },
        )
    monkeypatch.setattr(sys, "argv", ["aggregate_run", "--run-dir", str(tmp_path)])

    with pytest.warns(UserWarning, match="different library versions"):
        aggregate_run.main()

    document = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    summary = document["summary"]
    assert summary["samples"] == 2
    assert summary["metrics"]["mesh_iou"]["scored"] == 0.75
    assert summary["itercad"]["protocol"] is None
    assert summary["itercad"]["protocols"] == protocols
    assert "Rescore" in summary["itercad"]["protocol_warning"]
    assert [sample["protocol"] for sample in document["samples"]] == protocols
    assert "wrote" in capsys.readouterr().out


def test_each_cleaned_f1_sits_under_its_raw_value_with_digits_aligned() -> None:
    def row(sample_id: str, raw: float, clean: float | None) -> SampleRow:
        cleaned = {} if clean is None else {"eccv_clean_mean_f1": clean}
        return SampleRow(
            sample_id,
            Terminal.COMPLETED,
            score_status="OK",
            metrics={"mesh_iou": 0.9, "eccv_mean_f1": raw, **cleaned},
        )

    rows = [row("s0", 0.5, 0.8), row("s1", 0.25, None)]
    report = format_report(rows, summarize(rows), headline_columns(rows, HEADLINES))
    lines = report.splitlines()
    labels = [(line.split() or [""])[0] for line in lines]

    assert lines[0].split()[3:5] == ["mesh_iou", "eccv_mean_f1"]
    assert lines[2].startswith("---") and lines[7].startswith("---")
    assert [lines[i].split() for i in (1, 4, 6)] == [["(clean)"], ["(0.800)"], ["(-)"]]
    assert lines[labels.index("mean") + 1].split() == ["(0.800)"]
    assert lines[labels.index("n") + 1].split() == ["(1)"]
    # Every label and value of the column ends at the same character.
    cells = ["eccv_mean_f1", "(clean)", "0.500", "(0.800)", "0.250", "(-)"]
    ends = {
        lines[i].index(cell) + len(cell.removesuffix(")"))
        for i, cell in zip((0, 1, 3, 4, 5, 6), cells, strict=True)
    }
    assert len(ends) == 1
