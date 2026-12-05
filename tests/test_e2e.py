"""End-to-end test: synthetic dataset generation -> c2c run-all -> benchmark assertions."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from typer.testing import CliRunner

from c2c_engine.cli import app
from c2c_engine.eval.harness import EvaluationResult


def _load_generator() -> object:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "generate_synthetic_c2c.py"
    spec = importlib.util.spec_from_file_location("generate_synthetic_c2c", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_e2e_synthetic_c2c_run_all(tmp_path: Path) -> None:
    """Generate synthetic C2C data, run `c2c run-all --encoder mock`, and verify metrics."""
    inbox_dir = tmp_path / "synthetic_c2c"
    reports_dir = tmp_path / "reports"

    generator = _load_generator()
    summary = generator.generate_dataset(inbox_dir, num_listings=300, num_queries=30, seed=42)  # type: ignore[attr-defined]
    assert summary["num_listings"] == 300
    assert summary["num_queries"] == 30

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "run-all",
            "--source",
            "synthetic_c2c",
            "--input",
            str(inbox_dir),
            "--encoder",
            "mock",
            "--out",
            str(reports_dir),
        ],
    )
    assert result.exit_code == 0, result.output

    md_path = reports_dir / "synthetic_c2c_benchmark.md"
    json_path = reports_dir / "synthetic_c2c_metrics.json"
    assert md_path.exists() and md_path.read_text(encoding="utf-8").strip() != ""
    assert json_path.exists()

    parsed = EvaluationResult.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert parsed.source_name == "synthetic_c2c"
    assert parsed.num_listings == 300

    suite_a_by_mode = {row.retrieval_mode: row for row in parsed.suite_a}
    assert set(suite_a_by_mode.keys()) == {
        "post_filter",
        "post_filter_5x",
        "bm25_only",
        "plain_hnsw",
        "filterable_hnsw",
        "acorn",
    }
    assert (
        suite_a_by_mode["post_filter"].zero_result_rate
        > suite_a_by_mode["filterable_hnsw"].zero_result_rate
    )
    assert (
        suite_a_by_mode["post_filter"].zero_result_rate > suite_a_by_mode["acorn"].zero_result_rate
    )

    assert len(parsed.suite_c.baselines) == 4
    assert {b.method for b in parsed.suite_c.baselines} == {
        "category_median",
        "category_condition_median",
        "raw_knn_median",
        "llp_comp_pricer",
    }

    curve = parsed.suite_c.risk_coverage_curve
    assert len(curve) == 5
    full_cov = curve[0]
    strict_cov = curve[-1]
    assert full_cov.coverage == 1.0
    assert strict_cov.coverage == 0.40
    assert strict_cov.error_rate <= full_cov.error_rate
