"""CLI smoke tests for uplift-ml benchmark and CSV execution."""

from pathlib import Path
import subprocess
import sys

from main import main
from src.utils import generate_synthetic_uplift_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_cli_decile_report_marks_unavailable_observed_uplift_as_na(capsys):
    from main import _format_deciles
    from src.evaluation import UpliftEvaluator

    report = UpliftEvaluator(n_deciles=10).evaluate(
        y_true=[1.0, 0.0, 1.0, 0.0, 1.0],
        treatment=[1, 0, 1, 0, 1],
        uplift_pred=[0.9, 0.8, 0.7, 0.6, 0.5],
    )

    output = _format_deciles("small", report)
    assert "n/a" in output
    assert "nan" not in output


def test_cli_default_benchmark_smoke_run(capsys):
    exit_code = main(["--demo", "--n-samples", "600"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Causal Uplift Meta-Learner Benchmark" in captured.out
    assert "S-learner" in captured.out
    assert "T-learner" in captured.out
    assert "X-learner" in captured.out
    assert "persuadables" in captured.out
    assert "sleeping_dogs" in captured.out
    assert "Uplift-by-Decile" in captured.out


def test_cli_csv_mode_smoke_run(tmp_path):
    df = generate_synthetic_uplift_data(n_samples=500, random_state=7).rename(
        columns={"outcome": "converted", "treatment": "campaign"}
    )
    csv_path = tmp_path / "campaign.csv"
    df.to_csv(csv_path, index=False)

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "main.py"),
            "--data-path",
            str(csv_path),
            "--model-type",
            "X-learner",
            "--outcome-var",
            "converted",
            "--treatment-var",
            "campaign",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )

    assert "Uplift Report (X-learner)" in proc.stdout
    assert "Qini=" in proc.stdout
    assert "AUUC=" in proc.stdout


def _report(qini: float):
    from src.evaluation import EvaluationReport

    return EvaluationReport(
        n_samples=10,
        n_treated=5,
        n_control=5,
        control_mean=0.0,
        treated_mean=0.1,
        observed_ate=0.1,
        predicted_ate=0.1,
        qini_coefficient=qini,
        qini_auc=0.0,
        random_qini_auc=0.0,
        auuc=0.0,
        random_auuc=0.0,
        auuc_gain=0.0,
    )


def test_exit_code_no_threshold_always_succeeds():
    from main import exit_code_for

    assert exit_code_for([_report(-1.0)], None) == 0


def test_exit_code_gates_on_min_qini():
    from main import exit_code_for

    assert exit_code_for([_report(0.1)], 0.5) == 1
    assert exit_code_for([_report(0.5)], 0.5) == 0
    assert exit_code_for([_report(0.9), _report(0.1)], 0.5) == 1
    assert exit_code_for([], 0.5) == 0


def test_exit_code_rejects_non_finite_threshold():
    import math

    import pytest

    from main import exit_code_for

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="min_qini must be finite"):
            exit_code_for([_report(1.0)], bad)


def test_cli_min_qini_gates_the_run():
    assert main(["--n-samples", "400", "--min-qini", "-1.0"]) == 0
    assert main(["--n-samples", "400", "--min-qini", "10.0"]) == 1


def test_cli_non_finite_min_qini_reports_clean_error(capsys):
    import pytest

    with pytest.raises(SystemExit) as excinfo:
        main(["--min-qini", "nan"])
    assert excinfo.value.code == 2
    assert "min-qini" in capsys.readouterr().err


def test_cli_bad_n_samples_reports_clean_error(capsys):
    import pytest

    # A degenerate synthetic-sample count must yield a clean error, not a raw traceback.
    with pytest.raises(SystemExit) as excinfo:
        main(["--demo", "--n-samples", "0"])
    assert excinfo.value.code == 2
    assert "n_samples" in capsys.readouterr().err


def test_cli_missing_dataset_reports_clean_error(tmp_path, capsys):
    import pytest

    with pytest.raises(SystemExit) as excinfo:
        main(["--data-path", str(tmp_path / "nope.csv")])
    assert excinfo.value.code == 2
    assert "Dataset file not found" in capsys.readouterr().err


def test_cli_empty_dataset_reports_clean_error(tmp_path, capsys):
    import pytest

    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(SystemExit) as excinfo:
        main(["--data-path", str(empty)])
    assert excinfo.value.code == 2
    assert "No columns to parse" in capsys.readouterr().err


def test_cli_missing_required_column_reports_clean_error(tmp_path, capsys):
    import pytest

    bad = tmp_path / "bad.csv"
    bad.write_text("f1\n1\n2\n")
    with pytest.raises(SystemExit) as excinfo:
        main(["--data-path", str(bad)])
    assert excinfo.value.code == 2
    assert "not found" in capsys.readouterr().err


def test_cli_no_rows_after_drop_reports_clean_error(tmp_path, capsys):
    import pytest

    hdr_only = tmp_path / "hdr.csv"
    hdr_only.write_text("f1,f2,treatment,outcome\n")
    with pytest.raises(SystemExit) as excinfo:
        main(["--data-path", str(hdr_only)])
    assert excinfo.value.code == 2
    assert "No rows remain" in capsys.readouterr().err


def test_cli_exports_deciles_csv_for_all_models(tmp_path):
    from main import main

    csv_path = tmp_path / "deciles.csv"
    assert (
        main(["--n-samples", "400", "--model-type", "all", "--deciles-csv", str(csv_path)])
        == 0
    )
    rows = csv_path.read_text().strip().splitlines()
    assert rows[0].startswith("model,decile,n_samples")
    models = {row.split(",")[0] for row in rows[1:]}
    assert models == {"S-learner", "T-learner", "X-learner"}


def test_cli_qini_csv_write_failure_is_clean(tmp_path, capsys):
    import pytest

    from main import main

    blocked = tmp_path / "a-directory"
    blocked.mkdir()
    code = main(["--n-samples", "400", "--qini-csv", str(blocked)])
    assert code == 2
    assert "cannot write Qini CSV" in capsys.readouterr().err


def test_cli_exports_qini_csv_for_all_models(tmp_path):
    from main import main

    csv_path = tmp_path / "qini.csv"
    assert (
        main(["--n-samples", "400", "--model-type", "all", "--qini-csv", str(csv_path)])
        == 0
    )
    rows = csv_path.read_text().strip().splitlines()
    assert rows[0] == "model,target_fraction,model_cum_uplift,random_cum_uplift,oracle_cum_uplift"
    models = {row.split(",")[0] for row in rows[1:]}
    assert models == {"S-learner", "T-learner", "X-learner"}
    for model in models:
        pts = [row.split(",") for row in rows[1:] if row.split(",")[0] == model]
        assert abs(float(pts[0][1]) - 0.0) < 1e-9  # target fractions start at 0
        assert abs(float(pts[-1][1]) - 1.0) < 1e-9  # and end at 1
        final = float(pts[-1][2])
        for p in pts:  # random baseline is the straight line to the model's final uplift
            assert abs(float(p[3]) - float(p[1]) * final) < 1e-6
        assert len(pts) == len([r for r in rows[1:] if r.split(",")[0] == "S-learner"])


def test_cli_deciles_csv_write_failure_is_clean(tmp_path, capsys):
    import pytest

    from main import main

    blocked = tmp_path / "a-directory"
    blocked.mkdir()
    code = main(["--n-samples", "400", "--deciles-csv", str(blocked)])
    assert code == 2
    assert "cannot write deciles CSV" in capsys.readouterr().err
