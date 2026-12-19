# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check test and benchmark entry points in the Buildkite pipelines."""

import shlex
from pathlib import Path

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT
from tools.pre_commit.check_buildkite_references import check_repository

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_buildkite_ready_runs_migrated_benchmarks() -> None:
    ready = yaml.safe_load((REPO_ROOT / ".buildkite/test-cuda-ready.yml").read_text())
    jobs = {step["key"]: step for step in ready["steps"] if "key" in step}
    assert "beam-v1-performance" in jobs
    assert "decode-benchmark" in jobs
    beam = jobs["beam-v1-performance"]
    assert "test_beam_v1_performance_gpu.py" in beam["command"]
    output = beam["env"]["V1_PERF_OUTPUT_DIR"]
    assert f"{output}/result_*.json" in beam["artifact_paths"]
    assert f"{output}/beam_v1_performance.json" in beam["artifact_paths"]
    assert "test_beam_search_recall_gpu.py" in jobs["decode-benchmark"]["command"]
    assert "[compare]" not in jobs["beam-v1-performance"]["command"]
    assert "find-beam" not in jobs["beam-v1-performance"]["command"]
    merge = yaml.safe_load((REPO_ROOT / ".buildkite/test-cuda-merge.yml").read_text())
    assert "tests/e2e/test_beam_v1_performance_gpu.py" not in yaml.safe_dump(merge)


def test_all_buildkite_references_exist() -> None:
    assert check_repository(REPO_ROOT) == []


def _write(root: Path, relative: str, contents: str = "") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def test_buildkite_reference_check_finds_missing_paths(tmp_path: Path) -> None:
    _write(
        tmp_path,
        ".buildkite/pipeline.yml",
        """
steps:
  - group: nested
    steps:
      - command: >-
          pytest tests/missing.py::test_missing
      - command: pytest tests/test_ok.py; echo done
      - command: pytest 'tests/test;quoted.py' && echo done
      - commands:
          - python tools/missing.py&& echo done
          - python3 .buildkite/upload.py --upload .buildkite/missing.yml
      - command: pytest tests/test_missing_baseline.py
        artifact_paths: generated/results/*.json
""",
    )
    _write(
        tmp_path,
        "tests/test_missing_baseline.py",
        'get_baseline_path(filename="missing.json")\n',
    )
    _write(tmp_path, "tests/test_ok.py")
    _write(tmp_path, "tests/test;quoted.py")

    errors = check_repository(tmp_path)

    assert any("tests/missing.py" in error for error in errors)
    assert any("tools/missing.py" in error for error in errors)
    assert any(".buildkite/upload.py" in error for error in errors)
    assert any(".buildkite/missing.yml" in error for error in errors)
    assert any("baseline file does not exist" in error for error in errors)
    assert not any("tests/test_ok.py" in error for error in errors)
    assert not any("tests/test;quoted.py" in error for error in errors)
    assert not any("generated/results" in error for error in errors)


def test_buildkite_reference_check_accepts_nested_commands_and_baselines(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        ".buildkite/pipeline.yml",
        """
steps:
  - group: outer
    steps:
      - group: inner
        steps:
          - command: python -m pytest -m l1 tests/test_example.py::test_example
          - commands:
              - bash tools/check.sh
              - python3 .buildkite/upload.py --upload .buildkite/tests.yml
          - command: pytest tests/e2e
            artifact_paths: generated/results/*.json
""",
    )
    _write(tmp_path, "tests/test_example.py")
    _write(
        tmp_path,
        "tests/e2e/test_benchmark.py",
        'get_baseline_path(filename="bench.json")\n',
    )
    _write(tmp_path, "tests/baseline/bench.json", "{}\n")
    _write(tmp_path, "tools/check.sh")
    _write(tmp_path, ".buildkite/upload.py")
    _write(tmp_path, ".buildkite/tests.yml", "steps: []\n")

    assert check_repository(tmp_path) == []


def test_buildkite_npu_decode_benchmark() -> None:
    ready = yaml.safe_load((REPO_ROOT / ".buildkite/test-npu-ready.yml").read_text())
    (job,) = [step for step in ready["steps"] if step.get("key") == "npu-decode-benchmark"]
    assert job["depends_on"] == "upload-npu-ready-pipeline"
    assert job["mirror_hardwares"] == "a2b3_npu_1"
    assert job["timeout_in_minutes"] == 360
    args = shlex.split(job["command"])
    assert args[args.index("-m", args.index("pytest")) + 1] == "l4 and npu_test"
    assert "--run-slow" in args and "--strict-test-levels" in args
    assert args[-1] == "tests/e2e/test_beam_search_recall_npu.py"
    assert (REPO_ROOT / args[-1]).is_file()
    output = job["env"]["V1_RECALL_OUTPUT_DIR"]
    assert output == "v1_recall_results_npu"
    for suffix in ("json", "log", "txt", "md"):
        assert f"{output}/**/*.{suffix}" in job["artifact_paths"]
    baseline = REPO_ROOT / "tests/baseline/beam_v1_recall_npu.json"
    assert (job["env"].get("V1_RECALL_NPU_CALIBRATE") == "1") == (not baseline.exists())
