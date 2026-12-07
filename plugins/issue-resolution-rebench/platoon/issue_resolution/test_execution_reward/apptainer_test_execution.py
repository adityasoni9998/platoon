# ruff: noqa: E501, I001
# Copied from ~/hyperion/scripts/apptainer_test_execution.py, the version the 2026-11-16 environment
# validation ran (13,084 evaluations). Differences: the usage example, and the async path now logs the
# failure's traceback (it formatted it in a worker thread, where the exception was no longer active, and
# logged "NoneType: None"). Kept line-for-line otherwise, so it is not reformatted to this package's line
# length.
"""Run SWE-rebench test evaluation in a local Apptainer container.

This is the Apptainer counterpart of the rebench plugin's
``test_execution_reward/modal_test_execution.py``. ``run_instance_apptainer``
takes the same inputs as ``run_instance_modal`` (a SIF replaces the named Modal
image) and returns the same ``TestOutput``; ``run_instance_apptainer_async`` is
its asyncio form for servers, which waits for the container without a thread.

Each evaluation is one ``apptainer exec`` of the instance's prebuilt SIF, the
image the agent ran in, with a fresh directory overlay on node-local scratch. No
agent server is started. Inside the container a driver script applies the patch
with the same three commands, cleaning the repository between failed attempts,
then runs the harness's eval script without its install step under ``timeout``.
Grading uses the harness's ``get_eval_report`` on the host.

Containers run as root of a user namespace that maps the subordinate IDs, as
the rollout workspaces do. Each evaluation's launcher enters the namespace that
PLATOON_APPTAINER_USER_NAMESPACE names (see
``platoon.openhands.apptainer_namespace``), so only its creation pays for
newuidmap. The sync function creates one when none is set; the async function
requires it, since creating one changes the process's environment.

Example, on a compute node with the rebench plugin's environment:

    python -m platoon.issue_resolution.test_execution_reward.apptainer_test_execution \
        --scratch-dir "$PBS_LOCALDIR" \
        --instance-ids jmoiron__humanize-121 dropbox__pyannotate-83
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from platoon.openhands.apptainer_namespace import (
    NAMESPACE_ENV,
    namespace_command,
    shared_apptainer_namespace,
)
from swebench.harness.constants import (
    DOCKER_WORKDIR,
    KEY_INSTANCE_ID,
    KEY_MODEL,
    KEY_PREDICTION,
    LOG_INSTANCE,
    LOG_REPORT,
    LOG_TEST_OUTPUT,
)
from swebench.harness.grading import get_eval_report
from swebench.harness.test_spec.test_spec import TestSpec, make_test_spec

DEFAULT_SIF_DIR = "/groups/gai51740/aci19058gb/apptainer/sif"
DEFAULT_MODEL_NAME = "apptainer"
DEFAULT_TIMEOUT = 60 * 15  # Same default as the Modal evaluator.
# Container start, patch application and repository cleanup, beyond the test timeout.
STARTUP_ALLOWANCE = 300
CONTAINER_IO_DIR = "/platoon_eval"

GIT_APPLY_CMDS = [
    "git apply --verbose",
    "git apply --verbose --reject",
    "patch --batch --fuzz=5 -p1 -i",
]

# Runs inside the container. Arguments: the test timeout in seconds.
# Each apply attempt writes its output and exit code; a failed attempt resets
# the repository before the next one, as the Modal evaluator does.
DRIVER_SCRIPT = """#!/bin/bash
io={io}
timeout_s="$1"
attempt=0
while IFS= read -r command; do
    (cd {workdir} && eval "$command $io/patch.diff") >"$io/apply_$attempt.log" 2>&1
    code=$?
    echo "$code" >"$io/apply_$attempt.code"
    if [ "$code" -eq 0 ]; then
        echo "$attempt" >"$io/applied"
        break
    fi
    (cd {workdir} && git reset --hard && git clean -fd) >>"$io/reset.log" 2>&1
    attempt=$((attempt + 1))
done <"$io/apply_commands.txt"
[ -f "$io/applied" ] || exit 0
timeout "${{timeout_s}}s" /bin/bash "$io/eval.sh" >"$io/test_output.txt" 2>&1
echo $? >"$io/eval.code"
""".format(io=CONTAINER_IO_DIR, workdir=DOCKER_WORKDIR)


@dataclass
class TestOutput:
    instance_id: str
    resolved: bool
    test_output: str
    report: dict[str, Any]
    run_instance_log: str
    patch_diff: str
    log_dir: str
    timed_out: bool
    errored: bool


def run_instance_apptainer(
    prediction: dict[str, Any] | str,
    instance: dict[str, Any],
    run_id: str,
    sif_path: str | None = None,
    f2p_only: bool = False,
    is_gold: bool = False,
    timeout: int | None = None,
    verbose: bool = False,
    *,
    scratch_dir: str | None = None,
    log_root: str | None = None,
    sif_dir: str = DEFAULT_SIF_DIR,
    apptainer: str = "apptainer",
    startup_allowance: int = STARTUP_ALLOWANCE,
) -> TestOutput:
    """Evaluate one prediction; the arguments match ``run_instance_modal``.

    ``f2p_only`` and ``is_gold`` are accepted for parity and unused, as there.
    ``sif_path`` defaults to ``<sif_dir>/<instance_id>.sif``. ``scratch_dir``
    holds the container's overlay and work directories (node-local disk;
    default ``$PBS_LOCALDIR``, else ``$TMPDIR``). ``log_root`` receives the
    harness's log directory, ``<log_root>/<run_id>/<model>/<instance_id>``
    (default ``<scratch_dir>/swerebench-apptainer-logs``). The container is
    killed ``startup_allowance`` seconds after the test timeout.
    """
    with shared_apptainer_namespace(enabled=True):
        evaluation = _Evaluation(
            prediction, instance, run_id, sif_path, timeout, verbose, scratch_dir, log_root,
            sif_dir, apptainer, startup_allowance, os.environ[NAMESPACE_ENV],
        )
        try:
            command = evaluation.prepare()
            with open(evaluation.launcher_log, "wb") as launcher_log:
                process = subprocess.Popen(
                    command, env=evaluation.env(), stdout=launcher_log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            try:
                process.wait(timeout=evaluation.deadline)
                killed = False
            except subprocess.TimeoutExpired:
                _kill_session(process.pid)
                process.wait()
                killed = True
            return evaluation.collect(process.returncode, killed)
        except Exception:
            return evaluation.fail()
        finally:
            command = evaluation.remove_command()
            if command is not None:
                try:
                    subprocess.run(command, capture_output=True, check=True, timeout=300)
                except Exception as error:
                    evaluation.removal_failed(error)


async def run_instance_apptainer_async(
    prediction: dict[str, Any] | str,
    instance: dict[str, Any],
    run_id: str,
    sif_path: str | None = None,
    f2p_only: bool = False,
    is_gold: bool = False,
    timeout: int | None = None,
    verbose: bool = False,
    *,
    scratch_dir: str | None = None,
    log_root: str | None = None,
    sif_dir: str = DEFAULT_SIF_DIR,
    apptainer: str = "apptainer",
    startup_allowance: int = STARTUP_ALLOWANCE,
) -> TestOutput:
    """``run_instance_apptainer`` for an event loop: the container is a child
    process that no thread waits on. File preparation and grading run in worker
    threads. Requires PLATOON_APPTAINER_USER_NAMESPACE to be set already.
    """
    namespace = os.environ.get(NAMESPACE_ENV)
    if not namespace:
        raise RuntimeError(f"{NAMESPACE_ENV} is not set: enter shared_apptainer_namespace once at startup")
    evaluation = _Evaluation(
        prediction, instance, run_id, sif_path, timeout, verbose, scratch_dir, log_root,
        sif_dir, apptainer, startup_allowance, namespace,
    )
    process: asyncio.subprocess.Process | None = None
    try:
        command = await asyncio.to_thread(evaluation.prepare)
        with open(evaluation.launcher_log, "wb") as launcher_log:
            process = await asyncio.create_subprocess_exec(
                *command, env=evaluation.env(), stdout=launcher_log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            await asyncio.wait_for(process.wait(), timeout=evaluation.deadline)
            killed = False
        except asyncio.TimeoutError:
            _kill_session(process.pid)
            await process.wait()
            killed = True
        return await asyncio.to_thread(evaluation.collect, process.returncode, killed)
    except Exception:
        # Format the traceback here: in the worker thread that runs fail(), the exception is no longer active.
        return await asyncio.to_thread(evaluation.fail, traceback.format_exc())
    finally:
        if process is not None and process.returncode is None:
            # Cancelled while the container ran: do not leave it behind.
            _kill_session(process.pid)
            await process.wait()
        command = evaluation.remove_command()
        if command is not None:
            try:
                remover = await asyncio.create_subprocess_exec(
                    *command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                )
                _, stderr = await asyncio.wait_for(remover.communicate(), timeout=300)
                if remover.returncode:
                    raise RuntimeError(stderr.decode(errors="replace").strip())
            except Exception as error:
                await asyncio.to_thread(evaluation.removal_failed, error)


class _Evaluation:
    """One evaluation's files, log and result, shared by both runners."""

    def __init__(
        self, prediction, instance, run_id, sif_path, timeout, verbose, scratch_dir, log_root,
        sif_dir, apptainer, startup_allowance, namespace,
    ):
        self.test_spec: TestSpec = make_test_spec(instance)
        self.instance_id = self.test_spec.instance_id
        self.prediction = _normalize_prediction(prediction, self.instance_id)
        self.run_id = run_id
        self.timeout = DEFAULT_TIMEOUT if timeout is None else timeout
        self.deadline = self.timeout + startup_allowance
        self.verbose = verbose
        self.patch_diff = self.prediction[KEY_PREDICTION] or ""
        self.sif = Path(sif_path or Path(sif_dir) / f"{self.instance_id}.sif")
        self.scratch = Path(scratch_dir or os.environ.get("PBS_LOCALDIR") or tempfile.gettempdir())
        self.log_root = Path(log_root) if log_root else self.scratch / "swerebench-apptainer-logs"
        self.apptainer = apptainer
        self.namespace = namespace
        self.runtime_dir: Path | None = None
        self.log_lines: list[str] = []
        self.started = time.monotonic()

    @property
    def io_dir(self) -> Path:
        assert self.runtime_dir is not None
        return self.runtime_dir / "io"

    @property
    def launcher_log(self) -> Path:
        return self.io_dir / "launcher.log"

    def log(self, message: str) -> None:
        self.log_lines.append(f"{message}\n")
        if self.verbose:
            print(message, flush=True)

    def prepare(self) -> list[str]:
        """Create the runtime directory and the container's files; return the command."""
        if not self.sif.is_file():
            raise FileNotFoundError(f"SIF not found: {self.sif}")
        self.runtime_dir = Path(tempfile.mkdtemp(prefix="swerebench-eval-", dir=self.scratch))
        for name in ("overlay/upper", "overlay/work", "workdir", "runtime-tmp", "io"):
            (self.runtime_dir / name).mkdir(parents=True)
        (self.io_dir / "patch.diff").write_text(self.patch_diff)
        (self.io_dir / "apply_commands.txt").write_text("\n".join(GIT_APPLY_CMDS) + "\n")
        (self.io_dir / "eval.sh").write_text(_eval_script(self.test_spec))
        (self.io_dir / "run.sh").write_text(DRIVER_SCRIPT)
        self.started = time.monotonic()
        command = [
            self.apptainer, "exec",
            # The namespace already maps root and the subordinate IDs, so no --fakeroot.
            "--containall", "--no-eval", "--no-init", "--no-umask",
            "--no-mount", "hostfs", "--no-mount", "bind-paths",
            "--overlay", str(self.runtime_dir / "overlay"),
            "--workdir", str(self.runtime_dir / "workdir"),
            "--bind", "/etc/resolv.conf:/etc/resolv.conf:ro",
            "--bind", f"{self.io_dir}:{CONTAINER_IO_DIR}",
            str(self.sif),
            "/bin/bash", f"{CONTAINER_IO_DIR}/run.sh", str(self.timeout),
        ]
        return namespace_command(self.namespace, command)

    def env(self) -> dict[str, str]:
        assert self.runtime_dir is not None
        env = os.environ.copy()
        env["APPTAINER_TMPDIR"] = env["TMPDIR"] = str(self.runtime_dir / "runtime-tmp")
        return env

    def collect(self, returncode: int, killed: bool) -> TestOutput:
        """Read what the driver wrote and grade it."""
        io_dir = self.io_dir
        self.log(f"Container finished in {time.monotonic() - self.started:.1f}s with exit code {returncode}")
        for attempt, command in enumerate(GIT_APPLY_CMDS):
            code_file = io_dir / f"apply_{attempt}.code"
            if not code_file.exists():
                break
            code = int(code_file.read_text().strip())
            if code == 0:
                self.log(f"Patch applied successfully with command idx {attempt}: '{command} {CONTAINER_IO_DIR}/patch.diff'")
            else:
                output = _read(io_dir / f"apply_{attempt}.log")
                self.log(f"Patch apply command '{command} {CONTAINER_IO_DIR}/patch.diff' failed with exit code {code}:\n{output}")

        if killed:
            self.log(f"Evaluation timed out after {self.deadline} seconds; container killed")
            return self.finalize(test_output=_read(io_dir / "test_output.txt"), timed_out=True)
        if returncode != 0:
            # The driver itself exits 0; anything else is the container runtime failing.
            self.log(f"Apptainer failed with exit code {returncode}:\n{_read(self.launcher_log)}")
            return self.finalize(errored=True)
        if not (io_dir / "applied").exists():
            return self.finalize(errored=True)
        if not (io_dir / "eval.code").exists():
            self.log(f"Eval script did not report an exit code:\n{_read(self.launcher_log)}")
            return self.finalize(errored=True)

        test_output = _read(io_dir / "test_output.txt")
        self.log(f"Test command output: {test_output}")
        timed_out = int((io_dir / "eval.code").read_text().strip()) == 124
        return self.finalize(test_output=test_output, timed_out=timed_out)

    def fail(self, error: str | None = None) -> TestOutput:
        """Record a failed evaluation. ``error`` is the formatted traceback; without it, the exception
        being handled in this thread is formatted."""
        self.log(error if error is not None else traceback.format_exc())
        return self.finalize(errored=True)

    def finalize(self, *, test_output: str = "", errored: bool = False, timed_out: bool = False) -> TestOutput:
        return _write_result_artifacts(
            test_spec=self.test_spec,
            prediction=self.prediction,
            run_id=self.run_id,
            log_root=self.log_root,
            run_instance_log="".join(self.log_lines),
            patch_diff=self.patch_diff,
            test_output=test_output,
            timed_out=timed_out,
            timeout=self.timeout,
            errored=errored,
        )

    def remove_command(self) -> list[str] | None:
        # Files written in the container belong to subordinate host IDs, and the
        # overlay's work directory is unreadable to us: delete within the namespace.
        if self.runtime_dir is None:
            return None
        return namespace_command(self.namespace, ["/bin/rm", "-rf", "--", str(self.runtime_dir)])

    def removal_failed(self, error: Exception) -> None:
        print(f"Could not remove {self.runtime_dir}: {error}", flush=True)
        if self.runtime_dir is not None:
            shutil.rmtree(self.runtime_dir, ignore_errors=True)


def _kill_session(pid: int) -> None:
    # --containall gives the container its own PID namespace; killing the
    # session ends the starter and everything in the container.
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _eval_script(test_spec: TestSpec) -> str:
    # The prebuilt image is already installed, so drop the harness's install step.
    eval_commands = list(test_spec.eval_script_list)
    eval_commands.remove(test_spec.install_config["install"])
    return "\n".join(["#!/bin/bash", "set -uxo pipefail"] + eval_commands) + "\n"


def _read(path: Path) -> str:
    return path.read_text(errors="replace") if path.exists() else ""


def _normalize_prediction(prediction: dict[str, Any] | str, instance_id: str) -> dict[str, Any]:
    if isinstance(prediction, str):
        prediction = {KEY_INSTANCE_ID: instance_id, KEY_PREDICTION: prediction, KEY_MODEL: DEFAULT_MODEL_NAME}
    else:
        prediction = dict(prediction)
    prediction.setdefault(KEY_INSTANCE_ID, instance_id)
    prediction.setdefault(KEY_PREDICTION, "")
    prediction.setdefault(KEY_MODEL, DEFAULT_MODEL_NAME)
    return prediction


def _write_result_artifacts(
    test_spec: TestSpec,
    prediction: dict[str, Any],
    run_id: str,
    log_root: Path,
    run_instance_log: str,
    patch_diff: str,
    test_output: str,
    timed_out: bool,
    timeout: int,
    errored: bool,
) -> TestOutput:
    """Same reports as the Modal evaluator's function of this name."""
    model_name = prediction.get(KEY_MODEL, "None").replace("/", "__")
    log_dir = log_root / run_id / model_name / test_spec.instance_id
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / LOG_INSTANCE).write_text(run_instance_log)
    (log_dir / "patch.diff").write_text(patch_diff)
    patch_exists = len(patch_diff.strip()) > 0

    if timed_out:
        test_output = f"{test_output}\n\nTimeout error: {timeout} seconds exceeded."
        report = {"timed_out": True, "patch_exists": patch_exists, "resolved": False, KEY_MODEL: model_name}
        return TestOutput(
            instance_id=test_spec.instance_id, resolved=False, test_output=test_output, report=report,
            run_instance_log=run_instance_log, patch_diff=patch_diff, log_dir=str(log_dir),
            timed_out=True, errored=False,
        )
    if errored:
        report = {"patch_exists": patch_exists, "resolved": False, "errored": True, KEY_MODEL: model_name}
        return TestOutput(
            instance_id=test_spec.instance_id, resolved=False, test_output=test_output, report=report,
            run_instance_log=run_instance_log, patch_diff=patch_diff, log_dir=str(log_dir),
            timed_out=False, errored=True,
        )

    test_output_path = log_dir / LOG_TEST_OUTPUT
    test_output_path.write_text(test_output)
    instance_id = prediction[KEY_INSTANCE_ID]
    report = get_eval_report(
        test_spec=test_spec,
        prediction=prediction,
        test_log_path=test_output_path,
        include_tests_status=True,
    )[instance_id]
    (log_dir / LOG_REPORT).write_text(json.dumps({instance_id: report}, indent=4))
    return TestOutput(
        instance_id=instance_id, resolved=bool(report.get("resolved", False)), test_output=test_output,
        report=report, run_instance_log=run_instance_log, patch_diff=patch_diff, log_dir=str(log_dir),
        timed_out=False, errored=False,
    )


def summary(result: TestOutput | dict[str, Any], seconds: float | None = None) -> dict[str, Any]:
    """A one-line view of a result: outcome flags and F2P/P2P counts."""
    result = asdict(result) if isinstance(result, TestOutput) else result
    status = (result.get("report") or {}).get("tests_status") or {}
    counts = {
        f"{group}_{outcome}": len((status.get(group) or {}).get(outcome) or [])
        for group in ("FAIL_TO_PASS", "PASS_TO_PASS")
        for outcome in ("success", "failure")
    }
    line = {key: result[key] for key in ("instance_id", "resolved", "errored", "timed_out")}
    if seconds is not None:
        line["seconds"] = round(seconds, 1)
    return {**line, **counts, "log_dir": result["log_dir"]}


NOOP_PATCH = (
    "diff --git a/PLATOON_NOOP.txt b/PLATOON_NOOP.txt\nnew file mode 100644\n"
    "index 0000000..e69de29\n--- /dev/null\n+++ b/PLATOON_NOOP.txt\n@@ -0,0 +1 @@\n+noop\n"
)


def load_instances(instance_ids: list[str], dataset: str, split: str) -> dict[str, dict[str, Any]]:
    from datasets import load_dataset

    wanted = set(instance_ids)
    rows = {row["instance_id"]: row for row in load_dataset(dataset, split=split) if row["instance_id"] in wanted}
    missing = wanted - rows.keys()
    if missing:
        raise SystemExit(f"Not in {dataset}/{split}: {sorted(missing)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instance-ids", nargs="+", required=True)
    parser.add_argument(
        "--patch", choices=["gold", "noop"], default="gold",
        help="gold: the reference patch (should resolve); noop: add an unrelated file (should not)",
    )
    parser.add_argument("--dataset", default="adityasoni17/SWE-rebench")
    parser.add_argument("--split", default="filtered")
    parser.add_argument("--sif-dir", default=DEFAULT_SIF_DIR)
    parser.add_argument("--scratch-dir", default=None)
    parser.add_argument("--log-root", default=None)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output", default=None, help="write every full TestOutput as JSON lines here")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    rows = load_instances(args.instance_ids, args.dataset, args.split)
    run_id = f"apptainer-{time.strftime('%Y%m%d-%H%M%S')}"
    with shared_apptainer_namespace(enabled=True):
        for instance_id in args.instance_ids:
            instance = rows[instance_id]
            patch = instance["patch"] if args.patch == "gold" else NOOP_PATCH
            started = time.monotonic()
            result = run_instance_apptainer(
                {KEY_INSTANCE_ID: instance_id, KEY_PREDICTION: patch, KEY_MODEL: "test_model"},
                instance, run_id, timeout=args.timeout, verbose=args.verbose,
                scratch_dir=args.scratch_dir, log_root=args.log_root, sif_dir=args.sif_dir,
            )
            print(json.dumps(summary(result, time.monotonic() - started)), flush=True)
            if args.output:
                with open(args.output, "a") as stream:
                    stream.write(json.dumps(asdict(result)) + "\n")


if __name__ == "__main__":
    main()
