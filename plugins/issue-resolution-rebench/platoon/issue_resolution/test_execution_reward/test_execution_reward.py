import asyncio
import json
import logging
import sys
import uuid
from pathlib import Path

import httpx
import modal
from swebench.harness.constants import KEY_INSTANCE_ID, KEY_MODEL, KEY_PREDICTION

from platoon.issue_resolution.tasks import named_agent_server_image_for_instance

logger = logging.getLogger(__name__)
from dataclasses import asdict

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    # Modal deserializes the remote return value by importing the defining module
    # by name, which in this deployment is `modal_test_execution`.
    sys.path.insert(0, _THIS_DIR)


def extract_tests_status(report: object) -> dict | None:
    if not isinstance(report, dict):
        return None
    value = report.get("tests_status")
    if isinstance(value, dict):
        return value
    return None


def compute_composite_reward(binary_reward: float, f2p_pass_fraction: float, p2p_fail_fraction: float) -> float:
    return 0.5 * binary_reward + 0.5 * f2p_pass_fraction - 0.1 * p2p_fail_fraction


def count_items(value: object) -> int:
    if isinstance(value, list):
        return len(value)
    return 0


TEST_EXECUTION_BACKENDS = ("modal", "apptainer")
# Test command timeout (seconds), for either backend.
TEST_TIMEOUT_S = 5 * 60
# The Apptainer test server answers once the evaluation has run, after waiting for a free slot.
TEST_SERVER_HTTP_TIMEOUT = httpx.Timeout(3600.0, connect=30.0)
TEST_SERVER_ATTEMPTS = 3


async def evaluate_on_test_server(url: str, prediction: dict, instance: dict, run_id: str) -> dict:
    """Run one evaluation on the job's Apptainer test server (apptainer_test_server.py) and return
    its ``asdict(TestOutput)``. Connection failures and 5xx answers are retried; a final failure
    raises."""
    # Dataset rows can hold values JSON does not know (dates); the server reads them as strings.
    payload = {"instance": json.loads(json.dumps(instance, default=str)), "prediction": prediction,
               "run_id": run_id, "timeout": TEST_TIMEOUT_S}
    # trust_env=False: the cluster's HTTP proxy settings must not apply to the job's own nodes.
    async with httpx.AsyncClient(timeout=TEST_SERVER_HTTP_TIMEOUT, trust_env=False) as client:
        for attempt in range(TEST_SERVER_ATTEMPTS):
            try:
                response = await client.post(f"{url.rstrip('/')}/run", json=payload)
                response.raise_for_status()
                return response.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as error:
                retriable = (isinstance(error, httpx.TransportError)
                             or error.response.status_code >= 500)
                if not retriable or attempt == TEST_SERVER_ATTEMPTS - 1:
                    raise
                await asyncio.sleep(5 * 2**attempt)
    raise AssertionError("unreachable")


# Test execution reward: run the patch's tests on Modal, or on the job's Apptainer test server.
async def compute_test_execution_reward(
    model_patch: str, instance: dict, *, backend: str = "modal", server_url: str | None = None,
):
    if backend not in TEST_EXECUTION_BACKENDS:
        raise ValueError(
            f"test execution backend must be one of {TEST_EXECUTION_BACKENDS}, got {backend!r}")
    if backend == "apptainer" and not server_url:
        raise ValueError("the apptainer test execution backend needs a test server URL")
    # Empty model patch is guaranteed to fail, so skip evaluation.
    binary_reward = 0.0
    tests_status = None
    f2p_pass_fraction = 0.0
    p2p_fail_fraction = 0.0
    if len(model_patch.strip()) == 0:
        composite_reward = compute_composite_reward(binary_reward, f2p_pass_fraction, p2p_fail_fraction)
        return composite_reward, {
            "error": "Empty model patch ==> guaranteed to not resolve issues.",
            "binary_reward": binary_reward,
            "f2p_pass_fraction": f2p_pass_fraction,
            "p2p_fail_fraction": p2p_fail_fraction,
            "composite_reward": composite_reward,
        }

    # Run the tests. evaluation_error marks a result that says nothing about the patch's tests:
    # the patch did not apply in the evaluation container, or the evaluation itself failed. A test
    # timeout is not an error here; it counts as the patch's own result.
    evaluation_error = False
    try:
        run_id = f"rl-{uuid.uuid4().hex}"
        prediction = {
            KEY_INSTANCE_ID: instance[KEY_INSTANCE_ID],
            KEY_PREDICTION: model_patch,
            KEY_MODEL: "test_model",
        }
        if backend == "apptainer":
            # The same TestOutput fields as Modal's, from the same harness grading.
            result = await evaluate_on_test_server(server_url, prediction, instance, run_id)
        else:
            with modal.enable_output():
                modal_fn = modal.Function.from_name(
                    "swerebenchv1-evaluation", "run_instance_modal"
                )
                res = await modal_fn.remote.aio(
                    prediction=prediction,
                    instance=instance,
                    run_id=run_id,
                    f2p_only=False,
                    is_gold=False,
                    timeout=TEST_TIMEOUT_S,
                    verbose=False,
                    named_server_image=named_agent_server_image_for_instance(instance),
                )
            res.log_dir = str(res.log_dir)
            result = asdict(res)
        info = {"model_patch": model_patch, "evaluation_logs": result}
        evaluation_error = bool(result.get("errored", False))
        try:
            binary_reward = 1.0 if result.get("resolved") else 0.0
            tests_status = extract_tests_status(result.get("report"))
        except Exception as e:
            binary_reward = 0.0
            evaluation_error = True
            info = {"model_patch": model_patch, "evaluation_logs": str(e)}
    except Exception as e:
        binary_reward = 0.0
        evaluation_error = True
        info = {"model_patch": model_patch, "evaluation_logs": str(e)}
    except:
        binary_reward = 0.0
        evaluation_error = True
        info = {
            "model_patch": model_patch,
            "evaluation_logs": (
                "Failed to evaluate the patch due to an unknown error."
            ),
        }

    if tests_status is not None:
        fail_to_pass = tests_status.get("FAIL_TO_PASS") or {}
        f2p_success = count_items(fail_to_pass.get("success"))
        f2p_failure = count_items(fail_to_pass.get("failure"))
        f2p_total = f2p_success + f2p_failure
        f2p_pass_fraction = f2p_success / f2p_total if f2p_total > 0 else 0.0

        pass_to_pass = tests_status.get("PASS_TO_PASS") or {}
        p2p_success = count_items(pass_to_pass.get("success"))
        p2p_failure = count_items(pass_to_pass.get("failure"))
        p2p_total = p2p_success + p2p_failure
        p2p_fail_fraction = p2p_failure / p2p_total if p2p_total > 0 else 0.0

    composite_reward = compute_composite_reward(binary_reward, f2p_pass_fraction, p2p_fail_fraction)
    info.update({
        "binary_reward": binary_reward,
        "f2p_pass_fraction": f2p_pass_fraction,
        "p2p_fail_fraction": p2p_fail_fraction,
        "composite_reward": composite_reward,
        "evaluation_error": evaluation_error,
    })
    return composite_reward, info
