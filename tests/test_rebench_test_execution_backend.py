import asyncio
import json

import httpx
import pytest

from platoon.envs.base import Task
from platoon.issue_resolution import env as env_module
from platoon.issue_resolution.test_execution_reward import test_execution_reward as evaluator

INSTANCE = {"instance_id": "task", "created_at": None}
REAL_CLIENT = httpx.AsyncClient
REPORT = {"tests_status": {
    "FAIL_TO_PASS": {"success": ["a", "b"], "failure": []},
    "PASS_TO_PASS": {"success": ["c"], "failure": ["d", "e", "f"]},
}}


def serve(monkeypatch, *answers):
    """Route the evaluator's HTTP client to a fake server answering with *answers* in turn."""
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        answer = answers[len(requests) - 1]
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        return httpx.Response(status, json=body)

    def client(**kwargs):
        assert kwargs["trust_env"] is False  # no cluster proxy between the job's nodes
        return REAL_CLIENT(transport=httpx.MockTransport(handler), timeout=kwargs["timeout"])

    monkeypatch.setattr(evaluator.httpx, "AsyncClient", client)

    async def no_sleep(seconds):
        pass

    monkeypatch.setattr(evaluator.asyncio, "sleep", no_sleep)
    return requests


def run(**kwargs):
    return asyncio.run(evaluator.compute_test_execution_reward("patch", INSTANCE, **kwargs))


def test_apptainer_backend_posts_to_the_server_and_scores_its_result(monkeypatch):
    requests = serve(monkeypatch, (200, {"resolved": False, "report": REPORT, "errored": False, "timed_out": False}))
    reward, info = run(backend="apptainer", server_url="http://10.0.81.62:18080/")
    assert [str(r.url) for r in requests] == ["http://10.0.81.62:18080/run"]
    body = json.loads(requests[0].content)
    assert body["prediction"]["model_patch"] == "patch" and body["instance"] == INSTANCE
    assert body["timeout"] == evaluator.TEST_TIMEOUT_S
    assert info["f2p_pass_fraction"] == 1.0 and info["p2p_fail_fraction"] == pytest.approx(.75)
    assert info["evaluation_error"] is False
    assert reward == pytest.approx(.5 * 1.0 - .1 * .75)


def test_apptainer_backend_retries_connection_failures_and_server_errors(monkeypatch):
    requests = serve(monkeypatch, httpx.ConnectError("refused"), (503, {}),
                     (200, {"resolved": True, "report": REPORT, "errored": False}))
    _, info = run(backend="apptainer", server_url="http://node:18080")
    assert len(requests) == 3 and info["binary_reward"] == 1.0 and info["evaluation_error"] is False


def test_apptainer_backend_failures_are_evaluation_errors(monkeypatch):
    # A client error is not retried; repeated connection failures give up after the last attempt.
    serve(monkeypatch, (422, {"detail": "bad request"}))
    _, info = run(backend="apptainer", server_url="http://node:18080")
    assert info["evaluation_error"] is True and info["p2p_fail_fraction"] == 0.0
    requests = serve(monkeypatch, *[httpx.ConnectError("refused")] * evaluator.TEST_SERVER_ATTEMPTS)
    _, info = run(backend="apptainer", server_url="http://node:18080")
    assert len(requests) == evaluator.TEST_SERVER_ATTEMPTS and info["evaluation_error"] is True
    # The server's own errored result (the patch did not apply) is an evaluation error too.
    serve(monkeypatch, (200, {"resolved": False, "report": {"errored": True}, "errored": True}))
    _, info = run(backend="apptainer", server_url="http://node:18080")
    assert info["evaluation_error"] is True


def test_backend_settings_are_checked():
    with pytest.raises(ValueError, match="must be one of"):
        run(backend="docker")
    with pytest.raises(ValueError, match="needs a test server URL"):
        run(backend="apptainer")
    with pytest.raises(ValueError, match="must be one of"):
        env_module.SWERebenchEnv(task=Task(id="task"), agent=None, workspace="/tmp", test_execution_backend="docker")
    with pytest.raises(ValueError, match="requires test_execution_server_url"):
        env_module.SWERebenchEnv(task=Task(id="task"), agent=None, workspace="/tmp", test_execution_backend="apptainer")


def test_env_passes_the_backend_to_the_evaluator(monkeypatch):
    seen = {}

    async def fake(patch, instance, **kwargs):
        seen.update(kwargs)
        return 0.0, {"binary_reward": 0.0, "f2p_pass_fraction": 0.0, "p2p_fail_fraction": 0.0, "composite_reward": 0.0}

    monkeypatch.setattr(env_module, "compute_test_execution_reward", fake)
    monkeypatch.setattr(env_module, "score_sources", lambda *args: (0.0, {}))
    env = env_module.SWERebenchEnv(task=Task(id="task", misc={"instance_id": "task"}), agent=None, workspace="/tmp",
                                   test_execution_backend="apptainer", test_execution_server_url="http://node:18080")
    asyncio.run(env._score_snapshot({"patch": "diff", "before_sources": {}, "after_sources": {}}))
    assert seen == {"backend": "apptainer", "server_url": "http://node:18080"}


def test_async_executor_failures_keep_their_traceback(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from platoon.issue_resolution.test_execution_reward import apptainer_test_execution as executor

    spec = lambda instance: SimpleNamespace(instance_id=instance["instance_id"])  # noqa: E731
    monkeypatch.setattr(executor, "make_test_spec", spec)
    monkeypatch.setenv(executor.NAMESPACE_ENV, "unused")
    result = asyncio.run(executor.run_instance_apptainer_async(
        "patch", {"instance_id": "task"}, "run", scratch_dir=str(tmp_path), log_root=str(tmp_path / "logs"),
        sif_dir=str(tmp_path / "no-sifs")))
    # The missing SIF is reported with its path, not as "NoneType: None".
    assert result.errored
    assert "FileNotFoundError: SIF not found" in result.run_instance_log
    assert str(tmp_path / "no-sifs" / "task.sif") in result.run_instance_log
    assert "NoneType: None" not in result.run_instance_log
