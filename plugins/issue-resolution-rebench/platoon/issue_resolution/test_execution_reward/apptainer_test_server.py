# ruff: noqa: E501, I001
# Copied from ~/hyperion/scripts/apptainer_test_server.py. Differences: package imports, the usage
# examples, and a default of 256 concurrent evaluations (was 1024; the environment validation ran 256).
# Otherwise kept line-for-line, so it is not reformatted to this package's line length.
"""HTTP server that runs SWE-rebench test evaluations in Apptainer on its node.

Rollouts on another node POST a prediction and its dataset row to ``/run`` and
get back ``asdict(TestOutput)``, the result ``run_instance_modal`` returns. Each
request is one ``run_instance_apptainer_async`` call: a container that no
thread waits on, entering the user namespace this server creates once at
startup. A semaphore bounds the containers that run at once; requests beyond it
wait. Run one server process per node (no uvicorn workers): the namespace and
the bound belong to the process.

    # on the test node
    python -m platoon.issue_resolution.test_execution_reward.apptainer_test_server serve --port 18080 \
        --scratch-dir "/local/$PBS_JOBID/swerebench-test-server"
    # from any node of the job
    python -m platoon.issue_resolution.test_execution_reward.apptainer_test_server try \
        --url http://hnode431:18080 \
        --instance-ids dropbox__pyannotate-83 networkx__networkx-6798

``try`` sends the instances' gold (or no-op) patches concurrently and prints a
summary per result. ``evaluate_remote`` is the client call for rollouts.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import shutil
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from platoon.issue_resolution.test_execution_reward.apptainer_test_execution import (
    DEFAULT_SIF_DIR,
    KEY_INSTANCE_ID,
    KEY_MODEL,
    KEY_PREDICTION,
    NOOP_PATCH,
    load_instances,
    run_instance_apptainer_async,
    shared_apptainer_namespace,
    summary,
)

TOKEN_ENV = "SWEREBENCH_TEST_SERVER_TOKEN"


class RunRequest(BaseModel):
    instance: dict[str, Any]
    prediction: dict[str, Any] | str
    run_id: str | None = None
    timeout: int | None = None


def create_app(
    *, scratch_dir: str, sif_dir: str, max_concurrent: int, keep_logs: bool, token: str | None,
) -> FastAPI:
    slots = asyncio.Semaphore(max_concurrent)
    stats = {"running": 0, "waiting": 0, "max_running": 0, "completed": 0, "resolved": 0,
             "errored": 0, "timed_out": 0, "failed": 0}
    scratch = Path(scratch_dir)
    log_base = scratch / "logs"

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        scratch.mkdir(parents=True, exist_ok=True)
        # Created once, before the server accepts requests; every container
        # launcher enters it instead of running newuidmap again.
        with shared_apptainer_namespace(enabled=True):
            print(f"Ready: up to {max_concurrent} concurrent evaluations, scratch {scratch}", flush=True)
            yield

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=4096)  # Test logs can be megabytes.

    @app.get("/health")
    async def health():
        return {"status": "ok", "max_concurrent": max_concurrent, **stats}

    @app.post("/run")
    async def run(body: RunRequest, request: Request):
        if token and request.headers.get("authorization") != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Bad or missing token")
        run_id = body.run_id or f"server-{uuid.uuid4().hex}"
        # A directory per request, so equal run and instance IDs never collide.
        log_root = log_base / uuid.uuid4().hex
        received = time.monotonic()
        stats["waiting"] += 1
        waiting = True
        try:
            async with slots:
                stats["waiting"] -= 1
                waiting = False
                stats["running"] += 1
                stats["max_running"] = max(stats["max_running"], stats["running"])
                started = time.monotonic()
                try:
                    result = await run_instance_apptainer_async(
                        body.prediction, body.instance, run_id, timeout=body.timeout,
                        scratch_dir=str(scratch), log_root=str(log_root), sif_dir=sif_dir,
                    )
                finally:
                    stats["running"] -= 1
        except Exception:
            stats["failed"] += 1
            raise
        finally:
            if waiting:
                stats["waiting"] -= 1
        stats["completed"] += 1
        stats["resolved"] += result.resolved
        stats["errored"] += result.errored
        stats["timed_out"] += result.timed_out
        if not keep_logs:
            await asyncio.to_thread(shutil.rmtree, log_root, True)
        content = asdict(result)
        content["server_timing"] = {
            "queued_s": round(started - received, 3),
            "evaluation_s": round(time.monotonic() - started, 3),
        }
        return JSONResponse(content)

    return app


async def evaluate_remote(
    client: httpx.AsyncClient,
    url: str,
    prediction: dict[str, Any] | str,
    instance: dict[str, Any],
    run_id: str | None = None,
    timeout: int | None = 300,
    token: str | None = None,
) -> dict[str, Any]:
    """POST one evaluation and return the server's ``asdict(TestOutput)``.

    Raises on transport errors and non-2xx answers: the caller decides whether
    to retry elsewhere, never to score a failed evaluation 0.
    """
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = await client.post(
        f"{url.rstrip('/')}/run",
        json={"instance": instance, "prediction": prediction, "run_id": run_id, "timeout": timeout},
        headers=headers,
    )
    response.raise_for_status()
    return response.json()


async def _try(args: argparse.Namespace) -> None:
    rows = load_instances(args.instance_ids, args.dataset, args.split)
    token = args.token or os.environ.get(TOKEN_ENV)
    # Waiting for a slot counts toward the read timeout, so leave plenty of room.
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=httpx.Timeout(args.http_timeout, connect=30), limits=limits) as client:

        async def one(instance_id: str, copy: int) -> None:
            instance = rows[instance_id]
            patch = instance["patch"] if args.patch == "gold" else NOOP_PATCH
            prediction = {KEY_INSTANCE_ID: instance_id, KEY_PREDICTION: patch, KEY_MODEL: "test_model"}
            started = time.monotonic()
            try:
                result = await evaluate_remote(
                    client, args.url, prediction, instance, f"try-{copy}", args.timeout, token,
                )
            except Exception as error:
                print(json.dumps({"instance_id": instance_id, "copy": copy, "client_error": repr(error)}), flush=True)
                return
            line = summary(result, time.monotonic() - started)
            print(json.dumps({**line, "copy": copy, "server_timing": result["server_timing"]}), flush=True)

        started = time.monotonic()
        await asyncio.gather(*(
            one(instance_id, copy) for copy in range(args.copies) for instance_id in args.instance_ids
        ))
        health = (await client.get(f"{args.url.rstrip('/')}/health")).json()
        print(json.dumps({"wall_s": round(time.monotonic() - started, 1), "server": health}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="run the server on this node")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=18080)
    serve.add_argument("--scratch-dir", required=True, help="node-local directory for overlays and logs")
    serve.add_argument("--sif-dir", default=DEFAULT_SIF_DIR)
    # The environment validation ran 256 containers per node (43 of 13,084 runs timed out from CPU contention).
    serve.add_argument("--max-concurrent", type=int, default=256)
    serve.add_argument("--keep-logs", action="store_true", help="keep each evaluation's harness log directory")
    serve.add_argument("--token", default=None, help=f"require this bearer token (default: ${TOKEN_ENV}, else none)")

    probe = commands.add_parser("try", help="send gold or no-op patches to a server concurrently")
    probe.add_argument("--url", required=True)
    probe.add_argument("--instance-ids", nargs="+", required=True)
    probe.add_argument("--patch", choices=["gold", "noop"], default="gold")
    probe.add_argument("--copies", type=int, default=1, help="send each instance this many times at once")
    probe.add_argument("--timeout", type=int, default=300, help="test timeout in seconds")
    probe.add_argument("--http-timeout", type=float, default=1200)
    probe.add_argument("--dataset", default="adityasoni17/SWE-rebench")
    probe.add_argument("--split", default="filtered")
    probe.add_argument("--token", default=None)
    args = parser.parse_args()

    if args.command == "try":
        asyncio.run(_try(args))
        return
    app = create_app(
        scratch_dir=args.scratch_dir, sif_dir=args.sif_dir, max_concurrent=args.max_concurrent,
        keep_logs=args.keep_logs, token=args.token or os.environ.get(TOKEN_ENV),
    )
    # One process: the namespace and the concurrency bound belong to it.
    uvicorn.run(app, host=args.host, port=args.port, access_log=False, backlog=4096)


if __name__ == "__main__":
    main()
