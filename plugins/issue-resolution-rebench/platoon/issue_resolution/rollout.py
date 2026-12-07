import asyncio
import json
import os
import shlex
import time
from pathlib import Path

# Modal 1.5.5 selects the V2 backend through this client-side setting. Set it
# in code so every agent-server Sandbox uses V2 even outside the README launch
# command.
os.environ["MODAL_SANDBOX_V2"] = "1"

from jinja2 import Environment, FileSystemLoader
from openhands.sdk import LLM, Agent, get_logger
from openhands.sdk.hooks import HookConfig
from openhands.sdk.workspace import BaseWorkspace
from openhands.tools import get_default_tools
from openhands.workspace import ModalWorkspace
from platoon.config_defs import RolloutConfig
from platoon.envs.base import Task
from platoon.episode.context import current_trajectory_collection
from platoon.episode.loop import run_episode
from platoon.episode.trajectory import TrajectoryCollection
from platoon.openhands.agent import OpenHandsAgent
from platoon.visualization.event_sinks import JsonlFileSink

from platoon.issue_resolution.env import SWERebenchEnv
from platoon.issue_resolution.tasks import (
    NUM_RETRIES_SANDBOX_START,
    SDK_SHORT_SHA,
    USER_PROMPT_FILENAME,
    named_agent_server_image_for_instance,
)
from platoon.issue_resolution.turn_snapshots import install_capture_hook
from platoon.issue_resolution.workspace import WorkspaceConfig

logger = get_logger(__name__)

# The SWE-rebench harness image activates the testbed environment from /root/.bashrc,
# but Apptainer's --containall gives the agent server an empty home, so the terminal
# tool's interactive bash (it reads only ~/.bashrc) would start in conda base. Restore
# the activation, using the harness's lookup order for conda.sh.
ACTIVATE_TESTBED = (
    "if [ -f /opt/conda/etc/profile.d/conda.sh ]; then source /opt/conda/etc/profile.d/conda.sh; "
    "elif [ -f /opt/miniconda3/etc/profile.d/conda.sh ]; then source /opt/miniconda3/etc/profile.d/conda.sh; fi\n"
    "conda activate testbed\n"
)


def _optional_env(name: str) -> str | None:
    value = os.environ.get(name)
    return value if value else None


def _optional_int_env(name: str) -> int | None:
    value = _optional_env(name)
    return int(value) if value is not None else None


def _modal_workspace(instance: dict, *, rollout_timeout: int = 1800) -> ModalWorkspace:
    """Create an isolated workspace from the instance's published Modal image."""
    return ModalWorkspace(
        named_server_image=named_agent_server_image_for_instance(instance),
        target_type="source",
        app_name=os.environ.get("MODAL_APP_NAME", "swerebench-agent-server"),
        modal_environment=_optional_env("MODAL_ENVIRONMENT"),
        working_dir="/testbed",
        # Leave time after the conversation for reward evaluation and cleanup.
        timeout=int(os.environ.get("MODAL_SANDBOX_TIMEOUT", str(rollout_timeout + 480))),
        idle_timeout=_optional_int_env("MODAL_IDLE_TIMEOUT"),
        startup_timeout=float(os.environ.get("MODAL_STARTUP_TIMEOUT", "600")),
        cpu=float(os.environ.get("MODAL_CPU", "0.125")),
        memory=int(os.environ.get("MODAL_MEMORY", "288")),
        cloud=_optional_env("MODAL_CLOUD"),
        region=_optional_env("MODAL_REGION"),
        expected_server_git_sha=_optional_env("MODAL_EXPECTED_SERVER_GIT_SHA"),
        sandbox_tags={"purpose": "swerebench-issue-resolution"},
        verbose=os.environ.get("MODAL_VERBOSE", "0").lower() in {"1", "true", "yes"},
    )


# The prebuilt images keep the full upstream clone (origin/* refs with commits after base_commit, which can
# include the fix). Keep only the checked-out branch and base_commit, then prune everything else.
HISTORY_CLEANUP = """
git remote remove origin 2>/dev/null || true
git merge-base --is-ancestor {base} HEAD 2>/dev/null || git update-ref refs/platoon/base {base}
keep=$(git symbolic-ref -q HEAD || true)
git for-each-ref --format='delete %(refname)' | grep -vxF -e "delete $keep" -e 'delete refs/platoon/base' | git update-ref --stdin
rm -f .git/FETCH_HEAD .git/ORIG_HEAD .git/MERGE_HEAD
git reflog expire --expire=now --all
git gc --prune=now --quiet
git rev-list --all --not HEAD {base} | wc -l
"""


def prepare_workspace(
    instance: dict, *, rollout_timeout: int = 1800, turn_rewards: bool = False,
    workspace_config: dict | None = None,
) -> tuple[BaseWorkspace, HookConfig | None]:
    """Start the configured workspace and validate its prebuilt SWE-rebench testbed."""
    config = WorkspaceConfig.model_validate(workspace_config or {})
    instance_id = str(instance["instance_id"])
    repo_path = "/testbed"
    quoted_repo_path = shlex.quote(repo_path)

    last_error: Exception | None = None
    for attempt in range(1, NUM_RETRIES_SANDBOX_START + 1):
        workspace: BaseWorkspace | None = None
        try:
            if config.type == "apptainer":
                assert config.apptainer is not None
                workspace = config.apptainer.create_workspace(instance)
            else:
                workspace = _modal_workspace(instance, rollout_timeout=rollout_timeout)
            clean = workspace.execute_command(
                f"cd {quoted_repo_path} && "
                "git config --global --add safe.directory /testbed && "
                "git reset --hard HEAD && git clean -fd",
                timeout=300,
            )
            if clean.exit_code != 0:
                raise RuntimeError(f"Testbed cleanup failed: {clean.stderr}")
            if config.clean_git_history:
                history = workspace.execute_command(
                    f"cd {quoted_repo_path} && " + HISTORY_CLEANUP.format(base=shlex.quote(str(instance["base_commit"]))),
                    timeout=600,
                )
                out = getattr(history, "stdout", "") or ""
                left = out.strip().splitlines()[-1:]
                if history.exit_code != 0 or left != ["0"]:
                    logger.warning("Git history cleanup incomplete for %s (exit %s, extra commits %s): %s",
                                   instance_id, history.exit_code, left, getattr(history, "stderr", ""))
            activate = workspace.execute_command(
                f"cat >> ~/.bashrc <<'EOF'\n{ACTIVATE_TESTBED}EOF", timeout=60,
            )
            if activate.exit_code != 0:
                # The agent can still activate the environment itself, as the prompt describes.
                logger.warning("Could not pre-activate testbed for %s: %s", instance_id, activate.stderr)

            instance["repo_path"] = repo_path
            hook_config = install_capture_hook(workspace, instance) if turn_rewards else None
            logger.info(
                "%s workspace for %s is ready at %s using SDK image %s",
                config.type,
                instance_id,
                repo_path,
                SDK_SHORT_SHA,
            )
            return workspace, hook_config
        except Exception as error:
            last_error = error
            if workspace is not None:
                workspace.cleanup()
            if attempt < NUM_RETRIES_SANDBOX_START:
                logger.warning(
                    "%s workspace setup attempt %s/%s failed for %s: %s",
                    config.type,
                    attempt,
                    NUM_RETRIES_SANDBOX_START,
                    instance_id,
                    error,
                )

    raise RuntimeError(
        f"Error preparing {config.type} workspace for instance {instance_id}: {last_error}"
    )


def get_instruction(instance: dict, prompt_path: str) -> str:
    prompts_dir = os.path.dirname(prompt_path)
    template = Environment(loader=FileSystemLoader(prompts_dir)).get_template(
        os.path.basename(prompt_path)
    )
    return template.render(instance=instance)


def prepare_llm(config: RolloutConfig) -> LLM:
    model_name = config.model_name
    if not model_name:
        raise ValueError("RolloutConfig.model_name must be set")
    if not model_name.startswith(("openai/", "litellm_proxy/")):
        model_name = "openai/" + model_name

    return LLM(
        usage_id="agent",
        model=model_name,
        num_retries=2,
        base_url=config.model_endpoint,
        api_key=config.model_api_key or "sk-xxx",
        temperature=config.inference_params.temperature,
        max_input_tokens=config.extra.get("max_input_tokens"),
        max_output_tokens=config.inference_params.max_completion_tokens,
        extra_headers=config.extra.get("llm_extra_headers"),
        litellm_extra_body={
            "include_stop_str_in_output": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )


def prepare_agent(llm: LLM, minimal_tools: bool = False) -> Agent:
    """The agent. minimal_tools keeps terminal, file_editor and finish (no think, task_tracker)."""
    tools = get_default_tools(enable_browser=False)
    extra = {}
    if minimal_tools:
        from openhands.tools.task_tracker import TaskTrackerTool

        tools = [tool for tool in tools if tool.name != TaskTrackerTool.name]
        extra["include_default_tools"] = ["FinishTool"]
    return Agent(
        llm=llm,
        tools=tools,
        system_prompt_kwargs={"cli_mode": True},
        condenser=None,
        **extra,
    )


async def run_rollout(task: Task, config: RolloutConfig) -> dict | TrajectoryCollection:
    env: SWERebenchEnv | None = None
    workspace: BaseWorkspace | None = None
    rollout_start = time.perf_counter()
    rollout_timeout = config.timeout or 1800
    episode_timeout = rollout_timeout + 480
    prepare_workspace_s: float | None = None
    prompt_build_s: float | None = None
    agent_init_s: float | None = None
    agent_loop_s: float | None = None
    cleanup_total_s = 0.0
    status = "started"
    error_detail: str | None = None
    events_path: str | None = None
    collection_id: str | None = None

    async def run_cleanup() -> None:
        nonlocal cleanup_total_s
        cleanup_start = time.perf_counter()
        try:
            if env is not None:
                await asyncio.wait_for(env.close(), timeout=180)
        except (asyncio.TimeoutError, asyncio.CancelledError, Exception) as error:
            logger.warning("Environment cleanup failed for task %s: %s", task.id, error)
        finally:
            if workspace is not None:
                try:
                    await asyncio.to_thread(workspace.cleanup)
                except (asyncio.CancelledError, Exception) as error:
                    logger.warning("Workspace cleanup failed for task %s: %s", task.id, error)
            cleanup_total_s += time.perf_counter() - cleanup_start

    try:
        if config.verbose:
            print(
                f"[run_rollout] Process {os.getpid()}: Starting rollout for task {task.id}",
                flush=True,
            )
        instance: dict = task.misc
        prepare_workspace_start = time.perf_counter()
        try:
            workspace, hook_config = await asyncio.to_thread(
                prepare_workspace, instance, rollout_timeout=rollout_timeout,
                turn_rewards=config.extra.get("turn_rewards", False),
                workspace_config=config.extra.get("workspace"),
            )
            prepare_workspace_s = time.perf_counter() - prepare_workspace_start
        except Exception as error:
            prepare_workspace_s = time.perf_counter() - prepare_workspace_start
            status = "workspace_setup_failed"
            error_detail = str(error)
            raise RuntimeError(f"Workspace setup failed for task {task.id}: {error}") from error

        prompt_path = (Path(__file__).parent / "prompts" / config.extra.get("user_prompt", USER_PROMPT_FILENAME)).resolve()
        if not prompt_path.exists():
            raise FileNotFoundError(f"User prompt path {prompt_path} not found")
        prompt_build_start = time.perf_counter()
        task.goal = get_instruction(instance, str(prompt_path))
        prompt_build_s = time.perf_counter() - prompt_build_start
        task.max_steps = config.max_steps if config.max_steps is not None else 100

        agent_init_start = time.perf_counter()
        minimal_tools = bool(config.extra.get("minimal_tools", False))
        agent = prepare_agent(prepare_llm(config), minimal_tools=minimal_tools)
        env = SWERebenchEnv(
            task=task,
            agent=agent,
            workspace=workspace,
            conversation_timeout=rollout_timeout,
            wait_for_completion=True,
            hook_config=hook_config,
            use_binary_reward=config.extra.get("use_binary_reward", False),
            turn_rewards=config.extra.get("turn_rewards", False),
            test_run_reward=float(config.extra.get("test_run_reward", 0.0)),
            immediate_regression_penalty=bool(
                config.extra.get("immediate_regression_penalty", False)),
            file_editor_penalty=float(config.extra.get("file_editor_penalty", 0.05)),
            full_localization_when_resolved=bool(config.extra.get("full_localization_when_resolved", False)),
            p2p_flat_penalty=float(config.extra.get("p2p_flat_penalty", 0.0)),
            p2p_gate_alpha=float(config.extra.get("p2p_gate_alpha", 0.0)),
            test_execution_backend=config.extra.get("test_execution_backend", "modal"),
            test_execution_server_url=config.extra.get("test_execution_server_url"),
            reward_artifact_dir=config.output_dir,
        )
        agent_init_s = time.perf_counter() - agent_init_start

        trajectory_collection = TrajectoryCollection()
        current_trajectory_collection.set(trajectory_collection)
        collection_id = trajectory_collection.id
        events_path = os.path.join(
            config.output_dir,
            "events",
            f"events_{task.id}_{trajectory_collection.id}.jsonl",
        )
        trajectory_collection.register_event_handlers(
            JsonlFileSink(
                events_path,
                collection_id=trajectory_collection.id,
                process_id=os.getpid(),
            )
        )

        # reset() waits for the run and freezes its events before act()/step().
        # OpenHands enforces task.max_steps; consume the full history here.
        episode_task = asyncio.create_task(
            run_episode(
                OpenHandsAgent(), env, timeout=config.step_timeout, enforce_step_budget=False,
            )
        )
        agent_loop_start = time.perf_counter()
        try:
            await asyncio.wait_for(episode_task, timeout=episode_timeout)
            if env.turn_reward_error is not None:
                raise RuntimeError(f"Turn reward evaluation failed: {env.turn_reward_error}")
            agent_loop_s = time.perf_counter() - agent_loop_start
        except asyncio.TimeoutError as error:
            agent_loop_s = time.perf_counter() - agent_loop_start
            status = "timeout"
            error_detail = (
                str(error) or f"Rollout and evaluation timed out after {episode_timeout} seconds"
            )
            raise
        except Exception as error:
            agent_loop_s = time.perf_counter() - agent_loop_start
            status = "run_episode_failed"
            error_detail = str(error)
            raise

        # Match issue-resolution-legacy: do not discard completed trajectories
        # based on finish/error/budget status. The workflow also uses
        # filter_errors=False so every emitted agent token remains trainable.
        status = "success"
        if config.return_dict:
            return current_trajectory_collection.get().to_dict()
        return current_trajectory_collection.get()
    except Exception as error:
        if status == "started":
            status = "error"
            error_detail = str(error)
        if config.verbose:
            print(f"Error running rollout for task {task.id}: {error}", flush=True)
        raise
    finally:
        await run_cleanup()
        print(
            "ROLLOUT_TIMING "
            + json.dumps(
                {
                    "task_id": task.id,
                    "collection_id": collection_id,
                    "pid": os.getpid(),
                    "status": status,
                    "error": error_detail,
                    "prepare_workspace_s": prepare_workspace_s,
                    "prompt_build_s": prompt_build_s,
                    "agent_init_s": agent_init_s,
                    "agent_loop_s": agent_loop_s,
                    "cleanup_total_s": cleanup_total_s,
                    "total_rollout_s": time.perf_counter() - rollout_start,
                    "events_path": events_path,
                },
                sort_keys=True,
            ),
            flush=True,
        )
