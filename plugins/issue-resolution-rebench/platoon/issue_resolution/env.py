import asyncio
import logging
import shlex
from pathlib import Path

from openhands.sdk.workspace import BaseWorkspace
from platoon.openhands.env import OpenHandsEnv
from platoon.utils.openhands_utils import group_actions, is_finished
from platoon.issue_resolution.test_execution_reward.test_execution_reward import (
    TEST_EXECUTION_BACKENDS, compute_test_execution_reward,
)
from platoon.issue_resolution.localization_reward.localization_reward import compute_localization_reward, score_sources
from platoon.issue_resolution.tool_error_reward.tool_json_error import compute_tool_json_error_reward
from platoon.issue_resolution.tool_error_reward.agent_error_event import compute_agent_error_reward
from platoon.issue_resolution.tool_error_reward.str_replace_errors import compute_str_replace_reward
from platoon.issue_resolution.test_run_reward.schedule import schedule_test_rewards
from platoon.issue_resolution.turn_snapshots import (
    EMPTY_PATCH_HASH, capture_command, completion_snapshots, download_snapshots,
)
logger = logging.getLogger(__name__)

# The test-execution fields of a snapshot's scores, and their values for the empty patch.
EMPTY_TEST_SCORES = {"binary_reward": 0.0, "f2p_pass_fraction": 0.0, "p2p_fail_fraction": 0.0, "composite_reward": 0.0}

def remove_binary_files_from_git():
    """
    Generate a bash command to remove binary files from git staging.
    Returns:
        str: A bash command that removes binary files from git staging
    """
    return """
    for file in $(git status --porcelain | grep -E "^(M| M|\\?\\?|A| A)" | cut -c4-); do
        if [ -f "$file" ] && (file "$file" | grep -q "executable" || \\
            git check-attr binary "$file" | grep -q "binary: set"); then
            git rm -f "$file" 2>/dev/null || rm -f "$file"
            echo "Removed: $file"
        fi
    done
    """.strip()


def extract_patch_from_environment(
    workspace: BaseWorkspace,
    repo_path: str,
    base_commit: str = "HEAD",
):
    workspace.execute_command(f"cd {repo_path} ; git add -A")
    workspace.execute_command(
        f"cd {repo_path} && "
        f"git config --global user.email 'evaluation@openhands.dev' && "
        f"git config --global user.name 'OpenHands Evaluation' && "
        f'git config --global core.pager ""'
    )
    workspace.execute_command(f"cd {repo_path} && {remove_binary_files_from_git()}")
    git_patch_result = workspace.execute_command(
        f"cd {repo_path}; git diff --no-color --cached {shlex.quote(base_commit)}"
    )
    if git_patch_result.exit_code != 0:
        logger.error(f"git diff command failed with exit code {git_patch_result.exit_code} and stderr: {git_patch_result.stderr} {git_patch_result.stdout}")
    git_patch = git_patch_result.stdout
    return git_patch

class SWERebenchEnv(OpenHandsEnv):
    def __init__(
        self, task, agent, workspace, *, use_binary_reward: bool = False,
        turn_rewards: bool = False, reward_artifact_dir: str | None = None,
        test_run_reward: float = 0.0, immediate_regression_penalty: bool = False,
        file_editor_penalty: float = 0.05, full_localization_when_resolved: bool = False,
        p2p_flat_penalty: float = 0.0, p2p_gate_alpha: float = 0.0, test_execution_backend: str = "modal",
        test_execution_server_url: str | None = None,
        **kwargs,
    ):
        super().__init__(task=task, agent=agent, workspace=workspace, **kwargs)
        self._terminal_result = None
        self._use_binary_reward = use_binary_reward
        self._turn_rewards_enabled = turn_rewards
        # Turn rewards only: the reward for each interval's last meaningful test run (0 disables it),
        # and whether score drops are charged on the turn they happen instead of at the end.
        self._test_run_reward = test_run_reward
        self._immediate_regression_penalty = immediate_regression_penalty
        # Turn rewards only: the size of the penalty for a turn with a file_editor error.
        self._file_editor_penalty = file_editor_penalty
        # Turn rewards only: a patch that resolves the task gets localization credit 1, so a valid fix
        # outside the gold locations is not penalised. The credit is still a function of the patch, so
        # the per-turn deltas telescope as before and a later break takes it back.
        self._full_localization_when_resolved = full_localization_when_resolved
        # Turn rewards only: with p2p_flat_penalty > 0, P2P failures leave the test score (which becomes
        # 0.5 * binary + 0.5 * F2P pass fraction) and form a flat state, -p2p_flat_penalty while any P2P test
        # fails and 0 otherwise. Its change is an immediate reward: the edit that breaks the tests gets
        # -p2p_flat_penalty, the edit that repairs them +p2p_flat_penalty, other turns 0, so earlier turns keep
        # their localization credit. 0 keeps the composite test score's -0.1 * P2P fail fraction.
        self._p2p_flat_penalty = p2p_flat_penalty
        # Turn rewards only, the alternative to p2p_flat_penalty: with p2p_gate_alpha > 0, P2P failures leave the
        # test score as well (0.5 * binary + 0.5 * F2P pass fraction), and while any P2P test fails the patch keeps
        # only 1 - p2p_gate_alpha of its localization credit and test score. The gate is part of the score, so its
        # changes are discounted like the other deltas: the edit that breaks the P2P tests gives back
        # p2p_gate_alpha of the credit earned so far, the repair returns it, earlier turns see both, and a broken
        # patch never scores below the empty patch. 0 disables it; 1 makes a broken patch worth nothing.
        if not 0.0 <= p2p_gate_alpha <= 1.0:
            raise ValueError("p2p_gate_alpha must be between 0 and 1")
        if p2p_gate_alpha and p2p_flat_penalty:
            raise ValueError("p2p_gate_alpha and p2p_flat_penalty are alternatives: set one of them")
        self._p2p_gate_alpha = p2p_gate_alpha
        self._previous_p2p_broken = False
        # Turn rewards only: a failed test evaluation (the patch did not apply in the evaluation container, or
        # the evaluation crashed) says nothing about the patch's tests, so its turn keeps the test results of the
        # last evaluated patch (the empty patch's zeros at first) instead of scoring zeros.
        self._last_test_scores = dict(EMPTY_TEST_SCORES)
        self._previous_p2p_state = 0.0
        # Where patches' tests run: "modal", or "apptainer" (the job's test-execution server at
        # test_execution_server_url, see apptainer_test_server.py).
        if test_execution_backend not in TEST_EXECUTION_BACKENDS:
            raise ValueError(f"test_execution_backend must be one of {TEST_EXECUTION_BACKENDS}")
        if test_execution_backend == "apptainer" and not test_execution_server_url:
            raise ValueError("test_execution_backend 'apptainer' requires test_execution_server_url")
        self._test_execution = {"backend": test_execution_backend, "server_url": test_execution_server_url}
        self._test_execution_semaphore = asyncio.Semaphore(8)
        self._snapshot_scores = {}
        self._completion_snapshots = {}
        self._test_run_rewards, self._test_run_details = {}, {}
        self._previous_patch_hash = EMPTY_PATCH_HASH
        self._best_localization = self._best_test = 0.0
        self._previous_localization = self._previous_test = 0.0
        self.turn_reward_error = None
        self._reward_artifact_dir = Path(reward_artifact_dir) if reward_artifact_dir else None
        if turn_rewards:
            if not self._wait_for_completion:
                raise ValueError("Turn rewards require wait_for_completion=True")
            if use_binary_reward:
                raise ValueError("Turn rewards require dense rewards")
            if self._reward_artifact_dir is None:
                raise ValueError("Turn rewards require a reward_artifact_dir")
            if p2p_flat_penalty and not immediate_regression_penalty:
                raise ValueError("p2p_flat_penalty requires immediate_regression_penalty")
            if p2p_gate_alpha and not immediate_regression_penalty:
                raise ValueError("p2p_gate_alpha requires immediate_regression_penalty")
        elif p2p_flat_penalty:
            raise ValueError("p2p_flat_penalty requires turn rewards")
        elif p2p_gate_alpha:
            raise ValueError("p2p_gate_alpha requires turn rewards")

    async def reset(self):
        if not self._turn_rewards_enabled:
            return await super().reset()
        self.turn_reward_error = None
        self._previous_patch_hash = EMPTY_PATCH_HASH
        self._best_localization = self._best_test = 0.0
        self._previous_localization = self._previous_test = 0.0
        self._last_test_scores = dict(EMPTY_TEST_SCORES)
        self._previous_p2p_state = 0.0
        self._previous_p2p_broken = False
        try:
            observation = await super().reset()
            # Generation has finished. Reuse the SDK action/completion IDs;
            # the normal step loop will handle action/observation pairing.
            events = self._state.conversation_state.events
            self._completion_snapshots = completion_snapshots(events, capture_command(self._task.misc))
            snapshots = await asyncio.to_thread(
                download_snapshots, self._workspace, self._reward_artifact_dir,
            )
            snapshots.setdefault(EMPTY_PATCH_HASH, {"patch": ""})
            results = await asyncio.gather(*(self._score_snapshot(s) for s in snapshots.values()))
            self._snapshot_scores = dict(zip(snapshots, results, strict=True))
            # The test-run reward needs the whole rollout: an interval's last test is known only
            # once the next source edit (or the end) is reached.
            _, action_to_completion, _, _ = group_actions(events)
            self._test_run_rewards, self._test_run_details = schedule_test_rewards(
                events, action_to_completion, self._completion_snapshots, snapshots,
                self._test_run_reward, self._task.misc.get("repo_path", "/testbed"),
            )
            return observation
        except Exception as error:
            # run_episode logs ordinary exceptions and returns its partial
            # trajectory. run_rollout must reject that result, not train on zeros.
            self.turn_reward_error = str(error) or type(error).__name__
            raise

    async def _score_snapshot(self, snapshot):
        if not snapshot["patch"]:
            # Assume initial F2P failures, P2P passes, and no localized edits.
            return {"localization_reward": 0.0, "composite_reward": 0.0,
                    "binary_reward": 0.0, "f2p_pass_fraction": 0.0, "p2p_fail_fraction": 0.0}
        async with self._test_execution_semaphore:
            test, info = await compute_test_execution_reward(
                snapshot["patch"], self._task.misc, **self._test_execution)
        try:
            localization, details = await asyncio.to_thread(
                score_sources, snapshot["patch"], snapshot["before_sources"],
                snapshot["after_sources"], self._task.misc.get("file_changes"),
            )
        except Exception as error:
            # Preserve the existing localization processor's error-to-zero policy.
            localization, details = 0.0, {"status": "error", "error": str(error)}
            if snapshot.get("source_errors"):
                details["source_errors"] = snapshot["source_errors"]
        return {**info, "composite_reward": test,
                "localization_reward": localization, "localization": details}

    def _evaluate_turn(self):
        step = self._current_step
        completion = step.misc["action_misc"]["completion_id"]
        patch_hash = self._completion_snapshots.get(completion, self._previous_patch_hash)
        scores = self._snapshot_scores[patch_hash]
        final = is_finished(self._state)
        carried = bool(scores.get("evaluation_error"))
        if carried:
            tests = self._last_test_scores
        else:
            tests = self._last_test_scores = {key: float(scores.get(key, 0.0)) for key in EMPTY_TEST_SCORES}
        localization = scores["localization_reward"]
        p2p_broken = tests["p2p_fail_fraction"] > 0
        if self._p2p_flat_penalty or self._p2p_gate_alpha:
            test = 0.5 * tests["binary_reward"] + 0.5 * tests["f2p_pass_fraction"]
        else:
            test = tests["composite_reward"]
        p2p_state = -self._p2p_flat_penalty if self._p2p_flat_penalty and p2p_broken else 0.0
        if self._full_localization_when_resolved and tests["binary_reward"] == 1.0:
            localization = 1.0
        # A resolved patch passes every P2P test, so the gate never touches the full localization credit above.
        p2p_gate = 1.0 - self._p2p_gate_alpha if p2p_broken else 1.0
        localization, test = p2p_gate * localization, p2p_gate * test
        if self._immediate_regression_penalty:
            # Change since the previous turn, drops included: they sum to the final score.
            dl, dt = localization - self._previous_localization, test - self._previous_test
        else:
            # Gains over the best so far; the final turn settles any drop from that best.
            dl, dt = localization - self._best_localization, test - self._best_test
            if not final:
                dl, dt = max(dl, 0.0), max(dt, 0.0)
        self._previous_localization, self._previous_test = localization, test
        self._best_localization = max(self._best_localization, localization)
        self._best_test = max(self._best_test, test)

        events = [*(step.action_events or []), *(step.observation_events or [])]
        json_reward, json_info = compute_tool_json_error_reward(events)
        agent_reward, agent_info = compute_agent_error_reward(events)
        _, editor_info = compute_str_replace_reward(events)
        penalties = {
            "tool_json_penalty": -0.05 if json_reward == 0 else 0.0,
            "agent_error_penalty": -0.05 if agent_reward == 0 else 0.0,
            "file_editor_penalty": -self._file_editor_penalty if editor_info["file_editor_errors"] else 0.0,
        }
        if self._p2p_flat_penalty:
            # The P2P state's change, on this turn only: -p2p_flat_penalty when this turn's edit broke the
            # P2P tests, +p2p_flat_penalty when it repaired them.
            penalties["p2p_penalty"] = p2p_state - self._previous_p2p_state
        self._previous_p2p_state = p2p_state
        # With either P2P option: whether this turn's patch is the one that broke the P2P tests (for metrics).
        p2p_options = bool(self._p2p_flat_penalty or self._p2p_gate_alpha)
        p2p_break = p2p_options and p2p_broken and not self._previous_p2p_broken
        self._previous_p2p_broken = p2p_broken
        test_run_reward = self._test_run_rewards.get(completion, 0.0)
        reward = 0.30 * dl + 0.70 * dt + sum(penalties.values()) + test_run_reward
        info = {
            **json_info, **agent_info, **editor_info, **penalties,
            # The tool penalties, part of this turn's reward: PPO discounts them with gamma=0 when
            # ppo.immediate_rewards is on.
            "immediate_reward": sum(penalties.values()),
            "test_run_reward": test_run_reward,
            **self._test_run_details.get(completion, {}),
            "reward_mode": "turn", "patch_hash": patch_hash,
            "snapshot_unchanged": patch_hash == self._previous_patch_hash,
            # localization_reward is the patch's F1 score; localization_credit is what the reward used.
            "localization_reward": scores["localization_reward"], "localization_credit": localization,
            "composite_reward": test,
            "localization_delta": dl, "test_execution_delta": dt,
            "final_settlement": final, "total_reward": reward,
            "p2p_state": p2p_state, "p2p_gate": p2p_gate, "p2p_break": p2p_break,
            "evaluation_carried_forward": carried,
        }
        if final or patch_hash != self._previous_patch_hash:
            info.update(scores)
            # The test score the reward used: the snapshot's own composite, or 0.5 * binary + 0.5 * F2P with
            # p2p_flat_penalty or p2p_gate_alpha (times the gate); after a failed evaluation, the carried-forward
            # results.
            info.update({**tests, "composite_reward": test})
        self._previous_patch_hash = patch_hash
        return reward, info

    async def evaluate(self) -> tuple[float, dict]:
        if self._turn_rewards_enabled:
            try:
                return self._evaluate_turn()
            except Exception as error:
                self.turn_reward_error = str(error) or type(error).__name__
                raise
        if not is_finished(self._state):
            return 0.0, {}

        if self._terminal_result is not None:
            return self._terminal_result

        instance: dict = self._task.misc

        info = {}

        # --- extract model patch ---
        try:
            model_patch = extract_patch_from_environment(
                workspace=self._workspace,
                repo_path=instance["repo_path"],
                base_commit=instance.get("base_commit", "HEAD"),
            )
        except Exception as e:
            logger.warning("Failed to extract model patch: %s", e)
            model_patch = ""
            info["patch_extraction_error"] = "Failed to extract model patch: " + str(e)

        # Read dirty sources, reset to base_commit, and score locally.
        info["model_patch"] = model_patch
        localization_reward, localization_info = await asyncio.to_thread(
            compute_localization_reward, model_patch, instance, self._workspace
        )
        info["localization"] = localization_info
        info["localization_reward"] = localization_reward

        # Execute tests on Modal
        test_execution_reward, test_execution_info = await compute_test_execution_reward(
            model_patch, instance, **self._test_execution)
        info.update(test_execution_info)
        # Compute tool_json_error_reward
        tool_json_error_reward, tool_json_error_reward_info = compute_tool_json_error_reward(self._state.conversation_state.events)
        info.update(tool_json_error_reward_info)

        # Compute agent_error_event_reward
        agent_error_event_reward, agent_error_event_reward_info = compute_agent_error_reward(self._state.conversation_state.events)
        info.update(agent_error_event_reward_info)

        str_replace_reward, str_replace_reward_info = compute_str_replace_reward(self._state.conversation_state.events)
        info.update(str_replace_reward_info)

        # reward weights
        TEST_EXECUTION_REWARD_WEIGHT = 0.70
        LOCALIZATION_REWARD_WEIGHT = 0.15
        TOOL_JSON_ERROR_REWARD_WEIGHT = 0.05
        AGENT_ERROR_EVENT_REWARD_WEIGHT = 0.05
        STR_REPLACE_REWARD_WEIGHT = 0.05

        reward = (test_execution_reward * TEST_EXECUTION_REWARD_WEIGHT) + \
                 (localization_reward * LOCALIZATION_REWARD_WEIGHT) + \
                 (tool_json_error_reward * TOOL_JSON_ERROR_REWARD_WEIGHT) + \
                 (agent_error_event_reward * AGENT_ERROR_EVENT_REWARD_WEIGHT) + \
                 (str_replace_reward * STR_REPLACE_REWARD_WEIGHT)
        # Select the training reward after computing all component diagnostics.
        if self._use_binary_reward:
            reward = float(test_execution_info.get("binary_reward", 0.0))
        self._terminal_result = (reward, info)
        return self._terminal_result
