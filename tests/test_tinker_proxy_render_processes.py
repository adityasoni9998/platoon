"""Prompts rendered in worker processes (train.render_processes) must match rendering in the trainer."""

import asyncio
import json
import threading
from concurrent.futures.process import BrokenProcessPool
from unittest.mock import Mock

import pytest
import tinker

from platoon.train.tinker.proxy import TinkerLLM, build_renderer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
RENDERER = "qwen3_instruct_exact"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": f"The {name} tool.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    }
    for name in ("terminal", "file_editor")
]


def call(call_id, name, command):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps({"command": command})}}


def conversation(turns):
    """A system prompt as OpenHands sends it (text blocks), then tool-calling turns, two of them parallel."""
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "You are a coding agent.\n"},
                                       {"type": "text", "text": "Fix the issue.", "cache_control": {"type": "ephemeral"}}]},
        {"role": "user", "content": [{"type": "text", "text": "The parser drops 'quoted \"strings\"' — ünïcode too."}]},
    ]
    for turn in range(turns):
        calls = [call(f"c{turn}a", "terminal", f"grep -rn 'def parse' src/ # {turn}")]
        if turn % 2:
            calls.append(call(f"c{turn}b", "file_editor", f"view /testbed/src/parser_{turn}.py"))
        messages.append({"role": "assistant", "content": f"Step {turn}: let me look.", "tool_calls": calls})
        for tool_call in calls:
            messages.append({"role": "tool", "tool_call_id": tool_call["id"], "name": tool_call["function"]["name"],
                             "content": [{"type": "text", "text": "".join(f"line {i}: x = {turn} * {i}\n"
                                                                          for i in range(50))}]})
    messages.append({"role": "assistant", "content": "The fix is ready."})
    messages.append({"role": "user", "content": "Please verify it."})
    return messages


@pytest.fixture(scope="module")
def renderer():
    try:
        return build_renderer(MODEL, RENDERER)
    except Exception as error:  # the tokenizer is not cached on this machine
        pytest.skip(f"cannot load {MODEL}'s tokenizer: {error}")


@pytest.mark.asyncio
async def test_worker_processes_render_the_same_tokens(renderer):
    tokenizer, renderer = renderer
    provider = TinkerLLM(model_name=MODEL, renderer=renderer, tokenizer=tokenizer, sampling_client=None,
                         render_processes=2, renderer_name=RENDERER)
    try:
        for turns in (0, 1, 5, 12):
            # litellm passes unpicklable objects too (its logging object): only messages and tools travel.
            kwargs = {"messages": conversation(turns), "logging_obj": threading.Lock(),
                      "optional_params": {"tools": TOOLS, "temperature": 1.0, "max_tokens": 4096}}
            expected = provider._prepare_model_input(**dict(kwargs))
            rendered = await provider._render_prompt(dict(kwargs))
            assert rendered.to_ints() == expected.to_ints()
            assert rendered == expected
        # Without tools, and many calls at once.
        plain = [{"messages": conversation(turns)} for turns in range(8)]
        results = await asyncio.gather(*(provider._render_prompt(dict(kwargs)) for kwargs in plain))
        assert [r.to_ints() for r in results] == [provider._prepare_model_input(**dict(k)).to_ints() for k in plain]
    finally:
        if provider._render_pool is not None:
            provider._render_pool.shutdown()


@pytest.mark.asyncio
async def test_broken_pool_renders_on_a_thread_and_restarts():
    renderer = Mock()
    renderer.build_generation_prompt.return_value = tinker.ModelInput.from_ints([1, 2, 3])
    provider = TinkerLLM(model_name="test", renderer=renderer, tokenizer=Mock(), sampling_client=None,
                         render_processes=1, renderer_name="unused")
    broken = Mock()
    broken.submit.side_effect = BrokenProcessPool("a worker died")
    provider._render_pool = broken

    result = await provider._render_prompt({"messages": [{"role": "user", "content": "hi"}]})

    assert result.to_ints() == [1, 2, 3]
    assert provider._render_pool is None
    broken.shutdown.assert_called_once()


@pytest.mark.parametrize("processes,renderer_name", [(-1, "r"), (2, None)])
def test_render_processes_arguments_are_checked(processes, renderer_name):
    with pytest.raises(ValueError):
        TinkerLLM(model_name="test", renderer=Mock(), tokenizer=Mock(), sampling_client=None,
                  render_processes=processes, renderer_name=renderer_name)
