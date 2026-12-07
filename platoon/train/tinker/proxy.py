# Adapted and modified from: https://github.com/microsoft/agent-lightning/blob/main/examples/tinker/agl_tinker/llm.py

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import uuid
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextvars import ContextVar
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Type,
    TypeGuard,
    TypeVar,
    cast,
    get_origin,
)

import litellm
import tinker
from litellm.exceptions import ContextWindowExceededError
from litellm.llms.custom_llm import CustomLLM
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    Choices,
    ModelResponse,
    Usage,
)
from litellm.types.utils import Message as LitellmMessage
from litellm.utils import custom_llm_setup
from tinker.types import ModelInput, SampleResponse, SamplingParams
from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.renderers import Message as TinkerMessage
from tinker_cookbook.renderers import Renderer, get_renderer
from tinker_cookbook.renderers import ToolCall as TinkerToolCall
from tinker_cookbook.renderers import ToolSpec
from tinker_cookbook.tokenizer_utils import get_tokenizer
from transformers import AutoProcessor, PreTrainedTokenizer

from platoon.train.tinker.qwen3_exact_renderer import register_qwen3_exact_renderer
from platoon.train.tinker.qwen35_renderer import register_qwen35_renderer

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class TinkerLLMInteraction:
    obs: tinker.ModelInput
    action: TokensWithLogprobs


proxy_interactions: ContextVar[dict[str, TinkerLLMInteraction]] = ContextVar("proxy_interactions")


class TinkerLLMProxySession:
    _token: object | None = None

    def __enter__(self) -> TinkerLLMProxySession:
        self._token = proxy_interactions.set({})
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._token is not None:
            proxy_interactions.reset(self._token)
            self._token = None

    async def __aenter__(self) -> TinkerLLMProxySession:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        return self.__exit__(exc_type, exc_value, traceback)

    @property
    def interactions(self) -> dict[str, TinkerLLMInteraction]:
        return proxy_interactions.get()


def generate_id(prefix: str) -> str:
    """Generate a unique ID with the given prefix.

    Args:
        prefix: String prefix for the generated ID.

    Returns:
        A unique identifier string.
    """
    return prefix + str(uuid.uuid4())


class TinkerLLM(CustomLLM):
    """LiteLLM provider that proxies Tinker's sampling client.

    Attributes:
        model_name: The HuggingFace model identifier.
        renderer: Prompt renderer for formatting messages.
        tokenizer: Tokenizer for the model.
        sampling_client: Tinker sampling client for generation.
        max_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperature.
        top_k: Top-k sampling parameter.
        top_p: Nucleus sampling parameter.
    """

    def __init__(
        self,
        *,
        model_name: str,
        renderer: Renderer,
        tokenizer: PreTrainedTokenizer,
        sampling_client: tinker.SamplingClient,
        max_tokens: int = 4096,
        temperature: float = 1.0,
        top_k: int = -1,
        top_p: float = 1.0,
        context_window_length: int | None = None,
        render_processes: int = 0,
        renderer_name: str | None = None,
        renderer_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the TinkerLLM.

        With render_processes > 0, async calls render their prompts in that many worker processes,
        each holding the same renderer (rebuilt from model_name, renderer_name and renderer_kwargs),
        so tokenization no longer holds this process's GIL. 0 renders on a thread, as before.
        """
        if render_processes < 0:
            raise ValueError(f"render_processes must be >= 0, got {render_processes}")
        if render_processes and renderer_name is None:
            raise ValueError("render_processes needs renderer_name to rebuild the renderer in the workers")
        self.model_name = model_name
        self.renderer = renderer
        self.tokenizer = tokenizer
        self.sampling_client = sampling_client
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.context_window_length = context_window_length
        self.render_processes = render_processes
        self.renderer_name = renderer_name
        self.renderer_kwargs = dict(renderer_kwargs or {})
        self._render_pool: ProcessPoolExecutor | None = None
        self._version: int = 0

    @property
    def version(self) -> int:
        """Get the current checkpoint version."""
        return self._version

    def set_version(self, version: int) -> None:
        """Set the checkpoint version.

        Args:
            version: The version number to set.
        """
        self._version = version

    def increment_version(self) -> int:
        """Increment and return the checkpoint version.

        Returns:
            The new version number after incrementing.
        """
        self._version += 1
        return self._version

    def update_sampling_client(self, sampling_client: tinker.SamplingClient, increment_version: bool = True) -> None:
        """Update the sampling client used for generation.

        Args:
            sampling_client: New Tinker sampling client to use.
            increment_version: Whether to increment the version after update.
        """
        self.sampling_client = sampling_client
        if increment_version:
            self.increment_version()

    def _canonicalize_messages(self, messages: Any) -> List[TinkerMessage]:
        # Note: We avoid using TypeAdapter for strict validation because TinkerMessage
        # contains ImagePart which has PIL.Image.Image that Pydantic can't handle.
        # Instead, we cast directly since we expect the messages to already be in
        # the correct format (coming from LiteLLM or manually constructed).
        if not isinstance(messages, list):
            raise ValueError(f"Expected list of messages, got {type(messages)}")
        out: list[TinkerMessage] = []
        for message in messages:
            if hasattr(message, "model_dump"):
                message = message.model_dump(mode="json", exclude_none=True)
            tinker_message: TinkerMessage = {
                "role": message["role"],
                "content": message.get("content") or "",
            }
            if "name" in message:
                tinker_message["name"] = message["name"]
            if "tool_call_id" in message:
                tinker_message["tool_call_id"] = message["tool_call_id"]
            if "tool_calls" in message:
                tinker_message["tool_calls"] = [
                    TinkerToolCall.model_validate(tool_call) for tool_call in message["tool_calls"]
                ]
            out.append(tinker_message)
        return out

    def _validate_role(self, role: str) -> TypeGuard[Literal["assistant", "user", "system", "tool", "function"]]:
        if role not in ["assistant", "user", "system", "tool", "function"]:
            raise ValueError(f"Invalid role: {role}")
        return True

    def _parse_tool_call(self, tool_call: TinkerToolCall) -> ChatCompletionMessageToolCall:
        return ChatCompletionMessageToolCall(
            id=tool_call.id or generate_id("tinker-tool-call-"),
            function={
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments,
            },
            type="function",
        )

    def _normalize_message_content(self, content: Any) -> str:
        """Convert tinker-cookbook structured content parts to plain text for LiteLLM."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    part_type = part.get("type")
                    if part_type == "text":
                        parts.append(str(part.get("text", "")))
                    elif part_type == "thinking":
                        parts.append(str(part.get("thinking", "")))
                    elif part_type == "image":
                        # LiteLLM's Message model expects plain string content on this path.
                        # Drop image payloads but keep a marker so content is not silently empty.
                        parts.append("[image]")
                    else:
                        parts.append(str(part))
                else:
                    parts.append(str(part))
            return "".join(parts)
        return str(content)

    def _convert_openai_tools(self, tools: list[dict[str, Any]]) -> list[ToolSpec]:
        """Convert OpenAI-format tool dicts to renderer ToolSpec."""
        out: list[ToolSpec] = []
        for tool in tools:
            if tool.get("type") != "function":
                continue
            func = tool["function"]
            out.append(
                ToolSpec(
                    name=func["name"],
                    description=func.get("description", ""),
                    parameters=func.get("parameters", {}),
                )
            )
        return out

    def _prepare_messages_with_tools(
        self,
        messages: list[TinkerMessage],
        tools: list[dict[str, Any]],
    ) -> list[TinkerMessage]:
        """Inject tool declarations into the message list via the renderer."""
        tool_specs = self._convert_openai_tools(tools)

        system_prompt = ""
        remaining: list[TinkerMessage]
        if messages and messages[0]["role"] == "system":
            content = messages[0].get("content") or ""
            # OpenHands sends text-block lists when native tool calling is enabled.
            # Preserve those instructions when adding the renderer's tool schema.
            system_prompt = self._normalize_message_content(content)
            remaining = list(messages[1:])
        else:
            remaining = list(messages)

        prefix = self.renderer.create_conversation_prefix_with_tools(tool_specs, system_prompt)
        return prefix + remaining

    def _get_optional_params(
        self,
        kwargs: Dict[str, Any],
        keys: List[str],
        expected_type: Type[T],
        validate_fn: Callable[[T], bool],
        default_value: T,
    ) -> T:
        optional_params = cast(Dict[str, Any], kwargs.get("optional_params", {}))
        if not isinstance(optional_params, dict):  # type: ignore
            raise ValueError(f"Invalid optional params type: {type(optional_params)}")
        for key in keys:
            if key in optional_params:
                value = optional_params[key]
                # Handle parameterized generics like list[str] by extracting the origin type
                origin = get_origin(expected_type)
                check_type = origin if origin is not None else expected_type
                # Allow int for float params (e.g., top_p=1 instead of top_p=1.0)
                if check_type is float:
                    if not isinstance(value, (int, float)):
                        raise ValueError(f"Invalid {key} type: {type(value)}")
                    value = float(value)  # Convert int to float
                elif not isinstance(value, check_type):
                    raise ValueError(f"Invalid {key} type: {type(value)}")
                if not validate_fn(value):
                    raise ValueError(f"Invalid {key}. Did not pass validation: {value}")
                return value
        return default_value

    def _prepare_model_input(self, **kwargs: Any) -> ModelInput:
        """LiteLLM messages -> Tinker ModelInput."""
        messages = kwargs.pop("messages", None)
        canonical_messages = self._canonicalize_messages(messages)
        optional_params = cast(Dict[str, Any], kwargs.get("optional_params", {}))
        if not isinstance(optional_params, dict):  # type: ignore
            raise ValueError(f"Invalid optional params type: {type(optional_params)}")
        tools = optional_params.get("tools")
        if tools:
            canonical_messages = self._prepare_messages_with_tools(canonical_messages, tools)
        return self.renderer.build_generation_prompt(canonical_messages)

    def _get_render_pool(self) -> ProcessPoolExecutor:
        # Created on first use, so processes that only import this module start no workers.
        # spawn: the trainer runs threads, which fork would copy in an arbitrary state.
        if self._render_pool is None:
            self._render_pool = ProcessPoolExecutor(
                max_workers=self.render_processes,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_render_worker,
                initargs=(self.model_name, self.renderer_name, self.renderer_kwargs),
            )
        return self._render_pool

    async def _render_prompt(self, kwargs: Dict[str, Any]) -> ModelInput:
        """Run _prepare_model_input on a thread, or in a worker process with render_processes."""
        if not self.render_processes:
            return await asyncio.to_thread(self._prepare_model_input, **kwargs)
        # _prepare_model_input reads only the messages and the tools; litellm's other arguments
        # (its logging object and clients) cannot be pickled.
        optional_params = cast(Dict[str, Any], kwargs.get("optional_params", {}))
        worker_params = {"tools": optional_params["tools"]} if "tools" in optional_params else {}
        if optional_params.get("tools") and hasattr(self.renderer, "remember_tools"):
            # Renderers that parse with the tools' schemas (Qwen3.5) learn them while building the prompt, which
            # happens in a worker here; parse_response runs in this process.
            self.renderer.remember_tools(self._convert_openai_tools(optional_params["tools"]))
        pool = self._get_render_pool()
        try:
            return await asyncio.get_running_loop().run_in_executor(
                pool, _render_in_worker, kwargs.get("messages"), worker_params
            )
        except BrokenProcessPool:
            # A worker died. Render this call here so the request still succeeds, and start a
            # fresh pool on the next call.
            logger.exception("Prompt render worker pool broke; rendering on a thread and restarting the pool")
            if self._render_pool is pool:
                self._render_pool = None
            pool.shutdown(wait=False, cancel_futures=True)
            return await asyncio.to_thread(self._prepare_model_input, **kwargs)

    def _parse_response(self, model_input: ModelInput, response: SampleResponse) -> ModelResponse:
        """Tinker Response -> LiteLLM Response.

        The response carries neither per-token logprobs nor the prompt token ids: no client reads them,
        and building them per call (two pydantic objects per sampled token, plus the whole prompt) was the
        main source of allocation churn and full GC pauses in the trainer. Training records the sampled
        tokens and logprobs from the Tinker response itself (see _record_interaction).
        """
        choices: List[Choices] = []
        completion_token_count = 0
        for seq in response.sequences:
            completion_token_count += len(seq.tokens)
            parsed_response, parse_success = self.renderer.parse_response(seq.tokens)
            if parse_success:
                role = parsed_response["role"]
                if not self._validate_role(role):
                    assert False, "This should never happen"
                # FIXME: The content should not be still there if tool call has been parsed.
                content = self._normalize_message_content(parsed_response["content"])
                # NOTE(yuge): I thought about adding this to make it more robust to empty responses,
                # but later I found it's a configuration error in my renderer. So I think it's better
                # to just log a warning and go with the default path.
                # if not content:
                #     raise ValueError("Parsed content is empty. Original response: " + str(response))
                tool_calls = parsed_response.get("tool_calls", None)
                if tool_calls:
                    tool_calls = [self._parse_tool_call(tool_call) for tool_call in tool_calls]
                finish_reason = "tool_calls" if tool_calls else seq.stop_reason
                choices.append(
                    Choices(
                        message=LitellmMessage(role=role, content=content, tool_calls=tool_calls),
                        finish_reason=finish_reason,
                        token_ids=seq.tokens,
                    )
                )
            else:
                # logger.warning(f"Failed to parse response: {parsed_response}")
                # Go with the default path
                choices.append(
                    Choices(
                        message=LitellmMessage(
                            role="assistant",
                            content=self._normalize_message_content(parsed_response["content"]),
                        ),
                        finish_reason=seq.stop_reason,
                        token_ids=seq.tokens,
                    )
                )
        prompt_token_count = model_input.length
        return ModelResponse(
            id=generate_id("tinker-sampling-"),
            model=self.model_name,
            choices=choices,
            usage=Usage(
                prompt_tokens=prompt_token_count,
                completion_tokens=completion_token_count,
                total_tokens=prompt_token_count + completion_token_count,
            ),
        )

    def _record_interaction(
        self, model_input: ModelInput, model_response: ModelResponse, response: SampleResponse
    ) -> None:
        # Record the sampled tokens and logprobs straight from the Tinker response, keyed by the
        # completion id the agent sees.
        assert len(response.sequences) == 1
        seq = response.sequences[0]
        interaction = TinkerLLMInteraction(
            obs=model_input,
            action=TokensWithLogprobs(tokens=seq.tokens, maybe_logprobs=list(seq.logprobs or [])),
        )
        proxy_interactions.get()[model_response.id] = interaction

    def _check_context_window_length(self, model_input: ModelInput, max_completion_tokens: int) -> None:
        prompt_length = model_input.length
        total_sequence_length = prompt_length + max_completion_tokens
        if self.context_window_length is not None and total_sequence_length > self.context_window_length:
            raise ContextWindowExceededError(
                f"Prompt length plus max_tokens exceeds the model's context window: "
                f"{prompt_length} prompt tokens + {max_completion_tokens} max_tokens > "
                f"{self.context_window_length} context window length.",
                model=self.model_name,
                llm_provider="platoon-tinker",
            )

    async def acompletion(self, **kwargs: Any) -> ModelResponse:  # type: ignore
        """Main entrypoint for LiteLLM to call."""
        import asyncio
        import time

        max_tokens = self._get_optional_params(
            kwargs, ["max_completion_tokens", "max_tokens"], int, lambda x: x >= 0, self.max_tokens
        )
        temperature = self._get_optional_params(
            kwargs, ["temperature"], float, lambda x: 0.0 <= x <= 2.0, self.temperature
        )
        top_k = self._get_optional_params(kwargs, ["top_k"], int, lambda x: True, self.top_k)
        top_p = self._get_optional_params(kwargs, ["top_p"], float, lambda x: 0.0 <= x <= 1.0, self.top_p)
        stop_sequences = self._get_optional_params(
            kwargs, ["stop"], list, lambda x: True, self.renderer.get_stop_sequences()
        )
        model_input = await self._render_prompt(kwargs)
        self._check_context_window_length(model_input, max_tokens)
        params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop=stop_sequences,
        )
        start_time = time.perf_counter()

        # Timeout for sample_async to prevent infinite hangs (10 minutes)
        SAMPLE_TIMEOUT_SECONDS = 600
        try:
            result = await asyncio.wait_for(
                self.sampling_client.sample_async(prompt=model_input, sampling_params=params, num_samples=1),
                timeout=SAMPLE_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            elapsed = time.perf_counter() - start_time
            logger.error(f"sample_async timed out after {elapsed:.1f}s (timeout={SAMPLE_TIMEOUT_SECONDS}s)")
            raise TimeoutError(f"Tinker sample_async timed out after {SAMPLE_TIMEOUT_SECONDS}s")
        except Exception as e:
            elapsed = time.perf_counter() - start_time
            logger.exception(f"sample_async failed after {elapsed:.1f}s: {e}")
            raise
        elapsed = time.perf_counter() - start_time
        if elapsed > 30.0:
            logger.warning(f"sample_async took {elapsed:.1f}s (slow)")
        final_response = await asyncio.to_thread(self._parse_response, model_input, result)
        self._record_interaction(model_input, final_response, result)
        return final_response

    def completion(self, **kwargs: Any) -> ModelResponse:  # type: ignore
        """Main entrypoint for LiteLLM to call."""
        max_tokens = self._get_optional_params(
            kwargs, ["max_completion_tokens", "max_tokens"], int, lambda x: x >= 0, self.max_tokens
        )
        temperature = self._get_optional_params(
            kwargs, ["temperature"], float, lambda x: 0.0 <= x <= 2.0, self.temperature
        )
        top_k = self._get_optional_params(kwargs, ["top_k"], int, lambda x: True, self.top_k)
        top_p = self._get_optional_params(kwargs, ["top_p"], float, lambda x: 0.0 <= x <= 1.0, self.top_p)
        stop_sequences = self._get_optional_params(
            kwargs, ["stop"], list, lambda x: True, self.renderer.get_stop_sequences()
        )
        model_input = self._prepare_model_input(**kwargs)
        self._check_context_window_length(model_input, max_tokens)
        params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop=stop_sequences,
        )
        result = self.sampling_client.sample(prompt=model_input, sampling_params=params, num_samples=1)
        final_response = self._parse_response(model_input, result)
        self._record_interaction(model_input, final_response, result)
        return final_response

    def as_model_list(self) -> list[dict]:
        """Generate model configuration for LiteLLM proxy.

        Returns:
            List containing model configuration dict for LiteLLM.
        """
        return [
            {
                "model_name": self.model_name,
                "litellm_params": {
                    "model": f"platoon-tinker/{self.model_name}",
                },
            }
        ]

    def rewrite_litellm_custom_providers(self) -> TinkerLLM:
        """Register this TinkerLLM as a custom provider in LiteLLM.

        !!! warning
            This method modifies the global LiteLLM state, which could interfere with other tests in the
            same process.

        Returns:
            Self for method chaining.
        """
        litellm.custom_provider_map = [{"provider": "platoon-tinker", "custom_handler": self}]
        custom_llm_setup()
        return self


@dataclass
class ModelInfo:
    llm: TinkerLLM
    model_name: str
    base_url: str
    api_key: str


# The renderer of a prompt render worker process (TinkerLLM.render_processes).
_render_worker_llm: TinkerLLM | None = None


def _init_render_worker(model_name: str, renderer_name: str, renderer_kwargs: dict[str, Any]) -> None:
    global _render_worker_llm
    tokenizer, renderer = build_renderer(model_name, renderer_name, renderer_kwargs)
    # Only _prepare_model_input runs here, which needs no sampling client.
    _render_worker_llm = TinkerLLM(model_name=model_name, renderer=renderer, tokenizer=tokenizer, sampling_client=None)


def _render_in_worker(messages: Any, optional_params: Dict[str, Any]) -> ModelInput:
    assert _render_worker_llm is not None, "render worker was not initialized"
    return _render_worker_llm._prepare_model_input(messages=messages, optional_params=optional_params)


def build_renderer(
    model_name: str,
    renderer_name: str,
    renderer_kwargs: dict[str, Any] | None = None,
) -> tuple[PreTrainedTokenizer, Renderer]:
    """The tokenizer and renderer for a model: the trainer's and its render workers' alike."""
    tokenizer = get_tokenizer(model_name)
    image_processor = None
    try:
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    except Exception as e:
        logger.debug("Could not load AutoProcessor for %s: %s", model_name, e)
    else:
        processor_tokenizer = getattr(processor, "tokenizer", None)
        if processor_tokenizer is not None:
            tokenizer = processor_tokenizer
        image_processor = getattr(processor, "image_processor", None)

    register_qwen3_exact_renderer()
    register_qwen35_renderer()
    renderer = get_renderer(renderer_name, tokenizer, image_processor=image_processor, model_name=model_name)
    for key, value in (renderer_kwargs or {}).items():
        if not hasattr(renderer, key):
            raise ValueError(f"Renderer '{renderer_name}' does not support renderer_kwargs['{key}']")
        setattr(renderer, key, value)
    return tokenizer, renderer


def register_tinker_llm(
    model_name: str,
    renderer_name: str,
    context_window_length: int | None = None,
    renderer_kwargs: dict[str, Any] | None = None,
    render_processes: int = 0,
) -> ModelInfo:
    """
    Register the TinkerLLMProxy as a custom provider in LiteLLM.

    Args:
        model_name: HuggingFace model identifier (e.g., "Qwen/Qwen3-30B-A3B-Instruct-2507").
        renderer_name: Renderer type for prompt formatting (e.g., "qwen3", "qwen3_instruct").
        context_window_length: Context window length for the model. Defaults to None.
        renderer_kwargs: Optional renderer attribute overrides applied after construction.
        render_processes: Worker processes that render prompts for async calls (0: a thread, as before).
    """
    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(base_model=model_name)
    tokenizer, renderer = build_renderer(model_name, renderer_name, renderer_kwargs)

    tinker_llm = TinkerLLM(
        model_name=model_name,
        sampling_client=sampling_client,
        renderer=renderer,
        tokenizer=tokenizer,
        context_window_length=context_window_length,
        render_processes=render_processes,
        renderer_name=renderer_name,
        renderer_kwargs=renderer_kwargs,
    )
    tinker_llm.rewrite_litellm_custom_providers()
    base_url = "None"
    api_key = "None"
    model_name = "platoon-tinker/" + model_name
    return ModelInfo(llm=tinker_llm, model_name=model_name, base_url=base_url, api_key=api_key)
