"""Every provider attempt leaves one INFO line with model and token counts.

The line is the operator's cost receipt: it names the model and effort that
actually ran (primary or fallback) and the provider-reported token usage.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from openai import AsyncOpenAI, LengthFinishReasonError
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from src.config import ModelConfig
from src.llm import capture, executor, registry
from src.llm.backend import CompletionResult as BackendCompletionResult
from src.llm.backends.openai import OpenAIBackend
from src.llm.executor import _emit_call_telemetry  # pyright: ignore[reportPrivateUsage]
from src.llm.runtime import AttemptPlan
from src.llm.structured_output import (
    StructuredOutputError,
    note_attempt_usage,
    take_attempt_usage,
)
from src.llm.types import LLMTelemetryContext
from src.utils.representation import PromptRepresentation

_MODEL = "meta/muse-spark-1.2-contributor"


def _plan(*, is_fallback: bool = False, attempt: int = 1) -> AttemptPlan:
    # Production callers pass no per-call effort, so the plan carries None and
    # the configured effort lives on selected_config. The log must report it.
    return AttemptPlan(
        provider="openai",
        model="meta/muse-spark-1.2-contributor",
        client=object(),  # pyright: ignore[reportArgumentType]
        thinking_budget_tokens=None,
        reasoning_effort=None,
        selected_config=ModelConfig(
            model="meta/muse-spark-1.2-contributor",
            transport="openai",
            thinking_effort="medium",
        ),
        attempt=attempt,
        retry_attempts=3,
        is_fallback=is_fallback,
    )


def test_success_logs_model_effort_and_tokens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="src.llm.executor"):
        _emit_call_telemetry(
            plan=_plan(),
            telemetry=LLMTelemetryContext(call_purpose="deriver.representation"),
            provider="openai",
            model="meta/muse-spark-1.2-contributor",
            max_tokens=16000,
            started_at=time.perf_counter(),
            messages=[],
            tools=None,
            tool_choice=None,
            was_stream=False,
            result=BackendCompletionResult(
                content="{}",
                input_tokens=1200,
                output_tokens=340,
                cache_read_input_tokens=800,
            ),
            error=None,
        )

    lines = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("LLM_CALL")
    ]
    assert len(lines) == 1
    line = lines[0]
    assert "purpose=deriver.representation" in line
    assert "model=meta/muse-spark-1.2-contributor" in line
    assert "effort=medium" in line
    assert "attempt=1/3" in line
    assert "fallback=false" in line
    assert "outcome=success" in line
    assert "input_tokens=1200" in line
    assert "cache_read_tokens=800" in line
    assert "output_tokens=340" in line


def test_failed_fallback_attempt_logs_error_class(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="src.llm.executor"):
        _emit_call_telemetry(
            plan=_plan(is_fallback=True, attempt=3),
            telemetry=None,
            provider="openai",
            model="grok-4.3",
            max_tokens=16000,
            started_at=time.perf_counter(),
            messages=[],
            tools=None,
            tool_choice=None,
            was_stream=False,
            result=None,
            error=TimeoutError("upstream timed out"),
        )

    lines = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("LLM_CALL")
    ]
    assert len(lines) == 1
    line = lines[0]
    assert "model=grok-4.3" in line
    assert "fallback=true" in line
    assert "outcome=error" in line
    assert "error=TimeoutError" in line
    assert "input_tokens=0" in line


@pytest.fixture
def no_provider() -> Iterator[None]:
    """Stand in for the provider client and keep telemetry events local, the
    way tests/llm/test_failed_attempt_capture.py drives the executor."""
    capture.clear_exporters()
    with (
        patch.object(registry, "CLIENTS", {"openai": object()}),
        patch.object(executor, "backend_for_provider", return_value=object()),
        patch("src.telemetry.events.emit"),
    ):
        yield
    capture.clear_exporters()


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_provider")
async def test_a_failed_attempt_logs_the_tokens_the_provider_billed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A reasoning model spent its whole budget thinking: the provider billed
    # the attempt, then the backend raised because there was no text to parse.
    async def billed_then_empty(*_args: Any, **_kwargs: Any) -> BackendCompletionResult:
        note_attempt_usage(900, 16000)
        raise StructuredOutputError(
            f"Model {_MODEL} hit max_tokens before producing output"
        )

    with (
        patch.object(
            executor,
            "execute_completion",
            new=AsyncMock(side_effect=billed_then_empty),
        ),
        caplog.at_level(logging.INFO, logger="src.llm.executor"),
        pytest.raises(StructuredOutputError),
    ):
        await executor.honcho_llm_call_inner(
            "openai",
            _MODEL,
            "hello",
            max_tokens=16000,
            plan=_plan(),
            telemetry=None,
        )

    lines = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("LLM_CALL")
    ]
    assert len(lines) == 1
    fields = dict(part.split("=", 1) for part in lines[0].split()[1:])
    assert fields["outcome"] == "error"
    assert fields["error"] == "StructuredOutputError"
    assert fields["input_tokens"] == "900"
    assert fields["output_tokens"] == "16000"


@pytest.mark.asyncio
async def test_the_openai_backend_notes_billed_tokens_before_the_empty_output_error() -> (
    None
):
    take_attempt_usage()  # drop usage an earlier test left in this context
    truncated = ChatCompletion(
        id="truncated",
        object="chat.completion",
        created=0,
        model=_MODEL,
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content=""),
                finish_reason="length",
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=900, completion_tokens=16000, total_tokens=16900
        ),
    )
    client = AsyncMock(spec=AsyncOpenAI)
    client.chat.completions.parse = AsyncMock(
        side_effect=LengthFinishReasonError(completion=truncated)
    )

    with pytest.raises(
        StructuredOutputError, match="hit max_tokens before producing output"
    ):
        await OpenAIBackend(client).complete(
            model=_MODEL,
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=16000,
            response_format=PromptRepresentation,
        )

    assert take_attempt_usage() == (900, 16000, 0, 0)
