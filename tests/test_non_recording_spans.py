# Copyright AGNTCY Contributors (https://github.com/agntcy)
# SPDX-License-Identifier: Apache-2.0

"""Decorated functions must keep working when their span is not recorded.

``OTEL_SDK_DISABLED=true`` and samplers that drop a trace both hand the
decorators a ``NonRecordingSpan``, which has no ``attributes`` or ``status``.
"""

import asyncio

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF

from ioa_observe.sdk.decorators import agent, graph, task, tool, workflow
from ioa_observe.sdk.tracing import runtime_event_emitter, session_start
from ioa_observe.sdk.tracing.tracing import TracerWrapper


@pytest.fixture(params=["sdk_disabled", "sampled_out"], autouse=True)
def unrecorded_spans(request, monkeypatch):
    if request.param == "sdk_disabled":
        monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
        provider = TracerProvider()
    else:
        provider = TracerProvider(sampler=ALWAYS_OFF)
    monkeypatch.setattr(
        TracerWrapper, "get_tracer", lambda self: provider.get_tracer(__name__)
    )
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)


@pytest.fixture
def tool_completed_events(monkeypatch):
    events = []
    monkeypatch.setattr(
        runtime_event_emitter,
        "_emit_to_otel_logs",
        lambda event, span_context: events.append(event),
    )
    return lambda: [e for e in events if e["event.name"] == "tool.completed"]


@pytest.mark.parametrize("decorator", [agent, graph, task, tool, workflow])
def test_sync_function_returns_its_result(decorator):
    @decorator(name="unrecorded")
    def echo(value):
        assert not trace.get_current_span().is_recording()
        return value

    with session_start():
        assert echo("hi") == "hi"


@pytest.mark.parametrize("decorator", [agent, graph, task, tool, workflow])
def test_async_function_returns_its_result(decorator):
    @decorator(name="unrecorded")
    async def echo(value):
        return value

    with session_start():
        assert asyncio.run(echo("hi")) == "hi"


def test_generator_yields_its_items():
    @agent(name="unrecorded")
    def items():
        yield 1
        yield 2

    with session_start():
        assert list(items()) == [1, 2]


@pytest.mark.parametrize("decorator", [agent, tool, workflow])
def test_original_exception_is_raised(decorator):
    @decorator(name="unrecorded")
    def fail():
        raise ValueError("user error")

    with session_start(), pytest.raises(ValueError, match="user error"):
        fail()


def test_tool_outcome_is_still_reported(tool_completed_events):
    @tool(name="works")
    def works():
        return "done"

    @tool(name="breaks")
    def breaks():
        raise ValueError("user error")

    with session_start():
        works()
        with pytest.raises(ValueError):
            breaks()

    ok, failed = tool_completed_events()
    assert ok["tool.status"] == "success"
    assert failed["tool.status"] == "error"
    assert failed["tool.error.message"] == "user error"


def test_nested_calls_do_not_share_state(tool_completed_events):
    @tool(name="inner")
    def inner():
        raise ValueError("inner error")

    @tool(name="outer")
    def outer():
        try:
            inner()
        except ValueError:
            return "recovered"

    @workflow(name="flow")
    def flow():
        return outer()

    with session_start():
        assert flow() == "recovered"

    # One event per tool, and none for the workflow that called them.
    assert [(e["tool.name"], e["tool.status"]) for e in tool_completed_events()] == [
        ("inner", "error"),
        ("outer", "success"),
    ]
