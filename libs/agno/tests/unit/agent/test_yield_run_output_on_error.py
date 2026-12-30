"""Streaming runs with yield_run_output=True must yield the terminal RunOutput after a RunErrorEvent."""

from typing import Any, AsyncIterator, Iterator

from agno.agent import Agent
from agno.exceptions import InputCheckError
from agno.models.base import Model
from agno.models.response import ModelResponse
from agno.run.agent import RunErrorEvent, RunOutput
from agno.run.base import RunStatus


class ExplodingModel(Model):
    def __init__(self) -> None:
        super().__init__(id="exploding", name="exploding", provider="test")

    def __deepcopy__(self, memo: dict) -> "ExplodingModel":
        return type(self)()

    def invoke(self, *args: Any, **kwargs: Any) -> ModelResponse:
        raise RuntimeError("boom")

    async def ainvoke(self, *args: Any, **kwargs: Any) -> ModelResponse:
        raise RuntimeError("boom")

    def invoke_stream(self, *args: Any, **kwargs: Any) -> Iterator[ModelResponse]:
        raise RuntimeError("boom")
        yield  # pragma: no cover

    async def ainvoke_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ModelResponse]:
        raise RuntimeError("boom")
        yield  # pragma: no cover

    def _parse_provider_response(self, response: Any, **kwargs: Any) -> ModelResponse:
        return response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response


def _blocking_hook(run_input, **kwargs):
    raise InputCheckError("blocked by guardrail")


async def _ablocking_hook(run_input, **kwargs):
    raise InputCheckError("blocked by guardrail")


def _assert_error_then_output(events):
    kinds = [type(e).__name__ for e in events]
    assert any(isinstance(e, RunErrorEvent) for e in events), f"no RunErrorEvent in {kinds}"
    assert any(isinstance(e, RunOutput) for e in events), f"no RunOutput in {kinds}"
    err_idx = max(i for i, e in enumerate(events) if isinstance(e, RunErrorEvent))
    assert isinstance(events[-1], RunOutput), f"last item is not RunOutput: {kinds}"
    assert events.index(events[-1]) > err_idx
    assert events[-1].status == RunStatus.error


def test_sync_stream_generic_error_yields_run_output():
    agent = Agent(model=ExplodingModel(), telemetry=False)
    events = list(agent.run("hi", stream=True, stream_events=True, yield_run_output=True))
    _assert_error_then_output(events)


async def test_async_stream_generic_error_yields_run_output():
    agent = Agent(model=ExplodingModel(), telemetry=False)
    events = [e async for e in agent.arun("hi", stream=True, stream_events=True, yield_run_output=True)]
    _assert_error_then_output(events)


def test_sync_stream_input_guardrail_error_yields_run_output():
    agent = Agent(model=ExplodingModel(), pre_hooks=[_blocking_hook], telemetry=False)
    events = list(agent.run("hi", stream=True, stream_events=True, yield_run_output=True))
    _assert_error_then_output(events)


async def test_async_stream_input_guardrail_error_yields_run_output():
    agent = Agent(model=ExplodingModel(), pre_hooks=[_ablocking_hook], telemetry=False)
    events = [e async for e in agent.arun("hi", stream=True, stream_events=True, yield_run_output=True)]
    _assert_error_then_output(events)


def test_sync_stream_error_does_not_yield_run_output_by_default():
    agent = Agent(model=ExplodingModel(), telemetry=False)
    events = list(agent.run("hi", stream=True, stream_events=True))
    assert any(isinstance(e, RunErrorEvent) for e in events)
    assert not any(isinstance(e, RunOutput) for e in events)


async def test_async_stream_error_does_not_yield_run_output_by_default():
    agent = Agent(model=ExplodingModel(), telemetry=False)
    events = [e async for e in agent.arun("hi", stream=True, stream_events=True)]
    assert any(isinstance(e, RunErrorEvent) for e in events)
    assert not any(isinstance(e, RunOutput) for e in events)


def test_sync_stream_error_run_output_is_stored_before_close():
    from agno.db.in_memory import InMemoryDb

    db = InMemoryDb()
    agent = Agent(model=ExplodingModel(), db=db, telemetry=False)
    stream = agent.run("hi", session_id="s1", stream=True, stream_events=True, yield_run_output=True)
    output = None
    for item in stream:
        if isinstance(item, RunOutput):
            output = item
            break
    stream.close()
    assert output is not None
    assert output.status == RunStatus.error
    stored = agent.get_run_output(run_id=output.run_id, session_id="s1")
    assert stored is not None
    assert stored.status == RunStatus.error


async def test_async_stream_error_run_output_is_stored_before_close():
    from agno.db.in_memory import InMemoryDb

    db = InMemoryDb()
    agent = Agent(model=ExplodingModel(), db=db, telemetry=False)
    stream = agent.arun("hi", session_id="s1", stream=True, stream_events=True, yield_run_output=True)
    output = None
    async for item in stream:
        if isinstance(item, RunOutput):
            output = item
            break
    await stream.aclose()
    assert output is not None
    assert output.status == RunStatus.error
    stored = await agent.aget_run_output(run_id=output.run_id, session_id="s1")
    assert stored is not None
    assert stored.status == RunStatus.error
