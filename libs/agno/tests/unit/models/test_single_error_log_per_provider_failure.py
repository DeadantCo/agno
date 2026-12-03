import logging
from types import SimpleNamespace

import httpx
import openai
import pytest

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.utils import log as log_module


class _Collect(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def collected(monkeypatch):
    """Route the agno loggers to a collector, regardless of what earlier tests configured."""
    handler = _Collect()
    loggers = {name: logging.getLogger(name) for name in ("agno", "agno-team", "agno-workflow")}
    saved = {name: (lg.handlers[:], lg.level, lg.disabled, lg.propagate) for name, lg in loggers.items()}
    for lg in loggers.values():
        lg.handlers[:] = [handler]
        lg.setLevel(logging.DEBUG)
        lg.disabled = False
        lg.propagate = False
    monkeypatch.setattr(log_module, "agent_logger", loggers["agno"])
    monkeypatch.setattr(log_module, "team_logger", loggers["agno-team"])
    monkeypatch.setattr(log_module, "workflow_logger", loggers["agno-workflow"])
    monkeypatch.setattr(log_module, "logger", loggers["agno"])
    logging.disable(logging.NOTSET)
    try:
        yield handler
    finally:
        for name, lg in loggers.items():
            lg.handlers[:], lg.level, lg.disabled, lg.propagate = saved[name]


def _bad_request():
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(400, request=request, json={"error": {"message": "Invalid value for 'messages'."}})
    return openai.BadRequestError("Error code: 400 - Invalid value for 'messages'.", response=response, body=None)


def _error_records(handler):
    return [f"{r.levelname} {r.getMessage()}" for r in handler.records if r.levelno >= logging.ERROR]


def test_non_retryable_provider_failure_logs_single_error(collected):
    def create(**kwargs):
        raise _bad_request()

    model = OpenAIChat(id="gpt-test", api_key="test", retries=2)
    model.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)), is_closed=lambda: False
    )
    run = Agent(model=model).run("hi")

    assert run.status.value == "ERROR"
    errors = _error_records(collected)
    assert len(errors) == 1, errors


async def test_non_retryable_provider_failure_logs_single_error_async(collected):
    async def create(**kwargs):
        raise _bad_request()

    model = OpenAIChat(id="gpt-test", api_key="test", retries=2)
    model.async_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)), is_closed=lambda: False
    )
    run = await Agent(model=model).arun("hi")

    assert run.status.value == "ERROR"
    errors = _error_records(collected)
    assert len(errors) == 1, errors
