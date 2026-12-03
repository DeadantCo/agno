import logging
from types import SimpleNamespace

import httpx
import openai

from agno.agent import Agent
from agno.models.openai import OpenAIChat


class _Collect(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)


def test_non_retryable_provider_failure_logs_single_error():
    handler = _Collect()
    loggers = [logging.getLogger(n) for n in ("agno", "agno-team")]
    saved = [lg.handlers[:] for lg in loggers]
    for lg in loggers:
        lg.handlers[:] = [handler]
    try:

        def create(**kwargs):
            request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
            response = httpx.Response(
                400, request=request, json={"error": {"message": "Invalid value for 'messages'."}}
            )
            raise openai.BadRequestError(
                "Error code: 400 - Invalid value for 'messages'.", response=response, body=None
            )

        model = OpenAIChat(id="gpt-test", api_key="test", retries=2)
        model.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)), is_closed=lambda: False
        )
        run = Agent(model=model).run("hi")
    finally:
        for lg, h in zip(loggers, saved):
            lg.handlers[:] = h

    assert run.status.value == "ERROR"
    errors = [f"{r.levelname} {r.getMessage()}" for r in handler.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1, errors


async def test_non_retryable_provider_failure_logs_single_error_async():
    handler = _Collect()
    loggers = [logging.getLogger(n) for n in ("agno", "agno-team")]
    saved = [lg.handlers[:] for lg in loggers]
    for lg in loggers:
        lg.handlers[:] = [handler]
    try:

        async def create(**kwargs):
            request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
            response = httpx.Response(
                400, request=request, json={"error": {"message": "Invalid value for 'messages'."}}
            )
            raise openai.BadRequestError(
                "Error code: 400 - Invalid value for 'messages'.", response=response, body=None
            )

        model = OpenAIChat(id="gpt-test", api_key="test", retries=2)
        model.async_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)), is_closed=lambda: False
        )
        run = await Agent(model=model).arun("hi")
    finally:
        for lg, h in zip(loggers, saved):
            lg.handlers[:] = h

    assert run.status.value == "ERROR"
    errors = [f"{r.levelname} {r.getMessage()}" for r in handler.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1, errors
