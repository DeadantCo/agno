import logging
from typing import List

import pytest
from pydantic import BaseModel

import agno.utils.log as agno_log
from agno.exceptions import RetryAgentRun, StopAgentRun
from agno.tools import tool
from agno.tools.function import FunctionCall
from agno.utils.functions import get_function_call


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.records: List[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def records():
    # Tools log through whichever logger is active now; an earlier test may have switched it (e.g. to the team logger).
    logger = agno_log.logger
    handler = _Capture()
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield handler.records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


@tool
async def async_retry(order_id: str) -> str:
    """Place an order."""
    raise RetryAgentRun("The order was refused.")


@tool
def sync_stop(order_id: str) -> str:
    """Place an order."""
    raise StopAgentRun("Stop.")


@tool
async def async_fail(order_id: str) -> str:
    """Look an order up."""
    raise ValueError("order has no number")


@tool
def sync_fail(order_id: str) -> str:
    """Look an order up."""
    raise ValueError("order has no number")


@tool
def send_reply(reply_text: str) -> str:
    """Send a reply."""
    return "sent"


class _Order(BaseModel):
    number: int


@tool
def build_order(raw: str) -> str:
    """Build an order."""
    _Order(number=raw)  # type: ignore[arg-type]
    return "ok"


for _f in (async_retry, sync_stop, async_fail, sync_fail, send_reply, build_order):
    _f.process_entrypoint()


@pytest.mark.asyncio
async def test_async_retry_agent_run_not_logged(records):
    with pytest.raises(RetryAgentRun):
        await FunctionCall(function=async_retry, arguments={"order_id": "A-1"}).aexecute()
    assert records == []


def test_sync_stop_agent_run_not_logged(records):
    with pytest.raises(StopAgentRun):
        FunctionCall(function=sync_stop, arguments={"order_id": "A-1"}).execute()
    assert records == []


@pytest.mark.asyncio
async def test_async_tool_failure_logged_once_as_error(records):
    result = await FunctionCall(function=async_fail, arguments={"order_id": "A-1"}).aexecute()
    assert result.status == "failure"
    assert [r.levelno for r in records] == [logging.ERROR]
    assert records[0].exc_info


def test_sync_tool_failure_logged_once_as_error(records):
    result = FunctionCall(function=sync_fail, arguments={"order_id": "A-1"}).execute()
    assert result.status == "failure"
    assert [r.levelno for r in records] == [logging.ERROR]
    assert records[0].exc_info


@pytest.mark.asyncio
async def test_async_invalid_arguments_logged_as_warning(records):
    result = await FunctionCall(function=send_reply, arguments={"message": "hi"}).aexecute()
    assert result.status == "failure"
    assert [r.levelno for r in records] == [logging.WARNING]
    assert not records[0].exc_info


def test_sync_invalid_arguments_logged_as_warning(records):
    result = FunctionCall(function=send_reply, arguments={"message": "hi"}).execute()
    assert result.status == "failure"
    assert [r.levelno for r in records] == [logging.WARNING]
    assert not records[0].exc_info


def test_validation_error_inside_tool_body_stays_error(records):
    result = FunctionCall(function=build_order, arguments={"raw": "abc"}).execute()
    assert result.status == "failure"
    assert [r.levelno for r in records] == [logging.ERROR]
    assert records[0].exc_info


def test_unknown_tool_logged_as_warning(records):
    assert get_function_call(name="cancel_order", arguments="{}", functions={"send_reply": send_reply}) is None
    assert [r.levelno for r in records] == [logging.WARNING]


def test_bad_json_arguments_logged_as_warning(records):
    call = get_function_call(name="send_reply", arguments="{not json", functions={"send_reply": send_reply})
    assert call is not None and call.error
    assert [r.levelno for r in records] == [logging.WARNING]
