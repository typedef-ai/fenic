"""Temperature reaches Anthropic in the request body.

anthropic>=1.0 removed `temperature` from `messages.create()`/`.stream()`, so
passing it as a keyword argument raises TypeError. `extra_body` sends the same
JSON on every SDK version. API version 2026-10-21, which anthropic>=2.0 sends,
rejects `temperature` on every model, so it is left out there.
"""

import asyncio

import pytest

anthropic = pytest.importorskip("anthropic")

from anthropic.types import Usage  # noqa: E402

from fenic._inference.anthropic.anthropic_batch_chat_completions_client import (  # noqa: E402
    AnthropicBatchCompletionsClient,
)
from fenic._inference.rate_limit_strategy import (  # noqa: E402
    SeparatedTokenRateLimitStrategy,
)
from fenic._inference.types import (  # noqa: E402
    FenicCompletionsRequest,
    LMRequestMessages,
)

MODEL = "claude-haiku-4-5"


def _payload_for(monkeypatch, temperature, api_version=None):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = AnthropicBatchCompletionsClient(
        model=MODEL,
        rate_limit_strategy=SeparatedTokenRateLimitStrategy(
            rpm=100, input_tpm=10_000, output_tpm=10_000
        ),
    )
    if api_version is not None:
        client._client = client._client.with_options(
            default_headers={"anthropic-version": api_version}
        )
    payloads = []

    async def _stream(payload):
        payloads.append(payload)
        return "hello", Usage(input_tokens=1, output_tokens=1)

    monkeypatch.setattr(client, "_handle_text_streaming_response", _stream)
    request = FenicCompletionsRequest(
        messages=LMRequestMessages(system="s", examples=[], user="u"),
        max_completion_tokens=128,
        top_logprobs=None,
        structured_output=None,
        temperature=temperature,
    )
    try:
        asyncio.run(client.make_single_request(request))
    finally:
        client.shutdown()
    return payloads[0]


@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_temperature_is_sent_in_the_request_body(monkeypatch, temperature):
    payload = _payload_for(monkeypatch, temperature, api_version="2023-06-01")

    assert "temperature" not in payload
    assert payload["extra_body"] == {"temperature": temperature}


def test_no_temperature_sends_no_extra_body(monkeypatch):
    payload = _payload_for(monkeypatch, None, api_version="2023-06-01")

    assert "temperature" not in payload
    assert "extra_body" not in payload


def test_temperature_is_left_out_on_api_version_2026_10_21(monkeypatch):
    payload = _payload_for(monkeypatch, 0.7, api_version="2026-10-21")

    assert "temperature" not in payload
    assert "extra_body" not in payload


def test_temperature_follows_the_sdk_default_api_version(monkeypatch):
    payload = _payload_for(monkeypatch, 0.7)

    # anthropic>=2.0 sends API version 2026-10-21 by default.
    if int(anthropic.__version__.split(".")[0]) >= 2:
        assert "extra_body" not in payload
    else:
        assert payload["extra_body"] == {"temperature": 0.7}
