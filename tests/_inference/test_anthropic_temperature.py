"""Temperature reaches Anthropic in the request body.

anthropic>=1.0 removed `temperature` from `messages.create()`/`.stream()`, so
passing it as a keyword argument raises TypeError. `extra_body` sends the same
JSON on every SDK version.
"""

import asyncio

import pytest

pytest.importorskip("anthropic")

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


def _payload_for(monkeypatch, temperature):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = AnthropicBatchCompletionsClient(
        model=MODEL,
        rate_limit_strategy=SeparatedTokenRateLimitStrategy(
            rpm=100, input_tpm=10_000, output_tpm=10_000
        ),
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
    payload = _payload_for(monkeypatch, temperature)

    assert "temperature" not in payload
    assert payload["extra_body"] == {"temperature": temperature}


def test_no_temperature_sends_no_extra_body(monkeypatch):
    payload = _payload_for(monkeypatch, None)

    assert "temperature" not in payload
    assert "extra_body" not in payload
