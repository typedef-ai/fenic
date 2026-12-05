"""Provider clients are built on each SDK's own HTTP client classes.

openai>=3 and anthropic>=1 run on httpx2 and reject an `httpx` client, and a
sync SDK client rejects an async transport on every SDK version. The SDKs'
`DefaultHttpxClient`/`DefaultAsyncHttpxClient` always match the installed SDK.
"""

import openai
import pytest

from fenic._constants import MAX_MODEL_CLIENT_TIMEOUT
from fenic._inference.openai.openai_provider import OpenAIModelProvider
from fenic._inference.openrouter.openrouter_provider import OpenRouterModelProvider


@pytest.mark.parametrize(
    "provider_class", [OpenAIModelProvider, OpenRouterModelProvider]
)
def test_openai_compatible_clients_use_sdk_http_clients(monkeypatch, provider_class):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    provider = provider_class()

    sync_client = provider.create_client()
    aio_client = provider.create_aio_client()

    assert isinstance(sync_client._client, openai.DefaultHttpxClient)
    assert isinstance(aio_client._client, openai.DefaultAsyncHttpxClient)
    assert sync_client.timeout.read == MAX_MODEL_CLIENT_TIMEOUT
    assert aio_client.timeout.read == MAX_MODEL_CLIENT_TIMEOUT


def test_anthropic_clients_use_sdk_http_clients(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    from fenic._inference.anthropic.anthropic_provider import AnthropicModelProvider

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider = AnthropicModelProvider()

    sync_client = provider.create_client()
    aio_client = provider.create_aio_client()

    assert isinstance(sync_client._client, anthropic.DefaultHttpxClient)
    assert isinstance(aio_client._client, anthropic.DefaultAsyncHttpxClient)
    assert sync_client.timeout.read == MAX_MODEL_CLIENT_TIMEOUT
    assert aio_client.timeout.read == MAX_MODEL_CLIENT_TIMEOUT
