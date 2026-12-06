"""OpenAI model provider implementation."""

import logging

from openai import AsyncOpenAI, DefaultAsyncHttpxClient, DefaultHttpxClient, OpenAI

from fenic._constants import MAX_MODEL_CLIENT_TIMEOUT
from fenic.core._inference.model_provider import ModelProviderClass

logger = logging.getLogger(__name__)


class OpenAIModelProvider(ModelProviderClass):
    """OpenAI implementation of ModelProvider."""

    def __init__(self, base_url: str | None = None):
        self._base_url = base_url

    @property
    def name(self) -> str:
        return "openai"

    def create_client(self):
        """Create an OpenAI client instance."""
        return OpenAI(
            base_url=self._base_url,
            http_client=DefaultHttpxClient(timeout=MAX_MODEL_CLIENT_TIMEOUT),
        )

    def create_aio_client(self):
        """Create an OpenAI async client instance."""
        return AsyncOpenAI(
            base_url=self._base_url,
            http_client=DefaultAsyncHttpxClient(timeout=MAX_MODEL_CLIENT_TIMEOUT),
            max_retries=0,
        )

    async def validate_api_key(self) -> None:
        """Validate OpenAI API key by listing models."""
        client = self.create_aio_client()
        _ = await client.models.list()
        logger.debug("OpenAI API key validation successful")
