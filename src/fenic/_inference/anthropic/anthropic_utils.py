from anthropic.types import (
        CacheControlEphemeralParam,
        MessageParam,
        TextBlockParam,
)

from fenic._inference.types import LMRequestMessages

TEXT_DELTA = "text_delta"

MESSAGE_STOP = "message_stop"

INPUT_JSON_DELTA = "input_json_delta"

CONTENT_BLOCK_DELTA = "content_block_delta"

EPHEMERAL_CACHE_CONTROL = CacheControlEphemeralParam(type="ephemeral")

# anthropic>=2.0 sends this API version by default. On it, the API rejects
# `temperature` on every model, also when it comes through `extra_body`.
TEMPERATURE_REMOVED_API_VERSION = "2026-10-21"


def api_version_accepts_temperature(client) -> bool:
        """Whether the API version that `client` sends still accepts `temperature`."""
        version = getattr(client, "default_headers", {}).get("anthropic-version")
        return not isinstance(version, str) or version < TEMPERATURE_REMOVED_API_VERSION

def convert_messages(messages: LMRequestMessages) -> tuple[TextBlockParam, list[MessageParam]]:
        """Convert Fenic messages to Anthropic format.

        Converts Fenic LMRequestMessages to Anthropic's TextBlockParam and
        MessageParam format, including system prompt and conversation history.

        Args:
            messages: Fenic message format

        Returns:
            Tuple of (system_prompt, message_params)
        """
        system_prompt = TextBlockParam(
            text=messages.system,
            type="text",
            cache_control=EPHEMERAL_CACHE_CONTROL
        )
        # Plain dicts: anthropic>=1.0 turned MessageParam into a Union, which
        # can't be called like the TypedDict it used to be.
        message_params: list[MessageParam] = []
        for example in messages.examples:
            message_params.append({"role": "user", "content": example.user})
            message_params.append({"role": "assistant", "content": example.assistant})
        user_prompt = TextBlockParam(
            text=messages.user,
            type="text",
            cache_control=EPHEMERAL_CACHE_CONTROL
        )
        message_params.append({"role": "user", "content": [user_prompt]})
        return system_prompt, message_params