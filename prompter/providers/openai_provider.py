"""OpenAI (and OpenAI-compatible) provider adapter.

Uses Chat Completions for OpenAI-compatible endpoints and the Responses API for
GPT-6 Luna function calling.

Supplies the template method's two steps. build_request renders neutral history
into the selected API's input format. run_stream streams text and tool calls
into the collector.

Prompt caching needs no code here: OpenAI caches identical prompt prefixes over
1024 tokens automatically, and our stable system prefix is sent unchanged each
turn, so it benefits for free. (OpenAI-compatible endpoints apply their own
rules.)
"""

from __future__ import annotations

import json

from ..config import PROVIDER_OPENAI, Config
from ..constants import EMPTY
from ..keys import resolve_api_key
from .base import (
    PARAM_COMMAND,
    PARAM_EXPLANATION,
    PARAM_INTERACTIVE,
    RUN_COMMAND_PARAMETERS,
    SYSTEM_TEXT_SEPARATOR,
    TOOL_DESCRIPTION,
    TOOL_NAME,
    AssistantMessage,
    HistoryItem,
    ModelProvider,
    ProviderError,
    TurnCollector,
    ToolResultsMessage,
    Usage,
    UserMessage,
    fallback_call_id,
    import_optional,
    register,
)

_ROLE_SYSTEM = "system"
_ROLE_USER = "user"
_ROLE_ASSISTANT = "assistant"
_ROLE_TOOL = "tool"
_FUNCTION_TYPE = "function"
_FUNCTION_CALL_TYPE = "function_call"
_FUNCTION_CALL_OUTPUT_TYPE = "function_call_output"

_TOOL_KEY_TYPE = "type"
_TOOL_KEY_FUNCTION = "function"
_TOOL_KEY_NAME = "name"
_TOOL_KEY_DESCRIPTION = "description"
_TOOL_KEY_PARAMETERS = "parameters"

_FIELD_ROLE = "role"
_FIELD_CONTENT = "content"
_FIELD_TOOL_CALL_ID = "tool_call_id"
_FIELD_TOOL_CALLS = "tool_calls"
_FIELD_ID = "id"
_FIELD_ARGUMENTS = "arguments"
_FIELD_CALL_ID = "call_id"
_FIELD_OUTPUT = "output"
_FIELD_TYPE = "type"
_ATTR_FUNCTION = "function"
_RESP_CHOICES = "choices"

_SLOT_ID = "id"
_SLOT_ARGS = "args"
_SLOT_CALL_ID = "call_id"
_SLOT_NAME = "name"

_REQ_MODEL = "model"
_REQ_MESSAGES = "messages"
_REQ_INPUT = "input"
_REQ_STREAM = "stream"
_REQ_STREAM_OPTIONS = "stream_options"
_REQ_TOOLS = "tools"
_INCLUDE_USAGE = {"include_usage": True}
_MODEL_GPT_6_LUNA = "gpt-6-luna"
_EVENT_TEXT_DELTA = "response.output_text.delta"
_EVENT_REFUSAL_DELTA = "response.refusal.delta"
_EVENT_OUTPUT_ITEM_ADDED = "response.output_item.added"
_EVENT_OUTPUT_ITEM_DONE = "response.output_item.done"
_EVENT_ARGUMENTS_DELTA = "response.function_call_arguments.delta"
_EVENT_ARGUMENTS_DONE = "response.function_call_arguments.done"
_EVENT_COMPLETED = "response.completed"
_EVENT_FAILED = "response.failed"
_EVENT_ERROR = "error"

_ATTR_USAGE = "usage"
_ATTR_PROMPT_TOKENS = "prompt_tokens"
_ATTR_COMPLETION_TOKENS = "completion_tokens"
_ATTR_PROMPT_DETAILS = "prompt_tokens_details"
_ATTR_CACHED_TOKENS = "cached_tokens"
_ATTR_INPUT_TOKENS = "input_tokens"
_ATTR_OUTPUT_TOKENS = "output_tokens"
_ATTR_INPUT_TOKEN_DETAILS = "input_tokens_details"
_ATTR_MESSAGE = "message"
_ATTR_ERROR = "error"

_MODULE_OPENAI = "openai"
_KW_API_KEY = "api_key"
_KW_BASE_URL = "base_url"

_FUNCTION_TOOL = {
    _TOOL_KEY_TYPE: _FUNCTION_TYPE,
    _TOOL_KEY_FUNCTION: {
        _TOOL_KEY_NAME: TOOL_NAME,
        _TOOL_KEY_DESCRIPTION: TOOL_DESCRIPTION,
        _TOOL_KEY_PARAMETERS: RUN_COMMAND_PARAMETERS,
    },
}
_RESPONSE_FUNCTION_TOOL = {
    _FIELD_TYPE: _FUNCTION_TYPE,
    _TOOL_KEY_NAME: TOOL_NAME,
    _TOOL_KEY_DESCRIPTION: TOOL_DESCRIPTION,
    _TOOL_KEY_PARAMETERS: RUN_COMMAND_PARAMETERS,
}

_CLIENT_INIT_ERROR = "Could not initialize the OpenAI client: {error}"


def _to_messages(system_texts: list[str], history: list[HistoryItem]) -> list[dict]:
    messages = [{_FIELD_ROLE: _ROLE_SYSTEM,
                 _FIELD_CONTENT: SYSTEM_TEXT_SEPARATOR.join(system_texts)}]
    for item in history:
        if isinstance(item, UserMessage):
            messages.append({_FIELD_ROLE: _ROLE_USER, _FIELD_CONTENT: item.text})
        elif isinstance(item, AssistantMessage):
            messages.append(_assistant_message(item))
        elif isinstance(item, ToolResultsMessage):
            for result in item.results:
                messages.append({
                    _FIELD_ROLE: _ROLE_TOOL,
                    _FIELD_TOOL_CALL_ID: result.call_id,
                    _FIELD_CONTENT: result.content,
                })
    return messages


def _to_responses_input(system_texts: list[str],
                        history: list[HistoryItem]) -> list[dict]:
    items = [{
        _FIELD_ROLE: _ROLE_SYSTEM,
        _FIELD_CONTENT: SYSTEM_TEXT_SEPARATOR.join(system_texts),
    }]
    for item in history:
        if isinstance(item, UserMessage):
            items.append({_FIELD_ROLE: _ROLE_USER, _FIELD_CONTENT: item.text})
        elif isinstance(item, AssistantMessage):
            if item.text:
                items.append({
                    _FIELD_ROLE: _ROLE_ASSISTANT,
                    _FIELD_CONTENT: item.text,
                })
            for call in item.tool_calls:
                items.append({
                    _FIELD_TYPE: _FUNCTION_CALL_TYPE,
                    _FIELD_CALL_ID: call.call_id,
                    _TOOL_KEY_NAME: TOOL_NAME,
                    _FIELD_ARGUMENTS: json.dumps({
                        PARAM_COMMAND: call.command,
                        PARAM_EXPLANATION: call.explanation,
                        PARAM_INTERACTIVE: call.interactive,
                    }),
                })
        elif isinstance(item, ToolResultsMessage):
            for result in item.results:
                items.append({
                    _FIELD_TYPE: _FUNCTION_CALL_OUTPUT_TYPE,
                    _FIELD_CALL_ID: result.call_id,
                    _FIELD_OUTPUT: result.content,
                })
    return items


def _assistant_message(item: AssistantMessage) -> dict:
    message = {_FIELD_ROLE: _ROLE_ASSISTANT, _FIELD_CONTENT: item.text or None}
    if item.tool_calls:
        message[_FIELD_TOOL_CALLS] = [{
            _FIELD_ID: call.call_id,
            _TOOL_KEY_TYPE: _FUNCTION_TYPE,
            _TOOL_KEY_FUNCTION: {
                _TOOL_KEY_NAME: TOOL_NAME,
                _FIELD_ARGUMENTS: json.dumps({
                    PARAM_COMMAND: call.command,
                    PARAM_EXPLANATION: call.explanation,
                    PARAM_INTERACTIVE: call.interactive,
                }),
            },
        } for call in item.tool_calls]
    return message


def _usage_from(usage) -> Usage:
    """prompt_tokens already includes any cached prefix; cached_tokens is its
    cache-served portion (nested under prompt_tokens_details)."""
    details = getattr(usage, _ATTR_PROMPT_DETAILS, None)
    cached = getattr(details, _ATTR_CACHED_TOKENS, 0) or 0 if details else 0
    return Usage(
        input_tokens=getattr(usage, _ATTR_PROMPT_TOKENS, 0) or 0,
        output_tokens=getattr(usage, _ATTR_COMPLETION_TOKENS, 0) or 0,
        cached_tokens=cached,
    )


def _usage_from_response(usage) -> Usage:
    details = getattr(usage, _ATTR_INPUT_TOKEN_DETAILS, None)
    cached = getattr(details, _ATTR_CACHED_TOKENS, 0) or 0 if details else 0
    return Usage(
        input_tokens=getattr(usage, _ATTR_INPUT_TOKENS, 0) or 0,
        output_tokens=getattr(usage, _ATTR_OUTPUT_TOKENS, 0) or 0,
        cached_tokens=cached,
    )


def _parse_args(raw: str) -> dict:
    try:
        return json.loads(raw) if raw else {}
    except (ValueError, TypeError):
        return {}


def _accumulate_tool_deltas(delta, accumulated: dict) -> None:
    for call in getattr(delta, _FIELD_TOOL_CALLS, None) or []:
        slot = accumulated.setdefault(call.index, {_SLOT_ID: EMPTY, _SLOT_ARGS: EMPTY})
        if getattr(call, _FIELD_ID, None):
            slot[_SLOT_ID] = call.id
        function = getattr(call, _ATTR_FUNCTION, None)
        if function and getattr(function, _FIELD_ARGUMENTS, None):
            slot[_SLOT_ARGS] += function.arguments


class OpenAIProvider(ModelProvider):
    name = PROVIDER_OPENAI

    def __init__(self, sdk, client, model: str):
        super().__init__(model)
        self._client = client
        self.auth_errors = (sdk.AuthenticationError,)
        self.api_errors = (sdk.OpenAIError,)
        self.transient_errors = (sdk.APITimeoutError, sdk.APIConnectionError)

    def build_request(self, history, system_texts, disable_tools) -> dict:
        if self.model == _MODEL_GPT_6_LUNA:
            request = {
                _REQ_MODEL: self.model,
                _REQ_INPUT: _to_responses_input(system_texts, history),
                _REQ_STREAM: True,
            }
            if not disable_tools:
                request[_REQ_TOOLS] = [_RESPONSE_FUNCTION_TOOL]
            return request

        request = {
            _REQ_MODEL: self.model,
            _REQ_MESSAGES: _to_messages(system_texts, history),
            _REQ_STREAM: True,
            _REQ_STREAM_OPTIONS: _INCLUDE_USAGE,
        }
        if not disable_tools:
            request[_REQ_TOOLS] = [_FUNCTION_TOOL]
        return request

    def run_stream(self, request, collector: TurnCollector) -> None:
        if self.model == _MODEL_GPT_6_LUNA:
            self._run_responses_stream(request, collector)
            return

        accumulated: dict[int, dict] = {}
        for chunk in self._client.chat.completions.create(**request):
            usage = getattr(chunk, _ATTR_USAGE, None)
            if usage is not None:
                collector.set_usage(_usage_from(usage))
            choices = getattr(chunk, _RESP_CHOICES, None) or []
            if not choices:
                continue
            delta = choices[0].delta
            collector.add_text(getattr(delta, _FIELD_CONTENT, None))
            _accumulate_tool_deltas(delta, accumulated)
        for index, slot in accumulated.items():
            call_id = slot[_SLOT_ID] or fallback_call_id(index)
            collector.add_tool_call(call_id, _parse_args(slot[_SLOT_ARGS]))

    def _run_responses_stream(self, request, collector: TurnCollector) -> None:
        accumulated: dict[str, dict] = {}
        for event in self._client.responses.create(**request):
            event_type = getattr(event, _FIELD_TYPE, EMPTY)
            if event_type in {_EVENT_TEXT_DELTA, _EVENT_REFUSAL_DELTA}:
                collector.add_text(getattr(event, "delta", None))
            elif event_type in {_EVENT_OUTPUT_ITEM_ADDED, _EVENT_OUTPUT_ITEM_DONE}:
                item = getattr(event, "item", None)
                if getattr(item, _FIELD_TYPE, None) != _FUNCTION_CALL_TYPE:
                    continue
                item_id = getattr(item, _FIELD_ID, EMPTY) or EMPTY
                slot = accumulated.setdefault(item_id, {
                    _SLOT_CALL_ID: EMPTY,
                    _SLOT_NAME: TOOL_NAME,
                    _SLOT_ARGS: EMPTY,
                })
                slot[_SLOT_CALL_ID] = (
                    getattr(item, _FIELD_CALL_ID, None)
                    or slot[_SLOT_CALL_ID]
                )
                slot[_SLOT_NAME] = getattr(item, _TOOL_KEY_NAME, TOOL_NAME)
                slot[_SLOT_ARGS] = (
                    getattr(item, _FIELD_ARGUMENTS, None)
                    or slot[_SLOT_ARGS]
                )
            elif event_type in {_EVENT_ARGUMENTS_DELTA, _EVENT_ARGUMENTS_DONE}:
                item_id = getattr(event, "item_id", EMPTY) or EMPTY
                slot = accumulated.setdefault(item_id, {
                    _SLOT_CALL_ID: EMPTY,
                    _SLOT_NAME: TOOL_NAME,
                    _SLOT_ARGS: EMPTY,
                })
                arguments = getattr(event, _FIELD_ARGUMENTS, None)
                if arguments is not None:
                    slot[_SLOT_ARGS] = arguments
                elif event_type == _EVENT_ARGUMENTS_DELTA:
                    slot[_SLOT_ARGS] += getattr(event, "delta", EMPTY)
            elif event_type == _EVENT_COMPLETED:
                response = getattr(event, "response", None)
                usage = getattr(response, _ATTR_USAGE, None)
                if usage is not None:
                    collector.set_usage(_usage_from_response(usage))
            elif event_type in {_EVENT_FAILED, _EVENT_ERROR}:
                error = getattr(event, _ATTR_ERROR, None)
                response = getattr(event, "response", None)
                response_error = getattr(response, _ATTR_ERROR, None)
                message = getattr(error, _ATTR_MESSAGE, None) or getattr(
                    response_error, _ATTR_MESSAGE, None) or getattr(
                    event, _ATTR_MESSAGE, None) or "OpenAI response stream failed"
                raise ProviderError(str(message))

        for index, slot in enumerate(accumulated.values()):
            if slot[_SLOT_NAME] != TOOL_NAME:
                raise ProviderError(
                    f"OpenAI requested unsupported function '{slot[_SLOT_NAME]}'."
                )
            call_id = slot[_SLOT_CALL_ID] or fallback_call_id(index)
            collector.add_tool_call(call_id, _parse_args(slot[_SLOT_ARGS]))


@register(PROVIDER_OPENAI)
def build(config: Config) -> OpenAIProvider:
    sdk = import_optional(_MODULE_OPENAI)
    kwargs = {}
    api_key = resolve_api_key(config)
    if api_key:
        kwargs[_KW_API_KEY] = api_key
    if config.base_url:
        kwargs[_KW_BASE_URL] = config.base_url
    try:
        client = sdk.OpenAI(**kwargs)
    except Exception as e:
        raise ProviderError(_CLIENT_INIT_ERROR.format(error=e)) from e
    return OpenAIProvider(sdk, client, config.model)
