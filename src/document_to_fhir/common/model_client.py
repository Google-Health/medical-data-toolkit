# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""LLM Client interface and implementations for Gemini and any LiteLLM supported models."""

import base64
from collections.abc import Callable, Sequence
import copy
import importlib

import json
import logging
import re
from typing import Any

from google import genai
import google.auth
import google.auth.exceptions
import google.auth.transport.requests
from google.genai import errors as genai_errors
from google.genai import types
import litellm
from litellm import get_supported_openai_params

import pydantic
import requests
import tenacity

from src.document_to_fhir.common import llm_client

# Re-exported from llm_client for backward compatibility.
ContentItem = llm_client.ContentItem
Error = llm_client.Error
LLMClient = llm_client.LLMClient
LLMUsage = llm_client.LLMUsage
MediaPart = llm_client.MediaPart
MockResponse = llm_client.MockResponse
PermanentError = llm_client.PermanentError
ResponseParsingError = llm_client.ResponseParsingError
TransientError = llm_client.TransientError
token_usage_var = llm_client.token_usage_var

Request = google.auth.transport.requests.Request


def _is_transient_http_status(status_code: int | None) -> bool:
  """Returns True when an HTTP status code represents a transient failure."""
  if status_code is None:
    return True
  return status_code in (408, 429) or status_code >= 500


def _optional_exception_types(
    *module_and_attr: tuple[str, str],
) -> tuple[type[Exception], ...]:
  """Resolves optional exception classes from installed backends."""
  resolved: list[type[Exception]] = []
  for module_name, attr_name in module_and_attr:
    try:
      mod = importlib.import_module(module_name)
    except ImportError:
      continue
    exc_type = getattr(mod, attr_name, None)
    if isinstance(exc_type, type) and issubclass(exc_type, Exception):
      resolved.append(exc_type)
  return tuple(resolved)


_LITELLM_API_ERRORS: tuple[type[Exception], ...] = tuple(
    litellm.LITELLM_EXCEPTION_TYPES
)
_LITELLM_PERMANENT_ERRORS: tuple[type[Exception], ...] = (
    _optional_exception_types(
        ("litellm", "AuthenticationError"),
        ("litellm", "PermissionDeniedError"),
        ("litellm", "NotFoundError"),
        ("litellm", "BadRequestError"),
        ("litellm", "UnprocessableEntityError"),
        ("litellm", "UnsupportedParamsError"),
        ("litellm", "ContextWindowExceededError"),
        ("litellm", "PaymentRequiredError"),
        ("litellm", "ContentPolicyViolationError"),
        ("litellm.exceptions", "RejectedRequestError"),
    )
)


_GENAI_API_ERRORS: tuple[type[Exception], ...] = (
    genai_errors.APIError,
    google.auth.exceptions.GoogleAuthError,
    requests.exceptions.RequestException,
    *_optional_exception_types(
        ("httpx", "HTTPError"),
        ("httpx2", "HTTPError"),
    ),
)


def _classify_genai_error(exc: Exception) -> type[Error]:
  """Classifies a GenAI SDK/transport/auth exception as transient or permanent."""
  if isinstance(exc, genai_errors.APIError):
    if _is_transient_http_status(exc.code):
      return TransientError
    return PermanentError
  if isinstance(exc, google.auth.exceptions.TransportError):
    return TransientError
  if isinstance(exc, google.auth.exceptions.GoogleAuthError):
    return PermanentError
  response = getattr(exc, "response", None)
  status_code = getattr(response, "status_code", None)
  if isinstance(status_code, int):
    return (
        TransientError
        if _is_transient_http_status(status_code)
        else PermanentError
    )
  return TransientError


def _classify_litellm_error(exc: Exception) -> type[Error]:
  """Classifies a LiteLLM exception as transient or permanent."""
  if isinstance(exc, _LITELLM_PERMANENT_ERRORS):
    return PermanentError
  status_code = getattr(exc, "status_code", None)
  if isinstance(status_code, int) and not _is_transient_http_status(
      status_code
  ):
    return PermanentError
  return TransientError


def _encode_data_url(data: bytes, mime_type: str) -> str:
  """Encodes binary bytes as a base64 data URL."""
  base64_data = base64.b64encode(data).decode("utf-8")
  return f"data:{mime_type};base64,{base64_data}"


def _to_openai_content_dict(part: Any) -> dict[str, Any]:
  """Translates a content item into an OpenAI-style chat message part.

  Args:
    part: A text string, `MediaPart`, or legacy `google.genai.types.Part`.

  Returns:
    An OpenAI-style chat message content part dictionary.

  Raises:
    TypeError: If `part` is an unsupported type or a `types.Part` lacking text
      and inline binary data.
  """
  if isinstance(part, str):
    return {"type": "text", "text": part}
  if isinstance(part, MediaPart):
    return {
        "type": "image_url",
        "image_url": {"url": _encode_data_url(part.data, part.mime_type)},
    }
  if isinstance(part, types.Part):
    if part.text is not None:
      return {"type": "text", "text": part.text}
    if part.inline_data is not None:
      if part.inline_data.data is None:
        raise TypeError(
            "Legacy types.Part inline_data.data must be bytes, got None."
        )
      return {
          "type": "image_url",
          "image_url": {
              "url": _encode_data_url(
                  part.inline_data.data,
                  part.inline_data.mime_type or "application/octet-stream",
              )
          },
      }
    raise TypeError("Unsupported types.Part without text or inline_data.")
  raise TypeError(f"Unsupported content item type: {type(part).__name__}")


def _to_genai_contents(
    contents: Sequence[ContentItem | types.Part],
) -> list[str | types.Part]:
  """Translates SDK-agnostic content items to google.genai contents."""
  translated: list[str | types.Part] = []
  for item in contents:
    if isinstance(item, MediaPart):
      translated.append(
          types.Part.from_bytes(data=item.data, mime_type=item.mime_type)
      )
    else:
      translated.append(item)
  return translated


_THOUGHT_PATTERN = re.compile(
    r"<\|channel>thought\n(.*?)\n<channel\|>", re.DOTALL
)


def create_llm_client(
    client_type: str, model_name: str, api_key: str
) -> LLMClient:
  """Creates an LLM client based on the client type."""
  if client_type == "gemini":
    return GeminiClient(api_key=api_key, model=model_name)
  elif client_type == "gemma":
    return GemmaClient(api_key=api_key, model=model_name)
  elif client_type == "litellm":
    return LiteLLMClient(model=model_name, api_key=api_key)
  else:
    raise ValueError(f"Unsupported client type: {client_type}")


class GenAIClientBase(LLMClient):
  """Base client for GenAI API models."""

  def __init__(
      self,
      api_key: str,
      model: str,
      config: dict[str, Any] | None = None,
      verbose: bool = False,
  ):
    super().__init__(verbose=verbose)
    self.client = genai.Client(api_key=api_key)
    self.model = model
    self.config = config or {}
    self.config["response_mime_type"] = "application/json"

  def generate_content(
      self,
      contents: Sequence[ContentItem | types.Part],
      schema: Any | None = None,
      config: dict[str, Any] | None = None,
      post_process: Callable[[Any], Any] | None = None,
  ) -> MockResponse:
    """Calls the GenAI API's generate_content method.

    Args:
      contents: A sequence of message parts, which can be strings, `MediaPart`,
        or `types.Part` objects.
      schema: An optional Pydantic model or dict representing the expected JSON
        schema for the response.
      config: An optional dictionary of configuration parameters to override or
        add to the client's default configuration.
      post_process: An optional callable that takes the parsed JSON object as
        input and returns a processed JSON object. This is called if Pydantic
        validation fails.

    Returns:
      The response object from the `genai.Client.models.generate_content` call.
    """
    merged_config = self.config.copy()
    if config:
      merged_config.update(config)

    if schema:
      merged_config["response_schema"] = schema

    genai_contents = _to_genai_contents(contents)
    try:
      raw_response = self.client.models.generate_content(
          model=self.model, contents=genai_contents, config=merged_config  # pyrefly: ignore[bad-argument-type]
      )
    except _GENAI_API_ERRORS as e:
      err_cls = _classify_genai_error(e)
      raise err_cls(f"GenAI API request failed: {e}") from e

    usage = None
    if hasattr(raw_response, "usage_metadata") and raw_response.usage_metadata:
      usage = LLMUsage(
          prompt_tokens=raw_response.usage_metadata.prompt_token_count,  # pyrefly: ignore[bad-argument-type]
          completion_tokens=raw_response.usage_metadata.candidates_token_count,  # pyrefly: ignore[bad-argument-type]
          total_tokens=raw_response.usage_metadata.total_token_count,  # pyrefly: ignore[bad-argument-type]
      )

    if usage:
      usage_list = token_usage_var.get()
      if usage_list is not None:
        usage_list.append(usage)

    return MockResponse(
        text=raw_response.text,  # pyrefly: ignore[bad-argument-type]
        parsed=raw_response.parsed,
        usage=usage,
    )


class GeminiClient(GenAIClientBase):
  """Client for Gemini API via the genai library."""

  @property
  def supports_pdf(self) -> bool:
    return True


class GemmaClient(GenAIClientBase):
  """Client for Gemma API via the genai library."""

  @property
  def supports_pdf(self) -> bool:
    return False


def _clean_and_extract_json_string(text_response: str) -> str:
  """Cleans LLM response text and extracts JSON string."""
  clean_text = text_response.strip()
  unused95_tag = "<unused95>"
  if unused95_tag in clean_text:
    clean_text = clean_text[
        clean_text.find(unused95_tag) + len(unused95_tag) :
    ].strip()

  ctrl95_tag = "<ctrl95>"
  if ctrl95_tag in clean_text:
    clean_text = clean_text[
        clean_text.find(ctrl95_tag) + len(ctrl95_tag) :
    ].strip()

  # Robust JSON extraction: look for ```json and the following ```
  json_start_marker = "```json"
  json_end_marker = "```"

  start_idx = clean_text.find(json_start_marker)
  if start_idx != -1:
    start_idx += len(json_start_marker)
    end_idx = clean_text.find(json_end_marker, start_idx)
    if end_idx != -1:
      clean_text = clean_text[start_idx:end_idx].strip()
  elif clean_text.startswith("```"):
    # Handle case where it's just ``` without 'json'
    start_idx = 3
    end_idx = clean_text.find(json_end_marker, start_idx)
    if end_idx != -1:
      clean_text = clean_text[start_idx:end_idx].strip()
  return clean_text


def _unwrap_json(parsed_json: Any, response_schema: Any) -> Any:
  """Unwraps JSON if it's nested in a single key like {'response': ...}."""
  if (
      isinstance(parsed_json, dict)
      and len(parsed_json) == 1
      and hasattr(response_schema, "__name__")
  ):
    key = list(parsed_json.keys())[0]
    schema_name = response_schema.__name__.lower()
    normalized_key = key.lower().replace("_", "").replace("-", "")

    # Match if key is schema name, or generic "results" / "data"
    if normalized_key == schema_name.replace("_", "") or normalized_key in [
        "results",
        "response",
        "data",
        "output",
    ]:
      if isinstance(parsed_json[key], (dict, list)):
        logging.warning("Unwrapping response from outer key: %s", key)
        return parsed_json[key]
  return parsed_json


def _validate_and_process_json(
    parsed_json: Any,
    response_schema: Any,
    post_process: Callable[[Any], Any] | None = None,
) -> Any:
  """Validates parsed_json against response_schema, applying post_process on failure."""
  if isinstance(response_schema, type) and issubclass(
      response_schema, pydantic.BaseModel
  ):
    try:
      return response_schema.model_validate(parsed_json)
    except pydantic.ValidationError as e:
      if post_process:
        logging.warning("Validation failed. Applying post_process.")
        processed_json = post_process(parsed_json)
        return response_schema.model_validate(processed_json)
      raise e
  return parsed_json


def parse_structured_response(
    text_response: str,
    response_schema: Any,
    post_process: Callable[[Any], Any] | None = None,
) -> Any:
  """Parses structured JSON from LLM response text."""
  parsed_json = None
  try:
    clean_text = _clean_and_extract_json_string(text_response)

    if not clean_text.startswith("{") and not clean_text.startswith("["):
      snippet = (
          text_response[:500] + "..."
          if len(text_response) > 500
          else text_response
      )
      raise ResponseParsingError(
          "Cleaned response does not start with JSON object or array. Raw"
          f" response snippet: {snippet}"
      )

    parsed_json = json.loads(clean_text)
    unwrapped_json = _unwrap_json(parsed_json, response_schema)
    return _validate_and_process_json(
        unwrapped_json, response_schema, post_process
    )

  except (
      pydantic.ValidationError,
      json.JSONDecodeError,
      TypeError,
      AttributeError,
  ) as e:
    err_msg = "JSON decoding or processing failed"
    if isinstance(e, pydantic.ValidationError):
      err_msg = "Pydantic validation failed"
      logging.error("%s", err_msg)
      logging.error("Errors:\n%s", json.dumps(e.errors(), indent=2))
      logging.debug(
          "JSON content that failed validation:\n%s",
          json.dumps(parsed_json, indent=2),
      )
    elif isinstance(e, json.JSONDecodeError):
      err_msg = "JSON decoding failed"
      logging.error("%s: %s", err_msg, e)
      context_size = 100
      start = max(0, e.pos - context_size)
      end = min(len(e.doc), e.pos + context_size)
      snippet = e.doc[start:end]
      logging.error(
          "JSON decoding error context around position %d:\n...%s...",
          e.pos,
          snippet,
      )
    else:
      logging.error("%s: %s", err_msg, e)
    raise ResponseParsingError(f"Response failed: {e}") from e


class LiteLLMClient(LLMClient):
  """Client for multiple models using LiteLLM."""

  def __init__(
      self,
      model: str,
      api_base: str | None = None,
      api_key: str | None = None,
      temperature: float = 0.0,
      config: dict[str, Any] | None = None,
      verbose: bool = False,
      timeout: float = 300.0,
      max_retries: int = 3,
      supports_pdf: bool = False,
      enable_thinking: bool = False,
  ):
    super().__init__(verbose=verbose)
    self.model = model
    self.api_base = api_base
    self.api_key = api_key
    self.temperature = temperature
    self.config = config or {}
    self.timeout = timeout
    self.max_retries = max_retries
    self._supports_pdf = supports_pdf
    self.enable_thinking = enable_thinking

  @property
  def supports_pdf(self) -> bool:
    return self._supports_pdf

  def _prepare_messages(
      self,
      contents: Sequence[ContentItem | types.Part | dict[str, Any]],
      schema: Any | None,
      merged_config: dict[str, Any],
      thinking_enabled: bool,
  ) -> list[dict[str, Any]]:
    """Prepares messages in the LiteLLM/OpenAI format from contents.

    Args:
      contents: A sequence of message parts, which can be strings, `MediaPart`,
        `types.Part`, or dicts with a "role".
      schema: An optional Pydantic schema to inject into the prompt.
      merged_config: The merged configuration dictionary.
      thinking_enabled: Whether to inject a thinking token in the system
        message.

    Returns:
      A list of dictionaries, where each dictionary represents a message in the
      LiteLLM/OpenAI format.
    """
    local_contents: list[ContentItem | types.Part | dict[str, Any]] = list(
        contents
    )

    # Always inject the schema to the prompt to provide semantic context.
    if schema:
      if hasattr(schema, "model_json_schema"):
        schema_json = json.dumps(schema.model_json_schema())
        schema_prompt = (
            "\n\nIMPORTANT: The response must be a valid JSON object matching"
            f" the following JSON schema:\n{schema_json}"
        )
        local_contents.append(schema_prompt)

    messages = []
    user_content = []
    for part in local_contents:
      if isinstance(part, dict) and "role" in part:
        if user_content:
          messages.append({"role": "user", "content": user_content})
          user_content = []
        messages.append(part)
      else:
        user_content.append(_to_openai_content_dict(part))

    if user_content:
      messages.append({"role": "user", "content": user_content})

    # Handle system_instruction from config
    system_instruction_str = merged_config.get("system_instruction", "")
    if system_instruction_str:
      messages.insert(0, {"role": "system", "content": system_instruction_str})

    if thinking_enabled:
      # Inject thinking token into system message
      system_msg = None
      for m in messages:
        if m.get("role") == "system":
          system_msg = m
          break

      if system_msg:
        # Assumes content in system_msg is a string.
        if system_msg["content"]:
          system_msg["content"] = f"<|think|> {system_msg['content']}"
        else:
          system_msg["content"] = "<|think|>"
      else:
        messages.insert(0, {"role": "system", "content": "<|think|>"})

    return messages

  def _parse_thinking_response(
      self, raw_output: str, thinking_enabled: bool
  ) -> tuple[str, str | None]:
    """Parses the raw output to separate thoughts and final answer if enabled."""
    thinking_process = None
    if thinking_enabled:
      thoughts_match = _THOUGHT_PATTERN.search(raw_output)
      if thoughts_match:
        thinking_process = thoughts_match.group(1).strip()
        final_answer = _THOUGHT_PATTERN.sub("", raw_output).strip()
      else:
        final_answer = raw_output.strip()
      text_response = final_answer
    else:
      text_response = raw_output
    return text_response, thinking_process

  def generate_content(
      self,
      contents: Sequence[ContentItem | types.Part | dict[str, Any]],
      schema: Any | None = None,
      config: dict[str, Any] | None = None,
      post_process: Callable[[Any], Any] | None = None,
  ) -> MockResponse:
    """Calls LiteLLM completion API.

    Args:
      contents: A sequence of message parts, which can be strings, `MediaPart`,
        `types.Part` objects, or dictionaries with "role".
      schema: An optional Pydantic model or dict representing the expected JSON
        schema for the response.
      config: An optional dictionary of configuration parameters to override or
        add to the client's default configuration.
      post_process: An optional callable that takes the parsed JSON object as
        input and returns a processed JSON object. This is called if Pydantic
        validation fails.

    Returns:
      A MockResponse object containing:
        - text: The cleaned text response from the LLM.
        - parsed: The object parsed according to the provided schema, if any.
        - thinking: The extracted thinking process if `enable_thinking` is True.
    """
    merged_config = self.config.copy()
    if config:
      merged_config.update(config)

    supported_params = get_supported_openai_params(model=self.model) or []

    thinking_enabled = merged_config.get(
        "enable_thinking", self.enable_thinking
    )
    temperature = merged_config.get("temperature", self.temperature)

    messages = self._prepare_messages(
        contents, schema, merged_config, thinking_enabled
    )

    completion_args = {
        "model": self.model,
        "messages": messages,
        "temperature": temperature,
        "timeout": self.timeout,
    }

    if self.api_base:
      completion_args["api_base"] = self.api_base
    if self.api_key:
      completion_args["api_key"] = self.api_key
    if schema and "response_format" in supported_params:
      completion_args["response_format"] = schema
    if "extra_body" in merged_config:
      completion_args["extra_body"] = merged_config["extra_body"]

    if self.verbose:
      logging.info("LiteLLM Request: model=%s", self.model)

    def _redact_image_urls(msgs):
      redacted_msgs = copy.deepcopy(msgs)
      for msg in redacted_msgs:
        if isinstance(msg, dict) and isinstance(msg.get("content"), list):
          for content_part in msg["content"]:
            if (
                isinstance(content_part, dict)
                and content_part.get("type") == "image_url"
                and "image_url" in content_part
            ):
              content_part["image_url"] = {"url": "[REDACTED]"}
      return redacted_msgs

    if self.verbose:
      logging.debug(
          "LiteLLM Request: messages=%s", _redact_image_urls(messages)
      )

    def _make_request():
      response = litellm.completion(**completion_args)
      raw_output = response.choices[0].message.content

      text_response, thinking_process = self._parse_thinking_response(
          raw_output, thinking_enabled
      )

      parsed_obj = None
      if schema:
        if (
            not thinking_enabled
            and hasattr(response.choices[0].message, "parsed")
            and response.choices[0].message.parsed
        ):
          parsed_obj = response.choices[0].message.parsed
        else:
          parsed_obj = parse_structured_response(
              text_response, schema, post_process
          )

      usage = None
      if hasattr(response, "usage") and response.usage:
        usage = LLMUsage(
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
        )

      if usage:
        usage_list = token_usage_var.get()
        if usage_list is not None:
          usage_list.append(usage)

      return MockResponse(
          text=text_response,
          parsed=parsed_obj,
          thinking=thinking_process,
          usage=usage,
      )

    def _custom_wait(retry_state):
      exc = retry_state.outcome.exception()
      if isinstance(exc, litellm.RateLimitError):
        return tenacity.wait_random_exponential(multiplier=1, max=60)(
            retry_state
        )
      elif isinstance(exc, ResponseParsingError):
        return 1
      return 0

    def _before_sleep(retry_state):
      exc = retry_state.outcome.exception()
      wait_time = _custom_wait(retry_state)
      if isinstance(exc, litellm.RateLimitError):
        logging.warning(
            "Rate limit hit. Retrying in %ds... (Attempt %d/%d)",
            wait_time,
            retry_state.attempt_number,
            self.max_retries,
        )
      elif isinstance(exc, ResponseParsingError):
        logging.warning(
            "Response parsing failed. Retrying in 1s... (Attempt %d/%d)",
            retry_state.attempt_number,
            self.max_retries,
        )

    retryer = tenacity.Retrying(
        stop=tenacity.stop_after_attempt(self.max_retries),
        wait=_custom_wait,
        retry=tenacity.retry_if_exception_type(
            (litellm.RateLimitError, ResponseParsingError)
        ),
        before_sleep=_before_sleep,
        reraise=True,
    )

    try:
      return retryer(_make_request)
    except ResponseParsingError:
      raise
    except (*_LITELLM_API_ERRORS, tenacity.RetryError) as e:
      if not isinstance(e, litellm.RateLimitError):
        logging.exception("LiteLLM request failed: %s", e)
      err_cls = _classify_litellm_error(e)
      raise err_cls(f"LiteLLM request failed: {e}") from e
    except Exception as e:
      logging.exception("LiteLLM request failed: %s", e)
      raise
