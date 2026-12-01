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
"""Tests for model_client.py."""

import datetime
import importlib
import time

from unittest import mock

from absl.testing import absltest
from google import genai
import google.auth
import google.auth.exceptions
from google.genai import errors as genai_errors
from google.genai import types
import litellm
import pydantic
import requests

from src.document_to_fhir.common import llm_client
from src.document_to_fhir.common import model_client
from src.document_to_fhir.common.schema import resources


class MockSchema(pydantic.BaseModel):
  reasoning: str


class ModelClientTest(absltest.TestCase):

  @mock.patch.object(genai, "Client", autospec=True)
  def test_gemini_client_generate_content(self, mock_genai_client):
    client = model_client.GeminiClient(api_key="fake_key", model="gemini-pro")
    mock_instance = mock_genai_client.return_value

    contents = ["Hello"]
    config = {"temperature": 0.5}
    client.generate_content(contents=contents, config=config)

    expected_config = {
        "response_mime_type": "application/json",
        "temperature": 0.5,
    }
    mock_instance.models.generate_content.assert_called_once_with(
        model="gemini-pro", contents=contents, config=expected_config
    )

  @mock.patch.object(genai, "Client", autospec=True)
  def test_gemini_client_verbose(self, unused_mock_genai_client):
    client = model_client.GeminiClient(
        api_key="fake_key", model="gemini-pro", verbose=True
    )
    self.assertTrue(client.verbose)
    self.assertTrue(client.supports_pdf)

  def test_relaxed_datetime_parsing(self):
    # Test with Patient model which has Optional[datetime.date] dob field
    data = {"name": "John Doe", "dob": "invalid-date"}
    # This should not raise ValidationError, and dob should be None
    patient = resources.Patient.model_validate(data)
    self.assertEqual(patient.name, "John Doe")
    self.assertIsNone(patient.dob)

    # Test with valid date to ensure it still works
    data_valid = {"name": "Jane Doe", "dob": "1990-01-01"}
    patient_valid = resources.Patient.model_validate(data_valid)
    self.assertEqual(patient_valid.dob, datetime.date(1990, 1, 1))

  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_generate_content(
      self, mock_get_params, mock_completion
  ):
    mock_get_params.return_value = ["response_format"]
    client = model_client.LiteLLMClient(
        model="openai/gemma",
        api_base="http://localhost:8000/v1",
        api_key="fake_key",
    )
    mock_response = mock.Mock(spec=["choices"])
    mock_choice = mock.Mock(spec=["message"])
    mock_message = mock.Mock(spec=["content", "parsed"])
    mock_message.content = '{"reasoning": "litellm reasoning"}'
    mock_message.parsed = None
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    mock_completion.return_value = mock_response

    contents = ["Hello LiteLLM"]
    response = client.generate_content(contents=contents, schema=MockSchema)

    self.assertEqual(response.parsed.reasoning, "litellm reasoning")
    self.assertEqual(mock_completion.call_count, 1)

    _, call_kwargs = mock_completion.call_args
    self.assertEqual(call_kwargs["model"], "openai/gemma")
    self.assertEqual(call_kwargs["api_base"], "http://localhost:8000/v1")
    self.assertEqual(call_kwargs["api_key"], "fake_key")
    self.assertEqual(call_kwargs["response_format"], MockSchema)

  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_injects_schema_prompt(
      self, mock_get_params, mock_completion
  ):
    mock_get_params.return_value = []
    client = model_client.LiteLLMClient(model="openai/gemma")
    mock_response = mock.Mock(spec=["choices"])
    mock_choice = mock.Mock(spec=["message"])
    mock_message = mock.Mock(spec=["content", "parsed"])
    mock_message.content = '{"reasoning": "ok"}'
    mock_message.parsed = None
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    mock_completion.return_value = mock_response

    contents = ["Hello"]
    client.generate_content(contents=contents, schema=MockSchema)

    _, call_kwargs = mock_completion.call_args
    messages = call_kwargs["messages"]
    self.assertLen(messages, 1)
    self.assertEqual(messages[0]["role"], "user")
    self.assertLen(messages[0]["content"], 2)
    self.assertEqual(messages[0]["content"][0]["text"], "Hello")
    self.assertIn("JSON schema", messages[0]["content"][1]["text"])
    self.assertNotIn("response_format", call_kwargs)

  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_always_injects_schema_prompt(
      self, mock_get_params, mock_completion
  ):
    mock_get_params.return_value = ["response_format"]
    client = model_client.LiteLLMClient(model="openai/gemma")
    mock_response = mock.Mock(spec=["choices"])
    mock_choice = mock.Mock(spec=["message"])
    mock_message = mock.Mock(spec=["content", "parsed"])
    mock_message.content = '{"reasoning": "ok"}'
    mock_message.parsed = None
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    mock_completion.return_value = mock_response

    contents = ["Hello"]
    client.generate_content(contents=contents, schema=MockSchema)

    _, call_kwargs = mock_completion.call_args
    messages = call_kwargs["messages"]
    self.assertLen(messages, 1)
    self.assertEqual(messages[0]["role"], "user")
    self.assertLen(
        messages[0]["content"], 2
    )  # Injected schema prompt should exist!
    self.assertEqual(messages[0]["content"][0]["text"], "Hello")
    self.assertIn("JSON schema", messages[0]["content"][1]["text"])
    self.assertEqual(call_kwargs["response_format"], MockSchema)

  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_handles_parts(self, mock_get_params, mock_completion):
    mock_get_params.return_value = []
    client = model_client.LiteLLMClient(model="openai/gemma")
    mock_response = mock.Mock(spec=["choices"])
    mock_choice = mock.Mock(spec=["message"])
    mock_message = mock.Mock(spec=["content", "parsed"])
    mock_message.content = "ok"
    mock_message.parsed = None
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    mock_completion.return_value = mock_response

    contents = [
        "string part",
        types.Part(text="text part"),
        types.Part(
            inline_data=types.Blob(mime_type="image/png", data=b"imagedata")
        ),
    ]
    client.generate_content(contents=contents)

    _, call_kwargs = mock_completion.call_args
    messages = call_kwargs["messages"]
    self.assertLen(messages, 1)
    self.assertEqual(messages[0]["role"], "user")
    self.assertLen(messages[0]["content"], 3)
    self.assertEqual(messages[0]["content"][0]["text"], "string part")
    self.assertEqual(messages[0]["content"][1]["text"], "text part")
    self.assertEqual(messages[0]["content"][2]["type"], "image_url")
    self.assertIn(
        "data:image/png;base64,", messages[0]["content"][2]["image_url"]["url"]
    )

  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_handles_dict_messages(
      self, mock_get_params, mock_completion
  ):
    mock_get_params.return_value = []
    client = model_client.LiteLLMClient(model="openai/gemma")
    mock_response = mock.Mock(spec=["choices"])
    mock_choice = mock.Mock(spec=["message"])
    mock_message = mock.Mock(spec=["content", "parsed"])
    mock_message.content = "ok"
    mock_message.parsed = None
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    mock_completion.return_value = mock_response

    contents = [
        {"role": "system", "content": "system instruction"},
        "user prompt",
    ]
    client.generate_content(contents=contents)

    _, call_kwargs = mock_completion.call_args
    messages = call_kwargs["messages"]
    self.assertLen(messages, 2)
    self.assertEqual(messages[0]["role"], "system")
    self.assertEqual(messages[0]["content"], "system instruction")
    self.assertEqual(messages[1]["role"], "user")
    self.assertEqual(messages[1]["content"][0]["text"], "user prompt")

  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_uses_parsed_response(
      self, mock_get_params, mock_completion
  ):
    mock_get_params.return_value = ["response_format"]
    client = model_client.LiteLLMClient(model="openai/gemma")
    mock_response = mock.Mock(spec=["choices"])
    mock_choice = mock.Mock(spec=["message"])
    mock_message = mock.Mock(spec=["content", "parsed"])
    mock_message.content = '{"reasoning": "ignored"}'
    mock_message.parsed = MockSchema(reasoning="direct parsed")
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    mock_completion.return_value = mock_response

    response = client.generate_content(contents=["Hello"], schema=MockSchema)

    self.assertEqual(response.parsed.reasoning, "direct parsed")

  @mock.patch.object(time, "sleep", autospec=True)
  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_retry_on_rate_limit(
      self, mock_get_params, mock_completion, mock_sleep
  ):
    mock_get_params.return_value = []
    client = model_client.LiteLLMClient(model="openai/gemma", max_retries=3)

    mock_response = mock.Mock(spec=["choices"])
    mock_choice = mock.Mock(spec=["message"])
    mock_message = mock.Mock(spec=["content", "parsed"])
    mock_message.content = "ok"
    mock_message.parsed = None
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]

    mock_completion.side_effect = [
        litellm.RateLimitError(
            message="Rate limit",
            response=mock.Mock(
                spec=["headers", "content"], headers={}, content=b""
            ),
            llm_provider="openai",
            model="openai/gemma",
        ),
        mock_response,
    ]

    response = client.generate_content(contents=["Hello"])

    self.assertEqual(response.text, "ok")
    self.assertEqual(mock_completion.call_count, 2)

  @mock.patch.object(time, "sleep", autospec=True)
  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_retry_on_parsing_error(
      self, mock_get_params, mock_completion, mock_sleep
  ):
    mock_get_params.return_value = []
    client = model_client.LiteLLMClient(model="openai/gemma", max_retries=3)

    mock_response_bad = mock.Mock(spec=["choices"])
    mock_choice_bad = mock.Mock(spec=["message"])
    mock_message_bad = mock.Mock(spec=["content", "parsed"])
    mock_message_bad.content = "invalid json"
    mock_message_bad.parsed = None
    mock_choice_bad.message = mock_message_bad
    mock_response_bad.choices = [mock_choice_bad]

    mock_response_good = mock.Mock(spec=["choices"])
    mock_choice_good = mock.Mock(spec=["message"])
    mock_message_good = mock.Mock(spec=["content", "parsed"])
    mock_message_good.content = '{"reasoning": "ok"}'
    mock_message_good.parsed = None
    mock_choice_good.message = mock_message_good
    mock_response_good.choices = [mock_choice_good]

    mock_completion.side_effect = [
        mock_response_bad,
        mock_response_good,
    ]

    response = client.generate_content(contents=["Hello"], schema=MockSchema)

    self.assertEqual(response.parsed.reasoning, "ok")
    self.assertEqual(mock_completion.call_count, 2)

  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_propagates_temperature(
      self, mock_get_params, mock_completion
  ):
    mock_get_params.return_value = []
    client = model_client.LiteLLMClient(model="openai/gemma", temperature=0.2)

    mock_response = mock.Mock(spec=["choices"])
    mock_choice = mock.Mock(spec=["message"])
    mock_message = mock.Mock(spec=["content", "parsed"])
    mock_message.content = "ok"
    mock_message.parsed = None
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    mock_completion.return_value = mock_response

    client.generate_content(contents=["Hello"])

    self.assertEqual(mock_completion.call_count, 1)
    _, call_kwargs = mock_completion.call_args
    self.assertEqual(call_kwargs["temperature"], 0.2)

  def test_litellm_client_default_temperature(self):
    client = model_client.LiteLLMClient(model="openai/gemma")
    self.assertEqual(client.temperature, 0.0)

  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_override_temperature_from_config(
      self, mock_get_params, mock_completion
  ):
    mock_get_params.return_value = []
    client = model_client.LiteLLMClient(model="openai/gemma", temperature=0.2)

    mock_response = mock.Mock(spec=["choices"])
    mock_choice = mock.Mock(spec=["message"])
    mock_message = mock.Mock(spec=["content", "parsed"])
    mock_message.content = "ok"
    mock_message.parsed = None
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    mock_completion.return_value = mock_response

    client.generate_content(contents=["Hello"], config={"temperature": 0.8})

    self.assertEqual(mock_completion.call_count, 1)
    _, call_kwargs = mock_completion.call_args
    self.assertEqual(call_kwargs["temperature"], 0.8)

  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_thinking_enabled(
      self, mock_get_params, mock_completion
  ):
    mock_get_params.return_value = []
    client = model_client.LiteLLMClient(
        model="openai/gemma", enable_thinking=True
    )

    mock_response = mock.Mock(spec=["choices"])
    mock_choice = mock.Mock(spec=["message"])
    mock_message = mock.Mock(spec=["content", "parsed"])
    mock_message.content = (
        "<|channel>thought\n"
        "This is the thinking process.\n"
        "<channel|>\n"
        '{"reasoning": "final answer"}'
    )
    mock_message.parsed = None
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    mock_completion.return_value = mock_response

    response = client.generate_content(contents=["Hello"], schema=MockSchema)

    self.assertEqual(mock_completion.call_count, 1)
    _, call_kwargs = mock_completion.call_args

    messages = call_kwargs["messages"]
    self.assertLen(messages, 2)
    self.assertEqual(messages[0]["role"], "system")
    self.assertEqual(messages[0]["content"], "<|think|>")
    self.assertEqual(response.text, '{"reasoning": "final answer"}')
    self.assertEqual(response.thinking, "This is the thinking process.")
    self.assertEqual(response.parsed.reasoning, "final answer")

  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_forwards_extra_body(
      self, mock_get_params, mock_completion
  ):
    mock_get_params.return_value = []
    client = model_client.LiteLLMClient(
        model="openai/gemma",
        config={
            "extra_body": {"mm_processor_kwargs": {"max_soft_tokens": 560}}
        },
    )

    mock_response = mock.Mock(spec=["choices"])
    mock_choice = mock.Mock(spec=["message"])
    mock_message = mock.Mock(spec=["content", "parsed"])
    mock_message.content = "ok"
    mock_message.parsed = None
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    mock_completion.return_value = mock_response

    client.generate_content(contents=["Hello"])

    self.assertEqual(mock_completion.call_count, 1)
    _, call_kwargs = mock_completion.call_args
    self.assertEqual(
        call_kwargs["extra_body"],
        {"mm_processor_kwargs": {"max_soft_tokens": 560}},
    )

  def test_parse_structured_response_with_post_process(self):
    def mock_post_process(data):
      if "res" in data:
        return {"reasoning": data["res"]}
      return data

    # Case 1: Validation fails initially, post_process fixes it
    text_response = '{"res": "test from post_process"}'
    parsed = model_client.parse_structured_response(
        text_response,
        response_schema=MockSchema,
        post_process=mock_post_process,
    )
    self.assertEqual(parsed.reasoning, "test from post_process")

    # Case 2: Validation succeeds initially, post_process is NOT called
    text_response_ok = '{"reasoning": "already ok"}'
    mock_pp = mock.Mock(side_effect=mock_post_process)
    parsed_ok = model_client.parse_structured_response(
        text_response_ok, response_schema=MockSchema, post_process=mock_pp
    )
    self.assertEqual(parsed_ok.reasoning, "already ok")
    mock_pp.assert_not_called()

    # Case 3: Validation fails even after post_process, raises
    # ResponseParsingError
    text_response_bad = '{"unknown_field": "bad"}'
    with self.assertRaises(model_client.ResponseParsingError):
      model_client.parse_structured_response(
          text_response_bad,
          response_schema=MockSchema,
          post_process=mock_post_process,
      )

  @mock.patch.object(genai, "Client", autospec=True)
  def test_gemini_client_translates_media_part_and_tuple_contents(
      self, mock_genai_client
  ):
    client = model_client.GeminiClient(api_key="fake_key", model="gemini-pro")
    mock_instance = mock_genai_client.return_value
    legacy_part = types.Part.from_text(text="legacy")
    contents = (
        "page 1",
        model_client.MediaPart(data=b"imgbytes", mime_type="image/png"),
        legacy_part,
    )

    client.generate_content(contents=contents)

    _, kwargs = mock_instance.models.generate_content.call_args
    self.assertIsInstance(kwargs["contents"], list)
    self.assertLen(kwargs["contents"], 3)
    self.assertEqual(kwargs["contents"][0], "page 1")
    self.assertIsInstance(kwargs["contents"][1], types.Part)
    inline_data = kwargs["contents"][1].inline_data
    self.assertIsNotNone(inline_data)
    assert inline_data is not None
    self.assertEqual(inline_data.data, b"imgbytes")
    self.assertEqual(inline_data.mime_type, "image/png")
    self.assertIs(kwargs["contents"][2], legacy_part)

  def test_reexports_llm_client_interface_symbols(self):
    self.assertIs(model_client.LLMClient, llm_client.LLMClient)
    self.assertIs(model_client.Error, llm_client.Error)
    self.assertIs(model_client.TransientError, llm_client.TransientError)
    self.assertIs(model_client.PermanentError, llm_client.PermanentError)
    self.assertIs(model_client.LLMUsage, llm_client.LLMUsage)
    self.assertIs(model_client.MediaPart, llm_client.MediaPart)
    self.assertIs(model_client.MockResponse, llm_client.MockResponse)
    self.assertIs(
        model_client.ResponseParsingError, llm_client.ResponseParsingError
    )
    self.assertIs(model_client.token_usage_var, llm_client.token_usage_var)

  @mock.patch.object(genai, "Client", autospec=True)
  def test_gemini_client_wraps_api_error_as_llm_client_error(
      self, mock_genai_client
  ):
    client = model_client.GeminiClient(api_key="fake_key", model="gemini-pro")
    api_err = genai_errors.APIError(
        503, {"error": {"message": "unavailable", "status": "UNAVAILABLE"}}
    )
    mock_genai_client.return_value.models.generate_content.side_effect = api_err

    with self.assertRaises(model_client.TransientError) as exc_ctx:
      client.generate_content(contents=["Hello"])

    self.assertIs(exc_ctx.exception.__cause__, api_err)

    perm_err = genai_errors.APIError(
        401, {"error": {"message": "invalid api key", "status": "UNAUTHENTICATED"}}
    )
    mock_genai_client.return_value.models.generate_content.side_effect = (
        perm_err
    )
    with self.assertRaises(model_client.PermanentError) as perm_ctx:
      client.generate_content(contents=["Hello"])
    self.assertIs(perm_ctx.exception.__cause__, perm_err)

  def test_to_openai_content_dict_rejects_unsupported_content(self):
    with self.assertRaisesRegex(TypeError, "inline_data.data"):
      model_client._to_openai_content_dict(
          types.Part(inline_data=types.Blob(mime_type="image/png", data=None))
      )
    with self.assertRaisesRegex(TypeError, "Unsupported types.Part"):
      model_client._to_openai_content_dict(types.Part())
    with self.assertRaisesRegex(TypeError, "Unsupported content item type"):
      model_client._to_openai_content_dict(123)

  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_accepts_media_part(
      self, mock_get_params, mock_completion
  ):
    mock_get_params.return_value = []
    client = model_client.LiteLLMClient(model="openai/gemma")

    mock_response = mock.Mock(spec=["choices"])
    mock_choice = mock.Mock(spec=["message"])
    mock_message = mock.Mock(spec=["content", "parsed"])
    mock_message.content = "ok"
    mock_message.parsed = None
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    mock_completion.return_value = mock_response

    contents = [
        "page 1",
        model_client.MediaPart(data=b"imgbytes", mime_type="image/png"),
    ]
    response = client.generate_content(contents=contents)

    self.assertEqual(response.text, "ok")
    messages = mock_completion.call_args.kwargs["messages"]
    self.assertLen(messages, 1)
    self.assertEqual(
        messages[0]["content"][0], {"type": "text", "text": "page 1"}
    )
    self.assertEqual(messages[0]["content"][1]["type"], "image_url")
    self.assertTrue(
        messages[0]["content"][1]["image_url"]["url"].startswith(
            "data:image/png;base64,"
        )
    )

  @mock.patch.object(time, "sleep", autospec=True)
  @mock.patch.object(litellm, "completion", autospec=True)
  @mock.patch.object(model_client, "get_supported_openai_params", autospec=True)
  def test_litellm_client_wraps_api_error_as_llm_client_error(
      self, mock_get_params, mock_completion, unused_mock_sleep
  ):
    mock_get_params.return_value = []
    client = model_client.LiteLLMClient(model="openai/gemma", max_retries=1)
    rate_err = litellm.RateLimitError(
        message="Rate limit",
        response=mock.Mock(
            spec=["headers", "content"], headers={}, content=b""
        ),
        llm_provider="openai",
        model="openai/gemma",
    )
    mock_completion.side_effect = rate_err

    with self.assertRaises(model_client.TransientError) as exc_ctx:
      client.generate_content(contents=["Hello"])

    self.assertIs(exc_ctx.exception.__cause__, rate_err)

    for perm_err in (
        litellm.AuthenticationError(
            message="Invalid API key",
            llm_provider="openai",
            model="openai/gemma",
        ),
        litellm.ContextWindowExceededError(
            message="Context window exceeded",
            model="openai/gemma",
            llm_provider="openai",
        ),
    ):
      mock_completion.side_effect = perm_err
      with self.assertRaises(model_client.PermanentError) as perm_ctx:
        client.generate_content(contents=["Hello"])
      self.assertIs(perm_ctx.exception.__cause__, perm_err)

  @mock.patch.object(genai, "Client", autospec=True)
  def test_gemini_client_wraps_transport_and_auth_errors_as_llm_client_error(
      self, mock_genai_client
  ):
    client = model_client.GeminiClient(api_key="fake_key", model="gemini-pro")
    mock_instance = mock_genai_client.return_value
    httpx_mod = importlib.import_module("httpx")

    for err, expected_cls in (
        (
            httpx_mod.ConnectError("connection timed out"),
            model_client.TransientError,
        ),
        (
            requests.exceptions.ConnectionError("transport failure"),
            model_client.TransientError,
        ),
        (
            google.auth.exceptions.TransportError("metadata timeout"),
            model_client.TransientError,
        ),
        (
            google.auth.exceptions.RefreshError("token refresh failed"),
            model_client.PermanentError,
        ),
    ):
      mock_instance.models.generate_content.side_effect = err
      with self.assertRaises(expected_cls) as exc_ctx:
        client.generate_content(contents=["Hello"])
      self.assertIs(exc_ctx.exception.__cause__, err)


if __name__ == "__main__":
  absltest.main()
