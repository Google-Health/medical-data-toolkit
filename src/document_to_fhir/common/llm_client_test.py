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
"""Unit tests for the SDK-agnostic llm_client interface module."""

from collections.abc import Callable, Sequence
import dataclasses
from typing import Any

from absl.testing import absltest

from src.document_to_fhir.common import llm_client


class _StubClient(llm_client.LLMClient):

  @property
  def supports_pdf(self) -> bool:
    return False

  def generate_content(
      self,
      contents: Sequence[llm_client.ContentItem],
      schema: Any | None = None,
      config: dict[str, Any] | None = None,
      post_process: Callable[[Any], Any] | None = None,
  ) -> llm_client.MockResponse:
    del contents, schema, config, post_process
    return llm_client.MockResponse(text="{}")


class LlmClientTest(absltest.TestCase):

  def test_media_part_is_frozen_value_object(self):
    part = llm_client.MediaPart(data=b"\x89PNG", mime_type="image/png")
    same = llm_client.MediaPart(data=b"\x89PNG", mime_type="image/png")
    self.assertEqual(part, same)
    self.assertEqual(hash(part), hash(same))
    self.assertEqual(part.data, b"\x89PNG")
    self.assertEqual(part.mime_type, "image/png")
    updated = dataclasses.replace(part, mime_type="image/jpeg")
    self.assertEqual(updated.mime_type, "image/jpeg")
    self.assertEqual(part.mime_type, "image/png")

  def test_exception_hierarchy(self):
    self.assertTrue(issubclass(llm_client.TransientError, llm_client.Error))
    self.assertTrue(issubclass(llm_client.PermanentError, llm_client.Error))
    self.assertTrue(
        issubclass(llm_client.ResponseParsingError, llm_client.Error)
    )
    self.assertFalse(
        issubclass(llm_client.PermanentError, llm_client.TransientError)
    )
    self.assertFalse(
        issubclass(llm_client.TransientError, llm_client.PermanentError)
    )

  def test_stub_client_and_usage_tracking(self):
    client = _StubClient(verbose=True)
    self.assertTrue(client.verbose)
    self.assertFalse(client.supports_pdf)
    response = client.generate_content(["prompt"])
    self.assertEqual(response.text, "{}")

    usages: list[llm_client.LLMUsage] = []
    token = llm_client.token_usage_var.set(usages)
    try:
      active = llm_client.token_usage_var.get()
      self.assertIs(active, usages)
    finally:
      llm_client.token_usage_var.reset(token)
    self.assertIsNone(llm_client.token_usage_var.get())


if __name__ == "__main__":
  absltest.main()
