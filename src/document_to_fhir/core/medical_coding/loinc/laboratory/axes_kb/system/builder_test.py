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
"""Unit tests for SystemKBBuilder."""

import json
from unittest import mock

from absl.testing import absltest
import pandas

from src.document_to_fhir.common import llm_util
from src.document_to_fhir.common import model_client
from src.document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.system import builder as system_builder


class SystemKBBuilderTest(absltest.TestCase):

  def _make_builder(
      self, client: model_client.LLMClient, max_attempts: int = 2
  ) -> system_builder.SystemKBBuilder:
    return system_builder.SystemKBBuilder(
        df_loinc=pandas.DataFrame({"SYSTEM": ["Ser/Plas"]}),
        client=client,
        workers=1,
        max_attempts=max_attempts,
    )

  def test_process_single_system_parses_json_list_response(self):
    mock_client = mock.create_autospec(model_client.LLMClient, instance=True)
    mock_client.generate_content.return_value = model_client.MockResponse(
        text='```json\n["Serum", "Plasma", "Blood [Serum/Plasma]"]\n```'
    )
    builder = self._make_builder(mock_client, max_attempts=2)

    synonyms = builder._process_single_system("Ser/Plas")

    self.assertEqual(synonyms, ["Serum", "Plasma", "Blood [Serum/Plasma]"])
    self.assertEqual(mock_client.generate_content.call_count, 1)

  def test_process_single_system_retries_malformed_json_then_succeeds(self):
    mock_client = mock.create_autospec(model_client.LLMClient, instance=True)
    mock_client.generate_content.side_effect = [
        model_client.MockResponse(text='["Serum", "Plasma"'),
        model_client.MockResponse(text='["Serum", "Plasma"]'),
    ]
    builder = self._make_builder(mock_client, max_attempts=2)

    synonyms = builder._process_single_system("Ser/Plas")

    self.assertEqual(synonyms, ["Serum", "Plasma"])
    self.assertEqual(mock_client.generate_content.call_count, 2)

  def test_process_single_system_raises_on_malformed_json_after_retries(self):
    mock_client = mock.create_autospec(model_client.LLMClient, instance=True)
    mock_client.generate_content.return_value = model_client.MockResponse(
        text="[not valid json]"
    )
    builder = self._make_builder(mock_client, max_attempts=2)

    with self.assertRaises(json.JSONDecodeError):
      builder._process_single_system("Ser/Plas")

    self.assertEqual(mock_client.generate_content.call_count, 2)

  def test_process_single_system_raises_on_empty_or_listless_response(self):
    mock_client = mock.create_autospec(model_client.LLMClient, instance=True)
    mock_client.generate_content.side_effect = [
        model_client.MockResponse(text=""),
        model_client.MockResponse(text='{"system": "Serum"}'),
    ]
    builder = self._make_builder(mock_client, max_attempts=2)

    with self.assertRaises(ValueError):
      builder._process_single_system("Ser/Plas")

    self.assertEqual(mock_client.generate_content.call_count, 2)

  def test_process_single_system_raises_on_non_list_json_value(self):
    mock_client = mock.create_autospec(model_client.LLMClient, instance=True)
    mock_client.generate_content.return_value = model_client.MockResponse(
        text='{"synonyms": "Serum"}'
    )
    builder = self._make_builder(mock_client, max_attempts=2)

    with mock.patch.object(
        llm_util,
        "extract_json_list_from_llm_response",
        autospec=True,
        return_value='{"synonyms": "Serum"}',
    ):
      with self.assertRaisesRegex(ValueError, "Expected JSON list of synonyms"):
        builder._process_single_system("Ser/Plas")

    self.assertEqual(mock_client.generate_content.call_count, 2)


if __name__ == "__main__":
  absltest.main()
