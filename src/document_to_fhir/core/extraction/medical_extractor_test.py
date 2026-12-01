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
"""Unit tests for MedicalExtractor MediaPart content building and JSON fallback."""

from unittest import mock

from absl.testing import absltest

from src.document_to_fhir.common import llm_client
from src.document_to_fhir.common.schema import medical_documents
from src.document_to_fhir.common.schema import resources
from src.document_to_fhir.core.extraction import medical_extractor


class MedicalExtractorTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.mock_client = mock.create_autospec(
        llm_client.LLMClient, instance=True
    )

  def test_extract_builds_media_part_and_prompt_contents(self):
    expected_report = medical_documents.LabReport(
        patient=resources.Patient(name="Jane Doe"),
        lab_tests=[],
    )
    self.mock_client.generate_content.return_value = llm_client.MockResponse(
        text="{}", parsed=expected_report
    )
    extractor = medical_extractor.MedicalExtractor(
        client=self.mock_client,
        prompt="Extract fields.",
        schema=medical_documents.LabReport,
    )

    result = extractor.extract([b"page1", b"page2"], mime_type="image/jpeg")

    self.assertEqual(result, expected_report)
    kwargs = self.mock_client.generate_content.call_args.kwargs
    self.assertEqual(
        kwargs["contents"],
        [
            llm_client.MediaPart(data=b"page1", mime_type="image/jpeg"),
            llm_client.MediaPart(data=b"page2", mime_type="image/jpeg"),
            "Extract fields.",
        ],
    )
    self.assertEqual(
        kwargs["config"], {"response_mime_type": "application/json"}
    )

  def test_extract_falls_back_to_manual_json_parsing(self):
    self.mock_client.generate_content.return_value = llm_client.MockResponse(
        text='```json\n{"patient": {"name": "John Doe"}, "lab_tests": []}\n```',
        parsed=None,
    )
    extractor = medical_extractor.MedicalExtractor(
        client=self.mock_client,
        prompt="Prompt",
        schema=medical_documents.LabReport,
    )

    result = extractor.extract([b"img1"])

    self.assertIsInstance(result, medical_documents.LabReport)
    assert isinstance(result, medical_documents.LabReport)
    self.assertIsNotNone(result.patient)
    assert result.patient is not None
    self.assertEqual(result.patient.name, "John Doe")
    kwargs = self.mock_client.generate_content.call_args.kwargs
    self.assertEqual(
        kwargs["config"], {"response_mime_type": "application/json"}
    )


if __name__ == "__main__":
  absltest.main()
