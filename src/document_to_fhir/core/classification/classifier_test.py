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
"""Tests for classifier.py."""

import concurrent.futures
from unittest import mock

from absl.testing import absltest

from src.document_to_fhir.common import file_util
from src.document_to_fhir.common import llm_client
from src.document_to_fhir.common.schema import document_types
from src.document_to_fhir.common.schema import standardized_composite_medical_document
from src.document_to_fhir.core.classification import classifier

token_usage_var = llm_client.token_usage_var
LLMUsage = llm_client.LLMUsage


class ClassifierTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.mock_client = mock.Mock()
    self.mock_client.supports_pdf = True

  @mock.patch.object(file_util, "read_prompt", autospec=True, spec_set=True)
  def test_load_prompt(self, mock_read_prompt):
    mock_read_prompt.return_value = "test prompt"

    result = classifier.read_prompt("suggested_prompts/test.jinja2")

    self.assertEqual(result, "test prompt")
    mock_read_prompt.assert_called_once_with("suggested_prompts/test.jinja2")

  @mock.patch.object(classifier, "read_prompt", autospec=True, spec_set=True)
  @mock.patch.object(
      classifier.DocumentClassifierBase,
      "_chunk_images_to_parts",
      autospec=True,
      spec_set=True,
  )
  def test_multi_document_classifier_no_chunks(
      self, mock_chunk, mock_load_prompt
  ):
    mock_load_prompt.return_value = "EXPECTED_MULTI_PROMPT"
    mock_chunk.return_value = [["fake_parts"]]
    mock_response = mock.Mock()
    mock_response.parsed = standardized_composite_medical_document.CompositeDocument(
        segments=[
            standardized_composite_medical_document.DocumentSegment(
                document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                reasoning="Rx found",
                start_page=1,
                end_page=1,
            )
        ]
    )
    self.mock_client.generate_content.return_value = mock_response
    self.mock_client.supports_pdf = True

    c = classifier.MultiDocumentClassifier(self.mock_client)
    result = c.classify(b"fake_pdf_content", split_into_chunks=False)

    self.assertLen(result.segments, 1)
    self.assertEqual(
        result.segments[0].document_type,
        document_types.MedicalDocumentType.PRESCRIPTION,
    )
    _, kwargs = self.mock_client.generate_content.call_args
    self.assertIn("EXPECTED_MULTI_PROMPT", kwargs["contents"])

  @mock.patch.object(
      classifier.DocumentClassifierBase,
      "_chunk_images_to_parts",
      autospec=True,
      spec_set=True,
  )
  def test_multi_document_classifier_with_chunks(self, mock_chunk):
    mock_chunk.return_value = [
        ["chunk1"],
        ["chunk2"],
    ]

    mock_response1 = mock.Mock()
    mock_response1.parsed = standardized_composite_medical_document.CompositeDocument(
        segments=[
            standardized_composite_medical_document.DocumentSegment(
                document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                reasoning="Lab",
                start_page=1,
                end_page=2,
            )
        ]
    )

    mock_response2 = mock.Mock()
    mock_response2.parsed = standardized_composite_medical_document.CompositeDocument(
        segments=[
            standardized_composite_medical_document.DocumentSegment(
                document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                reasoning="Lab",
                start_page=2,
                end_page=3,
            )
        ]
    )

    def generate_content_side_effect(contents, **kwargs):
      del kwargs
      for part in contents:
        if isinstance(part, str):
          if "chunk1" in part:
            return mock_response1
          elif "chunk2" in part:
            return mock_response2
      return mock.DEFAULT

    self.mock_client.generate_content.side_effect = generate_content_side_effect
    self.mock_client.supports_pdf = False

    c = classifier.MultiDocumentClassifier(self.mock_client)
    result = c.classify(
        b"fake_pdf_content", split_into_chunks=True, chunk_size=2
    )

    self.assertLen(result.segments, 1)
    self.assertEqual(result.segments[0].start_page, 1)
    # Merged logic should set the end page.
    self.assertEqual(result.segments[0].end_page, 3)

  def test_merge_outputs_overlap_is_standalone_document(self):
    c = classifier.MultiDocumentClassifier(self.mock_client)
    document_classification_outputs = [
        standardized_composite_medical_document.CompositeDocument(
            segments=[
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                    start_page=1,
                    end_page=2,
                    reasoning="",
                ),
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                    start_page=3,
                    end_page=3,
                    reasoning="",
                ),
            ]
        ),
        standardized_composite_medical_document.CompositeDocument(
            segments=[
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                    start_page=3,
                    end_page=3,
                    reasoning="",
                ),
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                    start_page=4,
                    end_page=6,
                    reasoning="",
                ),
            ]
        ),
    ]
    expected_segments = [
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
            start_page=1,
            end_page=2,
            reasoning="",
        ),
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.PRESCRIPTION,
            start_page=3,
            end_page=3,
            reasoning="",
        ),
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
            start_page=4,
            end_page=6,
            reasoning="",
        ),
    ]
    actual_output = c._merge_outputs(document_classification_outputs)
    self.assertEqual(expected_segments, actual_output.segments)

  def test_merge_outputs_overlap_is_first_page_of_new_segment(self):
    c = classifier.MultiDocumentClassifier(self.mock_client)
    document_classification_outputs = [
        standardized_composite_medical_document.CompositeDocument(
            segments=[
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                    start_page=1,
                    end_page=2,
                    reasoning="",
                ),
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                    start_page=3,
                    end_page=3,
                    reasoning="",
                ),
            ]
        ),
        standardized_composite_medical_document.CompositeDocument(
            segments=[
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                    start_page=3,
                    end_page=5,
                    reasoning="",
                ),
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                    start_page=6,
                    end_page=6,
                    reasoning="",
                ),
            ]
        ),
    ]
    expected_segments = [
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
            start_page=1,
            end_page=2,
            reasoning="",
        ),
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.PRESCRIPTION,
            start_page=3,
            end_page=5,
            reasoning="",
        ),
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
            start_page=6,
            end_page=6,
            reasoning="",
        ),
    ]
    actual_output = c._merge_outputs(document_classification_outputs)
    self.assertEqual(expected_segments, actual_output.segments)

  def test_merge_outputs_overlap_is_last_page_of_old_segment(self):
    c = classifier.MultiDocumentClassifier(self.mock_client)
    document_classification_outputs = [
        standardized_composite_medical_document.CompositeDocument(
            segments=[
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                    start_page=1,
                    end_page=2,
                    reasoning="",
                ),
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                    start_page=3,
                    end_page=5,
                    reasoning="",
                ),
            ]
        ),
        standardized_composite_medical_document.CompositeDocument(
            segments=[
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                    start_page=5,
                    end_page=5,
                    reasoning="",
                ),
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                    start_page=6,
                    end_page=6,
                    reasoning="",
                ),
            ]
        ),
    ]
    expected_segments = [
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
            start_page=1,
            end_page=2,
            reasoning="",
        ),
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.PRESCRIPTION,
            start_page=3,
            end_page=5,
            reasoning="",
        ),
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
            start_page=6,
            end_page=6,
            reasoning="",
        ),
    ]
    actual_output = c._merge_outputs(document_classification_outputs)
    self.assertEqual(expected_segments, actual_output.segments)

  def test_merge_outputs_overlap_is_in_middle_of_document(self):
    c = classifier.MultiDocumentClassifier(self.mock_client)
    document_classification_outputs = [
        standardized_composite_medical_document.CompositeDocument(
            segments=[
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                    start_page=1,
                    end_page=2,
                    reasoning="",
                ),
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                    start_page=3,
                    end_page=5,
                    reasoning="",
                ),
            ]
        ),
        standardized_composite_medical_document.CompositeDocument(
            segments=[
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                    start_page=5,
                    end_page=7,
                    reasoning="",
                ),
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                    start_page=6,
                    end_page=6,
                    reasoning="",
                ),
            ]
        ),
    ]
    expected_segments = [
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
            start_page=1,
            end_page=2,
            reasoning="",
        ),
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.PRESCRIPTION,
            start_page=3,
            end_page=7,
            reasoning="",
        ),
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
            start_page=6,
            end_page=6,
            reasoning="",
        ),
    ]
    actual_output = c._merge_outputs(document_classification_outputs)
    self.assertEqual(expected_segments, actual_output.segments)

  def test_sort_document_segments(self):
    doc = standardized_composite_medical_document.CompositeDocument(
        segments=[
            standardized_composite_medical_document.DocumentSegment(
                document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                start_page=5,
                end_page=5,
                reasoning="Rx 1",
            ),
            standardized_composite_medical_document.DocumentSegment(
                document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                start_page=1,
                end_page=2,
                reasoning="Lab 1",
            ),
            standardized_composite_medical_document.DocumentSegment(
                document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                start_page=3,
                end_page=4,
                reasoning="Rx 2",
            ),
        ]
    )

    sorted_doc = classifier.sort_document_segments(doc)

    expected_segments = [
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
            start_page=1,
            end_page=2,
            reasoning="Lab 1",
        ),
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.PRESCRIPTION,
            start_page=3,
            end_page=4,
            reasoning="Rx 2",
        ),
        standardized_composite_medical_document.DocumentSegment(
            document_type=document_types.MedicalDocumentType.PRESCRIPTION,
            start_page=5,
            end_page=5,
            reasoning="Rx 1",
        ),
    ]
    self.assertEqual(sorted_doc.segments, expected_segments)

  def test_process_handwritten_medical_pages(self):
    c = classifier.MultiDocumentClassifier(self.mock_client)
    doc = standardized_composite_medical_document.CompositeDocument(
        segments=[
            standardized_composite_medical_document.DocumentSegment(
                document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                start_page=1,
                end_page=2,
                reasoning="",
                handwritten_content_percent=80,
            ),
            standardized_composite_medical_document.DocumentSegment(
                document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                start_page=3,
                end_page=4,
                reasoning="",
                handwritten_content_percent=50,
            ),
            standardized_composite_medical_document.DocumentSegment(
                document_type=document_types.MedicalDocumentType.NON_MEDICAL,
                start_page=5,
                end_page=6,
                reasoning="",
                handwritten_content_percent=90,
            ),
        ]
    )

    actual = c.process_handwritten_medical_pages(
        doc, handwritten_percent_threshold=70
    )

    expected_types = [
        document_types.MedicalDocumentType.HANDWRITTEN,
        document_types.MedicalDocumentType.LABORATORY_REPORT,
        document_types.MedicalDocumentType.NON_MEDICAL,
    ]
    actual_types = [seg.document_type for seg in actual.segments]

    self.assertEqual(expected_types, actual_types)

  def test_process_handwritten_medical_pages_default_threshold(self):
    c = classifier.MultiDocumentClassifier(self.mock_client)
    doc = standardized_composite_medical_document.CompositeDocument(
        segments=[
            standardized_composite_medical_document.DocumentSegment(
                document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                start_page=1,
                end_page=2,
                reasoning="",
                handwritten_content_percent=35,
            ),
            standardized_composite_medical_document.DocumentSegment(
                document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                start_page=3,
                end_page=4,
                reasoning="",
                handwritten_content_percent=30,
            ),
        ]
    )

    actual = c.process_handwritten_medical_pages(doc)

    expected_types = [
        document_types.MedicalDocumentType.HANDWRITTEN,
        document_types.MedicalDocumentType.LABORATORY_REPORT,
    ]
    actual_types = [seg.document_type for seg in actual.segments]

    self.assertEqual(expected_types, actual_types)

  def test_chunk_images_to_parts(self):
    c = classifier.MultiDocumentClassifier(self.mock_client)
    images = [b"img1", b"img2", b"img3"]
    chunk_size = 2
    overlap = 0

    expected = [
        [
            "==Start of Document==\n",
            "==Screenshot for page 1==\n",
            llm_client.MediaPart(data=b"img1", mime_type="image/png"),
            "==Screenshot for page 2==\n",
            llm_client.MediaPart(data=b"img2", mime_type="image/png"),
            "\n==End of Document==\n\n",
        ],
        [
            "==Start of Document==\n",
            "==Screenshot for page 3==\n",
            llm_client.MediaPart(data=b"img3", mime_type="image/png"),
            "\n==End of Document==\n\n",
        ],
    ]

    actual = c._chunk_images_to_parts(images, chunk_size, overlap, "image/png")
    self.assertEqual(actual, expected)

  def test_chunk_images_to_parts_with_overlap(self):
    c = classifier.MultiDocumentClassifier(self.mock_client)
    images = [b"img1", b"img2", b"img3"]
    chunk_size = 2
    overlap = 1

    expected = [
        [
            "==Start of Document==\n",
            "==Screenshot for page 1==\n",
            llm_client.MediaPart(data=b"img1", mime_type="image/png"),
            "==Screenshot for page 2==\n",
            llm_client.MediaPart(data=b"img2", mime_type="image/png"),
            "\n==End of Document==\n\n",
        ],
        [
            "==Start of Document==\n",
            "==Screenshot for page 2==\n",
            llm_client.MediaPart(data=b"img2", mime_type="image/png"),
            "==Screenshot for page 3==\n",
            llm_client.MediaPart(data=b"img3", mime_type="image/png"),
            "\n==End of Document==\n\n",
        ],
    ]

    actual = c._chunk_images_to_parts(images, chunk_size, overlap, "image/png")
    self.assertEqual(actual, expected)

  def test_chunk_images_to_parts_raises_value_error(self):
    c = classifier.MultiDocumentClassifier(self.mock_client)
    with self.assertRaises(ValueError):
      c._chunk_images_to_parts(
          [b"img1"], chunk_size=2, overlap=2, mime_type="image/png"
      )

  def test_prepare_request_contents_images(self):
    c = classifier.MultiDocumentClassifier(self.mock_client)
    images = [b"img1"]

    expected = [[
        "==Start of Document==\n",
        "==Screenshot for page 1==\n",
        llm_client.MediaPart(data=b"img1", mime_type="image/jpeg"),
        "\n==End of Document==\n\n",
        "test prompt",
    ]]

    actual = c._prepare_request_contents(
        images,
        "test prompt",
        mime_type="image/jpeg",
        chunk_size=15,
        overlap=1,
    )
    self.assertEqual(actual, expected)

  @mock.patch.object(
      classifier.DocumentClassifierBase,
      "_chunk_images_to_parts",
      autospec=True,
      spec_set=True,
  )
  def test_multi_document_classifier_partial_failure_and_metadata(
      self, mock_chunk
  ):
    mock_chunk.return_value = [
        ["chunk1"],
        ["chunk2"],
    ]

    mock_response1 = mock.Mock()
    mock_response1.parsed = standardized_composite_medical_document.CompositeDocument(
        segments=[
            standardized_composite_medical_document.DocumentSegment(
                document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                reasoning="Lab",
                start_page=1,
                end_page=2,
            )
        ]
    )

    def generate_content_side_effect(contents, **kwargs):
      del kwargs
      usage_list = token_usage_var.get()
      for part in contents:
        if isinstance(part, str):
          if "chunk1" in part:
            if usage_list is not None:
              usage_list.append(
                  LLMUsage(
                      prompt_tokens=10, completion_tokens=5, total_tokens=15
                  )
              )
            return mock_response1
          elif "chunk2" in part:
            raise ValueError("Simulated LLM Failure")
      return mock.DEFAULT

    self.mock_client.generate_content.side_effect = generate_content_side_effect
    self.mock_client.supports_pdf = False

    c = classifier.MultiDocumentClassifier(self.mock_client)

    # Set up context variables to collect metadata
    parent_token_usages = []
    parent_latencies = []
    token_usage_token = token_usage_var.set(parent_token_usages)
    latencies_token = classifier.classification_latencies_var.set(
        parent_latencies
    )

    # Assert logs to verify chunk numbers are correct (kills mutant on chunk_num)
    with self.assertLogs(level="INFO") as log:
      try:
        result = c.classify(
            b"fake_pdf_content", split_into_chunks=True, chunk_size=2
        )
      finally:
        token_usage_var.reset(token_usage_token)
        classifier.classification_latencies_var.reset(latencies_token)

    # Verify logs (kills mutant on chunk_num)
    log_output = "\n".join(log.output)
    self.assertIn("Processing classification chunk 1/2", log_output)
    self.assertIn("Classification chunk 1/2 completed", log_output)
    self.assertIn("Classification chunk 2/2 FAILED with exception", log_output)

    # Verify that we got results from the successful chunk
    self.assertLen(result.segments, 1)
    self.assertEqual(
        result.segments[0].document_type,
        document_types.MedicalDocumentType.LABORATORY_REPORT,
    )
    self.assertEqual(result.segments[0].start_page, 1)
    self.assertEqual(result.segments[0].end_page, 2)

    # Verify that metadata was collected correctly
    self.assertLen(parent_token_usages, 1)
    self.assertEqual(parent_token_usages[0].prompt_tokens, 10)
    self.assertEqual(parent_token_usages[0].completion_tokens, 5)
    self.assertEqual(parent_token_usages[0].total_tokens, 15)

    # Verify that latency is recorded
    self.assertLen(parent_latencies, 1)
    self.assertGreater(parent_latencies[0], 0.0)

  def test_chunk_images_to_parts_scenarios(self):
    c = classifier.MultiDocumentClassifier(self.mock_client)

    # Case 1: total_pages == chunk_size
    images = [b"img1", b"img2", b"img3", b"img4", b"img5"]
    chunks = c._chunk_images_to_parts(
        images=images, chunk_size=5, overlap=1, mime_type="image/png"
    )
    self.assertLen(chunks, 1)

    # Case 2: total_pages < chunk_size
    images = [b"img1", b"img2", b"img3"]
    chunks = c._chunk_images_to_parts(
        images=images, chunk_size=5, overlap=1, mime_type="image/png"
    )
    self.assertLen(chunks, 1)

    # Case 3: total_pages > chunk_size
    images = [
        b"img1",
        b"img2",
        b"img3",
        b"img4",
        b"img5",
        b"img6",
    ]
    chunks = c._chunk_images_to_parts(
        images=images, chunk_size=5, overlap=1, mime_type="image/png"
    )
    self.assertLen(chunks, 2)

    # Case 4: total_pages = 20, chunk_size = 10, overlap = 1
    images = [b"img"] * 20
    chunks = c._chunk_images_to_parts(
        images=images, chunk_size=10, overlap=1, mime_type="image/png"
    )
    self.assertLen(chunks, 3)

    # Case 5: total_pages = 19, chunk_size = 10, overlap = 1
    images = [b"img"] * 19
    chunks = c._chunk_images_to_parts(
        images=images, chunk_size=10, overlap=1, mime_type="image/png"
    )
    self.assertLen(chunks, 2)

  def test_normalize_document_segments_clamps_and_drops_empty_spans(self):
    self.mock_client.generate_content.return_value = llm_client.MockResponse(
        text="{}",
        parsed=standardized_composite_medical_document.CompositeDocument(
            segments=[
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                    reasoning="second first",
                    start_page=3,
                    end_page=10,
                ),
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                    reasoning="first",
                    start_page=0,
                    end_page=4,
                ),
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.IMMUNIZATION,
                    reasoning="completely inverted after shift",
                    start_page=5,
                    end_page=5,
                ),
            ]
        ),
    )
    c = classifier.MultiDocumentClassifier(
        self.mock_client,
        normalize_segments=True,
    )
    normalized = c.classify([b"p"] * 6)
    self.assertLen(normalized.segments, 2)
    self.assertEqual(
        (normalized.segments[0].start_page, normalized.segments[0].end_page),
        (1, 4),
    )
    self.assertEqual(
        (normalized.segments[1].start_page, normalized.segments[1].end_page),
        (5, 6),
    )

  def test_multi_document_classifier_sequential_prompt_and_split_defaults(self):
    self.mock_client.generate_content.return_value = llm_client.MockResponse(
        text="{}",
        parsed=standardized_composite_medical_document.CompositeDocument(
            segments=[
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                    reasoning="lab",
                    start_page=0,
                    end_page=9,
                )
            ]
        ),
    )
    c = classifier.MultiDocumentClassifier(
        self.mock_client,
        prompt=lambda page_count: f"classify {page_count} pages",
        split_into_chunks=False,
        max_workers=1,
        normalize_segments=True,
    )
    with mock.patch.object(
        concurrent.futures, "ThreadPoolExecutor", autospec=True
    ) as mock_pool:
      result = c.classify([b"p1", b"p2"], chunk_size=1)

    mock_pool.assert_not_called()
    self.assertEqual(self.mock_client.generate_content.call_count, 1)
    kwargs = self.mock_client.generate_content.call_args.kwargs
    self.assertEqual(kwargs["config"], {"temperature": 0.0})
    self.assertEqual(
        kwargs["contents"],
        [
            "==Start of Document==\n",
            "==Screenshot for page 1==\n",
            llm_client.MediaPart(data=b"p1", mime_type="image/png"),
            "==Screenshot for page 2==\n",
            llm_client.MediaPart(data=b"p2", mime_type="image/png"),
            "\n==End of Document==\n\n",
            "classify 2 pages",
        ],
    )
    self.assertEqual(
        (result.segments[0].start_page, result.segments[0].end_page), (1, 2)
    )

  def test_multi_document_classifier_static_prompt_and_multichunk_sequential(
      self,
  ):
    self.mock_client.generate_content.return_value = llm_client.MockResponse(
        text="{}",
        parsed=standardized_composite_medical_document.CompositeDocument(
            segments=[
                standardized_composite_medical_document.DocumentSegment(
                    document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
                    reasoning="lab",
                    start_page=1,
                    end_page=2,
                )
            ]
        ),
    )
    c = classifier.MultiDocumentClassifier(
        self.mock_client,
        prompt="static default prompt",
        max_workers=1,
    )
    with mock.patch.object(
        concurrent.futures, "ThreadPoolExecutor", autospec=True
    ) as mock_pool:
      c.classify([b"p1", b"p2", b"p3"], chunk_size=2)

    mock_pool.assert_not_called()
    self.assertEqual(self.mock_client.generate_content.call_count, 2)
    self.assertEqual(
        self.mock_client.generate_content.call_args.kwargs["contents"][-1],
        "static default prompt",
    )

  def test_multi_document_classifier_invalid_max_workers(self):
    with self.assertRaisesRegex(ValueError, "max_workers must be a positive"):
      classifier.MultiDocumentClassifier(self.mock_client, max_workers=0)
    with self.assertRaisesRegex(ValueError, "max_workers must be a positive"):
      classifier.MultiDocumentClassifier(self.mock_client, max_workers=-1)

  def test_get_default_prompt_and_public_normalize_segments(self):
    prompt = classifier.MultiDocumentClassifier.get_default_prompt()
    self.assertNotEmpty(prompt)

    doc = standardized_composite_medical_document.CompositeDocument(
        segments=[
            standardized_composite_medical_document.DocumentSegment(
                document_type=document_types.MedicalDocumentType.PRESCRIPTION,
                reasoning="rx",
                start_page=0,
                end_page=5,
            )
        ]
    )
    normalized = classifier.normalize_document_segments(doc, page_count=3)
    self.assertLen(normalized.segments, 1)
    self.assertEqual(
        (normalized.segments[0].start_page, normalized.segments[0].end_page),
        (1, 3),
    )


if __name__ == "__main__":
  absltest.main()
