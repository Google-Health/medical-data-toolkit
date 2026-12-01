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

import concurrent.futures
import logging
from unittest import mock

from absl.testing import absltest
import pydantic

from src.document_to_fhir.common import llm_client
from src.document_to_fhir.common import pdf_util
from src.document_to_fhir.common.model_client import LLMUsage
from src.document_to_fhir.common.model_client import token_usage_var
from src.document_to_fhir.common.schema import document_types
from src.document_to_fhir.common.schema import standardized_composite_medical_document
from src.document_to_fhir.core.fhir import fhir_utils
from src.document_to_fhir.core.orchestrator import composite_document_standardizer
from src.document_to_fhir.core.orchestrator import medical_document_standardizer


class CompositeDocumentStandardizerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.mock_classifier = mock.Mock()
    self.mock_classifier.process_handwritten_medical_pages.side_effect = (
        lambda x: x
    )
    self.mock_standardizer = mock.Mock()
    self.standardizers = {
        document_types.MedicalDocumentType.LABORATORY_REPORT: (
            self.mock_standardizer
        )
    }

  @mock.patch(
      "src.document_to_fhir.common.pdf_util.convert_pdf_pages_to_png_images"
  )
  def test_standardize_policy_allow_only_supported_skips(
      self, mock_convert
  ):
    mock_convert.return_value = [b"page1"]

    # Mock classifier to return an unsupported document type
    mock_segment = mock.Mock()
    mock_segment.document_type = document_types.MedicalDocumentType.NON_MEDICAL
    mock_segment.start_page = 1
    mock_segment.end_page = 1
    mock_doc = mock.Mock()
    mock_doc.segments = [mock_segment]
    self.mock_classifier.classify.return_value = mock_doc
    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=(
            document_types.DocumentStandardizationPolicy.ALLOW_ONLY_SUPPORTED
        ),
    )

    result = standardizer.standardize(b"fake_pdf_content")

    self.assertEqual(result.n_documents, 1)
    self.assertEqual(
        result.standardized_medical_documents[0].document_type,
        document_types.MedicalDocumentType.NON_MEDICAL,
    )

  @mock.patch.object(
      fhir_utils.json_format,
      "print_fhir_to_json_string",
      autospec=True,
  )
  @mock.patch(
      "src.document_to_fhir.common.pdf_util.convert_pdf_pages_to_png_images"
  )
  def test_standardize_policy_accept_all_continues(
      self, mock_convert, mock_print_fhir
  ):
    mock_convert.return_value = [b"page1", b"page2", b"page3"]
    mock_print_fhir.return_value = "{}"

    # Mock classifier to return supported and unsupported types
    mock_segment_lab = mock.Mock()
    mock_segment_lab.document_type = (
        document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_segment_lab.start_page = 1
    mock_segment_lab.end_page = 1

    mock_segment_presc = mock.Mock()
    mock_segment_presc.document_type = (
        document_types.MedicalDocumentType.PRESCRIPTION
    )
    mock_segment_presc.start_page = 2
    mock_segment_presc.end_page = 2

    mock_segment_other = mock.Mock()
    mock_segment_other.document_type = (
        document_types.MedicalDocumentType.NON_MEDICAL
    )
    mock_segment_other.start_page = 3
    mock_segment_other.end_page = 3

    mock_doc = mock.Mock()
    mock_doc.segments = [
        mock_segment_lab,
        mock_segment_presc,
        mock_segment_other,
    ]
    self.mock_classifier.classify.return_value = mock_doc

    # Mock standardizer for LAB_REPORT
    self.mock_standardizer.standardize.return_value = (
        mock.Mock(),
        mock.Mock(),
        {},
    )

    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=document_types.DocumentStandardizationPolicy.ACCEPT_ALL,
    )

    result = standardizer.standardize(b"fake_pdf_content")

    self.mock_classifier.classify.assert_called_once()
    # Since we have at least one segment to process (LABORATORY_REPORT), it
    # should NOT return early.
    mock_convert.assert_called_once()
    # We only have standardizer for LAB_REPORT
    self.mock_standardizer.standardize.assert_called_once()
    self.assertEqual(result.n_documents, 3)
    self.assertEqual(
        result.standardized_medical_documents[0].document_type,
        document_types.MedicalDocumentType.LABORATORY_REPORT,
    )
    self.assertEqual(
        result.standardized_medical_documents[1].document_type,
        document_types.MedicalDocumentType.PRESCRIPTION,
    )
    self.assertEqual(
        result.standardized_medical_documents[2].document_type,
        document_types.MedicalDocumentType.NON_MEDICAL,
    )

  @mock.patch.object(
      fhir_utils.json_format,
      "print_fhir_to_json_string",
      autospec=True,
  )
  @mock.patch(
      "src.document_to_fhir.common.pdf_util.convert_pdf_pages_to_png_images"
  )
  def test_standardize_policy_allow_unsupported_non_medical_filters_other(
      self, mock_convert, mock_print_fhir
  ):
    mock_convert.return_value = [b"page1", b"page2"]
    mock_print_fhir.return_value = "{}"

    # Mock classifier to return a supported and an unsupported non-medical type
    mock_segment_supported = mock.Mock()
    mock_segment_supported.document_type = (
        document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_segment_supported.start_page = 1
    mock_segment_supported.end_page = 1

    mock_segment_other = mock.Mock()
    mock_segment_other.document_type = (
        document_types.MedicalDocumentType.NON_MEDICAL
    )
    mock_segment_other.start_page = 2
    mock_segment_other.end_page = 2

    mock_doc = mock.Mock()
    mock_doc.segments = [mock_segment_supported, mock_segment_other]
    self.mock_classifier.classify.return_value = mock_doc

    # Mock standardizer to return something
    self.mock_standardizer.standardize.return_value = (
        mock.Mock(),
        mock.Mock(),
        {},
    )

    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=document_types.DocumentStandardizationPolicy.ALLOW_UNSUPPORTED_NON_MEDICAL,
    )

    result = standardizer.standardize(b"fake_pdf_content")

    self.mock_classifier.classify.assert_called_once()
    mock_convert.assert_called_once()
    self.mock_standardizer.standardize.assert_called_once()
    self.assertEqual(result.n_documents, 2)
    self.assertEqual(
        result.standardized_medical_documents[0].document_type,
        document_types.MedicalDocumentType.LABORATORY_REPORT,
    )

    self.assertEqual(
        result.standardized_medical_documents[1].document_type,
        document_types.MedicalDocumentType.NON_MEDICAL,
    )

  @mock.patch(
      "src.document_to_fhir.common.pdf_util.convert_pdf_pages_to_png_images"
  )
  def test_standardize_policy_allow_unsupported_non_medical_discards_medical(
      self, mock_convert
  ):

    mock_convert.return_value = [b"page1", b"page2"]

    # Mock classifier to return a supported and an unsupported medical type
    mock_segment_supported = mock.Mock()
    mock_segment_supported.document_type = (
        document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_segment_supported.start_page = 1
    mock_segment_supported.end_page = 1

    mock_segment_prescription = mock.Mock()
    mock_segment_prescription.document_type = (
        document_types.MedicalDocumentType.PRESCRIPTION
    )
    mock_segment_prescription.start_page = 2
    mock_segment_prescription.end_page = 2

    mock_doc = mock.Mock()
    mock_doc.segments = [mock_segment_supported, mock_segment_prescription]
    self.mock_classifier.classify.return_value = mock_doc

    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=document_types.DocumentStandardizationPolicy.ALLOW_UNSUPPORTED_NON_MEDICAL,
    )

    result = standardizer.standardize(b"fake_pdf_content")

    self.mock_classifier.classify.assert_called_once()
    # Pre-processing is run upfront before classification, so
    # mock_convert is called.
    mock_convert.assert_called_once()
    self.mock_standardizer.standardize.assert_not_called()
    self.assertEqual(result.n_documents, 2)
    self.assertEqual(
        result.standardized_medical_documents[0].document_type,
        document_types.MedicalDocumentType.LABORATORY_REPORT,
    )
    self.assertEqual(
        result.standardized_medical_documents[1].document_type,
        document_types.MedicalDocumentType.PRESCRIPTION,
    )

  @mock.patch(
      "src.document_to_fhir.core.fhir.abdm.abdm_bundle_enricher.add_document_reference_to_bundle"
  )
  @mock.patch.object(
      fhir_utils.json_format,
      "print_fhir_to_json_string",
      autospec=True,
  )
  @mock.patch(
      "src.document_to_fhir.common.pdf_util.convert_pdf_pages_to_png_images"
  )
  def test_standardize_attaches_document_reference(
      self, mock_convert, mock_print_fhir, mock_add_doc_ref
  ):
    mock_convert.return_value = [b"page1"]
    mock_print_fhir.return_value = '{"entry": []}'

    updated_bundle = {
        "entry": [{"resource": {"resourceType": "DocumentReference"}}]
    }
    mock_add_doc_ref.return_value = (updated_bundle, True)

    # Mock classifier
    mock_segment = mock.Mock()
    mock_segment.document_type = (
        document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_segment.start_page = 1
    mock_segment.end_page = 1
    mock_doc = mock.Mock()
    mock_doc.segments = [mock_segment]
    self.mock_classifier.classify.return_value = mock_doc

    # Mock standardizer
    self.mock_standardizer.standardize.return_value = (
        mock.Mock(),
        mock.Mock(),
        {},
    )

    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=self.standardizers,
            attach_document_to_bundle=True,
        )
    )

    result = standardizer.standardize(b"fake_pdf_content")

    self.assertEqual(result.n_documents, 1)
    doc = result.standardized_medical_documents[0]
    self.assertEqual(doc.fhir_bundle, updated_bundle)

  @mock.patch.object(
      fhir_utils.json_format,
      "print_fhir_to_json_string",
      autospec=True,
  )
  @mock.patch(
      "src.document_to_fhir.common.pdf_util.convert_pdf_pages_to_png_images"
  )
  def test_standardize_returns_metadata(
      self, mock_convert, mock_print_fhir
  ):
    mock_convert.return_value = [b"page1", b"page2"]
    mock_print_fhir.return_value = "{}"

    # Mock classifier
    mock_segment = mock.Mock()
    mock_segment.document_type = (
        document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_segment.start_page = 1
    mock_segment.end_page = 2
    mock_doc = mock.Mock()
    mock_doc.segments = [mock_segment]

    def mock_classify(*unused_args, **unused_kwargs):
      # Simulate classification token usage
      usage_list = token_usage_var.get()
      if usage_list is not None:
        usage_list.append(
            LLMUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        )
      return mock_doc

    self.mock_classifier.classify.side_effect = mock_classify

    # Mock standardizer
    def mock_standardize(*unused_args, **unused_kwargs):
      # Simulate standardization token usage
      usage_list = token_usage_var.get()
      if usage_list is not None:
        usage_list.append(
            LLMUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30)
        )
      return (
          mock.Mock(),
          mock.Mock(),
          {
              "extraction": 10.0,
              "terminology_mapping": 5.0,
              "fhir_generation": 2.0,
          },
      )

    self.mock_standardizer.standardize.side_effect = mock_standardize

    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=self.standardizers,
            return_metadata=True,
        )
    )

    result = standardizer.standardize(b"fake_pdf_content")

    self.assertIsNotNone(result.metadata)
    assert result.metadata is not None
    self.assertIn("total", result.metadata.latency_ms)
    self.assertIn("classification", result.metadata.latency_ms)
    self.assertIn("standardization", result.metadata.latency_ms)
    self.assertLen(result.metadata.latency_ms["standardization"]["segments"], 1)

    # Verify tokens
    self.assertLen(result.metadata.token_usage["classification"], 1)  # pyrefly: ignore[unsupported-operation]
    self.assertEqual(
        result.metadata.token_usage["classification"][0]["total_tokens"], 15  # pyrefly: ignore[unsupported-operation]
    )
    self.assertLen(result.metadata.token_usage["standardization"], 1)  # pyrefly: ignore[unsupported-operation]
    self.assertEqual(
        result.metadata.token_usage["standardization"][0]["document_type"],  # pyrefly: ignore[unsupported-operation]
        document_types.MedicalDocumentType.LABORATORY_REPORT.value,
    )
    self.assertLen(
        result.metadata.token_usage["standardization"][0]["calls"], 1  # pyrefly: ignore[unsupported-operation]
    )
    self.assertEqual(
        result.metadata.token_usage["standardization"][0]["calls"][0][  # pyrefly: ignore[unsupported-operation]
            "total_tokens"
        ],
        30,
    )
    self.assertNotIn("total", result.metadata.token_usage)  # pyrefly: ignore[bad-argument-type]

  def test_standardize_unsupported_mime_type_raises_value_error(self):
    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=self.standardizers,
        )
    )
    with self.assertRaises(ValueError):
      standardizer.standardize(b"fake_content", mime_type="text/plain")

  @mock.patch.object(
      fhir_utils.json_format,
      "print_fhir_to_json_string",
      autospec=True,
  )
  @mock.patch(
      "src.document_to_fhir.common.pdf_util.convert_pdf_pages_to_png_images"
  )
  def test_standardize_image_input(self, mock_convert, mock_print_fhir):
    mock_print_fhir.return_value = "{}"
    # Mock classifier
    mock_segment = mock.Mock()
    mock_segment.document_type = (
        document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_segment.start_page = 1
    mock_segment.end_page = 1
    mock_doc = mock.Mock()
    mock_doc.segments = [mock_segment]
    self.mock_classifier.classify.return_value = mock_doc

    # Mock standardizer
    self.mock_standardizer.standardize.return_value = (
        mock.Mock(),
        mock.Mock(),
        {},
    )

    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=self.standardizers,
        )
    )

    result = standardizer.standardize(
        b"fake_image_content", mime_type="image/jpeg"
    )

    # pdf_util.convert_pdf_pages_to_png_images should not be called.
    mock_convert.assert_not_called()
    self.mock_classifier.classify.assert_called_once_with(
        [b"fake_image_content"], temperature=0, mime_type="image/jpeg"
    )
    self.assertEqual(result.n_documents, 1)

  @mock.patch.object(
      fhir_utils.json_format,
      "print_fhir_to_json_string",
      autospec=True,
  )
  def test_standardize_with_log_metrics_false(self, mock_print_fhir):
    mock_print_fhir.return_value = "{}"
    # Mock classifier
    mock_segment = mock.Mock()
    mock_segment.document_type = (
        document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_segment.start_page = 1
    mock_segment.end_page = 1
    mock_doc = mock.Mock()
    mock_doc.segments = [mock_segment]
    self.mock_classifier.classify.return_value = mock_doc

    # Mock standardizer
    self.mock_standardizer.standardize.return_value = (
        mock.Mock(),
        mock.Mock(),
        {},
    )

    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=self.standardizers,
            log_metrics=False,
        )
    )

    # We assert that no log messages at level INFO or above are printed
    # by our pipeline metrics logger when log_metrics=False.
    with self.assertLogs(level="INFO") as log_watcher:
      logging.info("dummy_log_before")
      standardizer.standardize(b"fake_image_content", mime_type="image/jpeg")
      logging.info("dummy_log_after")

    # The pipeline metrics log should NOT be in log_watcher.output
    has_pipeline_metrics_log = any(
        "MDDAS Pipeline Metrics" in log for log in log_watcher.output
    )
    self.assertFalse(
        has_pipeline_metrics_log,
        "Pipeline metrics were logged even though log_metrics=False:"
        f" {log_watcher.output}",
    )

  def test_partition_segments_accept_all_with_all_supported(self):
    mock_seg_lab = mock.Mock(
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT
    )

    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=self.standardizers,
            document_standardization_policy=(
                document_types.DocumentStandardizationPolicy.ACCEPT_ALL
            ),
        )
    )
    to_process, to_pass_through = standardizer._partition_segments(
        [mock_seg_lab]
    )
    self.assertEqual(to_process, [mock_seg_lab])
    self.assertEqual(to_pass_through, [])

  def test_partition_segments_accept_all_with_unsupported_mix(self):
    mock_seg_lab = mock.Mock(
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_seg_presc = mock.Mock(
        document_type=document_types.MedicalDocumentType.PRESCRIPTION
    )
    # self.standardizers only has LABORATORY_REPORT, so PRESCRIPTION is
    # unsupported
    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=self.standardizers,
            document_standardization_policy=(
                document_types.DocumentStandardizationPolicy.ACCEPT_ALL
            ),
        )
    )
    to_process, to_pass_through = standardizer._partition_segments(
        [mock_seg_lab, mock_seg_presc]
    )
    self.assertEqual(to_process, [mock_seg_lab])
    self.assertEqual(to_pass_through, [mock_seg_presc])

  def test_partition_segments_allow_only_supported_with_all_supported(self):
    mock_seg_lab = mock.Mock(
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=(
            document_types.DocumentStandardizationPolicy.ALLOW_ONLY_SUPPORTED
        ),
    )
    to_process, to_pass_through = standardizer._partition_segments(
        [mock_seg_lab]
    )
    self.assertEqual(to_process, [mock_seg_lab])
    self.assertEqual(to_pass_through, [])

  def test_partition_segments_allow_only_supported_with_unsupported_mix(self):
    mock_seg_lab = mock.Mock(
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_seg_presc = mock.Mock(
        document_type=document_types.MedicalDocumentType.PRESCRIPTION
    )
    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=(
            document_types.DocumentStandardizationPolicy.ALLOW_ONLY_SUPPORTED
        ),
    )
    to_process, to_pass_through = standardizer._partition_segments(
        [mock_seg_lab, mock_seg_presc]
    )
    self.assertEqual(to_process, [])
    self.assertEqual(to_pass_through, [mock_seg_lab, mock_seg_presc])

  def test_partition_segments_allow_only_supported_with_non_medical(self):
    mock_seg_lab = mock.Mock(
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_seg_non_med = mock.Mock(
        document_type=document_types.MedicalDocumentType.NON_MEDICAL
    )
    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=(
            document_types.DocumentStandardizationPolicy.ALLOW_ONLY_SUPPORTED
        ),
    )
    to_process, to_pass_through = standardizer._partition_segments(
        [mock_seg_lab, mock_seg_non_med]
    )
    self.assertEqual(to_process, [])
    self.assertEqual(to_pass_through, [mock_seg_lab, mock_seg_non_med])

  def test_partition_segments_allow_unsupported_non_medical_with_non_medical(
      self,
  ):
    mock_seg_lab = mock.Mock(
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_seg_non_med = mock.Mock(
        document_type=document_types.MedicalDocumentType.NON_MEDICAL
    )
    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=(
            document_types.DocumentStandardizationPolicy.ALLOW_UNSUPPORTED_NON_MEDICAL
        ),
    )
    to_process, to_pass_through = standardizer._partition_segments(
        [mock_seg_lab, mock_seg_non_med]
    )
    self.assertEqual(to_process, [mock_seg_lab])
    self.assertEqual(to_pass_through, [mock_seg_non_med])

  def test_partition_segments_allow_unsupported_non_medical_with_smart_report(
      self,
  ):
    mock_seg_lab = mock.Mock(
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_seg_smart_report = mock.Mock(
        document_type=document_types.MedicalDocumentType.SMART_REPORT
    )
    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=(
            document_types.DocumentStandardizationPolicy.ALLOW_UNSUPPORTED_NON_MEDICAL
        ),
    )
    to_process, to_pass_through = standardizer._partition_segments(
        [mock_seg_lab, mock_seg_smart_report]
    )
    self.assertEqual(to_process, [mock_seg_lab])
    self.assertEqual(to_pass_through, [mock_seg_smart_report])

  def test_partition_segments_allow_unsupported_non_medical_with_medical_unsupported(
      self,
  ):
    mock_seg_lab = mock.Mock(
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_seg_presc = mock.Mock(
        document_type=document_types.MedicalDocumentType.PRESCRIPTION
    )
    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=(
            document_types.DocumentStandardizationPolicy.ALLOW_UNSUPPORTED_NON_MEDICAL
        ),
    )
    to_process, to_pass_through = standardizer._partition_segments(
        [mock_seg_lab, mock_seg_presc]
    )
    self.assertEqual(to_process, [])
    self.assertEqual(to_pass_through, [mock_seg_lab, mock_seg_presc])

  def test_partition_segments_allow_unsupported_non_medical_with_non_medical_and_medical_non_lab(
      self,
  ):
    mock_seg_non_med = mock.Mock(
        document_type=document_types.MedicalDocumentType.NON_MEDICAL
    )
    mock_seg_presc = mock.Mock(
        document_type=document_types.MedicalDocumentType.PRESCRIPTION
    )
    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=(
            document_types.DocumentStandardizationPolicy.ALLOW_UNSUPPORTED_NON_MEDICAL
        ),
    )
    to_process, to_pass_through = standardizer._partition_segments(
        [mock_seg_non_med, mock_seg_presc]
    )
    self.assertEqual(to_process, [])
    self.assertEqual(to_pass_through, [mock_seg_non_med, mock_seg_presc])

  def test_partition_segments_allow_unsupported_non_medical_with_smart_report_and_medical_non_lab(
      self,
  ):
    mock_seg_smart_report = mock.Mock(
        document_type=document_types.MedicalDocumentType.SMART_REPORT
    )
    mock_seg_presc = mock.Mock(
        document_type=document_types.MedicalDocumentType.PRESCRIPTION
    )
    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=(
            document_types.DocumentStandardizationPolicy.ALLOW_UNSUPPORTED_NON_MEDICAL
        ),
    )
    to_process, to_pass_through = standardizer._partition_segments(
        [mock_seg_smart_report, mock_seg_presc]
    )
    self.assertEqual(to_process, [])
    self.assertEqual(to_pass_through, [mock_seg_smart_report, mock_seg_presc])

  def test_partition_segments_allow_unsupported_non_medical_with_radiology_image(
      self,
  ):
    mock_seg_lab = mock.Mock(
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT
    )
    mock_seg_radiology_image = mock.Mock(
        document_type=document_types.MedicalDocumentType.RADIOLOGY_IMAGE
    )
    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=(
            document_types.DocumentStandardizationPolicy.ALLOW_UNSUPPORTED_NON_MEDICAL
        ),
    )
    to_process, to_pass_through = standardizer._partition_segments(
        [mock_seg_lab, mock_seg_radiology_image]
    )
    self.assertEqual(to_process, [mock_seg_lab])
    self.assertEqual(to_pass_through, [mock_seg_radiology_image])

  def test_partition_segments_allow_unsupported_non_medical_with_radiology_image_and_medical_non_lab(
      self,
  ):
    mock_seg_radiology_image = mock.Mock(
        document_type=document_types.MedicalDocumentType.RADIOLOGY_IMAGE
    )
    mock_seg_presc = mock.Mock(
        document_type=document_types.MedicalDocumentType.PRESCRIPTION
    )
    standardizer = composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=self.mock_classifier,
        standardizers=self.standardizers,
        document_standardization_policy=(
            document_types.DocumentStandardizationPolicy.ALLOW_UNSUPPORTED_NON_MEDICAL
        ),
    )
    to_process, to_pass_through = standardizer._partition_segments(
        [mock_seg_radiology_image, mock_seg_presc]
    )
    self.assertEqual(to_process, [])
    self.assertEqual(
        to_pass_through, [mock_seg_radiology_image, mock_seg_presc]
    )

  def test_config_validation_and_legacy_conflict(self):
    with self.assertRaisesRegex(ValueError, "pdf_to_image_dpi"):
      composite_document_standardizer.CompositeStandardizerConfig(
          pdf_to_image_dpi=0
      )
    with self.assertRaisesRegex(ValueError, "max_pdf_pages"):
      composite_document_standardizer.CompositeStandardizerConfig(
          max_pdf_pages=0
      )
    with self.assertRaisesRegex(ValueError, "pdf_conversion_workers"):
      composite_document_standardizer.CompositeStandardizerConfig(
          pdf_conversion_workers=0
      )
    with self.assertRaisesRegex(ValueError, "max_workers"):
      composite_document_standardizer.CompositeStandardizerConfig(max_workers=0)

    cfg = composite_document_standardizer.CompositeStandardizerConfig(
        return_metadata=True
    )
    with self.assertRaisesRegex(ValueError, "Cannot specify both 'config'"):
      composite_document_standardizer.CompositeDocumentStandardizer(
          classifier=self.mock_classifier,
          standardizers=self.standardizers,
          return_metadata=False,
          config=cfg,
      )

  @mock.patch.object(
      concurrent.futures,
      "ThreadPoolExecutor",
      autospec=True,
  )
  @mock.patch.object(
      pdf_util,
      "convert_pdf_pages_to_png_images",
      autospec=True,
  )
  def test_standardize_config_sequential_and_error_handling(
      self, mock_convert, mock_executor
  ):
    mock_convert.return_value = [b"page1", b"page2"]
    seg_lab = standardized_composite_medical_document.DocumentSegment(
        reasoning="Lab report",
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
        start_page=1,
        end_page=1,
    )
    seg_presc = standardized_composite_medical_document.DocumentSegment(
        reasoning="Prescription",
        document_type=document_types.MedicalDocumentType.PRESCRIPTION,
        start_page=2,
        end_page=2,
    )
    composite_doc = standardized_composite_medical_document.CompositeDocument(
        segments=[seg_lab, seg_presc]
    )
    self.mock_classifier.classify.return_value = composite_doc
    self.mock_classifier.process_handwritten_medical_pages.return_value = (
        composite_doc
    )

    mock_presc_std = mock.create_autospec(
        medical_document_standardizer.MedicalDocumentStandardizer, instance=True
    )
    mock_presc_std.standardize.side_effect = RuntimeError("segment failure")
    self.mock_standardizer.standardize.return_value = (
        mock.Mock(),
        {"resourceType": "Bundle"},
        {"extraction": 1.0},
    )
    standardizers = {
        document_types.MedicalDocumentType.LABORATORY_REPORT: (
            self.mock_standardizer
        ),
        document_types.MedicalDocumentType.PRESCRIPTION: mock_presc_std,
    }

    config = composite_document_standardizer.CompositeStandardizerConfig(
        pdf_to_image_dpi=200,
        max_pdf_pages=10,
        pdf_conversion_workers=1,
        max_workers=1,
        fail_on_segment_error=False,
    )
    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=standardizers,
            config=config,
        )
    )

    result = standardizer.standardize(b"fake_pdf_content")

    mock_executor.assert_not_called()
    mock_convert.assert_called_once_with(
        b"fake_pdf_content", 200, max_workers=1, max_pages=10
    )
    self.mock_classifier.classify.assert_called_once_with(
        [b"page1", b"page2"],
        temperature=0,
        mime_type="image/png",
    )
    self.assertEqual(result.n_documents, 2)
    self.assertIsNotNone(result.standardized_medical_documents[0].fhir_bundle)
    self.assertIsNone(result.standardized_medical_documents[0].error)
    self.assertEqual(
        result.standardized_medical_documents[1].document_type,
        document_types.MedicalDocumentType.PRESCRIPTION,
    )
    self.assertIsNone(result.standardized_medical_documents[1].medical_document)
    self.assertIsNone(result.standardized_medical_documents[1].fhir_bundle)
    self.assertEqual(
        result.standardized_medical_documents[1].error,
        "RuntimeError",
    )

  @mock.patch.object(
      pdf_util,
      "convert_pdf_pages_to_png_images",
      autospec=True,
  )
  def test_standardize_forwards_parallel_max_workers_and_fail_fast(
      self, mock_convert
  ):
    mock_convert.return_value = [b"page1", b"page2"]
    seg_lab = standardized_composite_medical_document.DocumentSegment(
        reasoning="Lab report",
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
        start_page=1,
        end_page=1,
    )
    seg_presc = standardized_composite_medical_document.DocumentSegment(
        reasoning="Prescription",
        document_type=document_types.MedicalDocumentType.PRESCRIPTION,
        start_page=2,
        end_page=2,
    )
    composite_doc = standardized_composite_medical_document.CompositeDocument(
        segments=[seg_lab, seg_presc]
    )
    self.mock_classifier.classify.return_value = composite_doc
    self.mock_classifier.process_handwritten_medical_pages.return_value = (
        composite_doc
    )

    mock_presc_std = mock.create_autospec(
        medical_document_standardizer.MedicalDocumentStandardizer, instance=True
    )
    mock_presc_std.standardize.side_effect = RuntimeError("boom")
    self.mock_standardizer.standardize.return_value = (
        mock.Mock(),
        {"resourceType": "Bundle"},
        {"extraction": 1.0},
    )
    standardizers = {
        document_types.MedicalDocumentType.LABORATORY_REPORT: (
            self.mock_standardizer
        ),
        document_types.MedicalDocumentType.PRESCRIPTION: mock_presc_std,
    }
    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=standardizers,
            config=composite_document_standardizer.CompositeStandardizerConfig(
                pdf_conversion_workers=2,
                max_workers=2,
                max_pdf_pages=5,
                fail_on_segment_error=True,
            ),
        )
    )

    with self.assertRaisesRegex(RuntimeError, "boom"):
      standardizer.standardize(b"fake_pdf_content")

    mock_convert.assert_called_once_with(
        b"fake_pdf_content", 300, max_workers=2, max_pages=5
    )

  @mock.patch.object(
      pdf_util,
      "convert_pdf_pages_to_png_images",
      autospec=True,
  )
  def test_standardize_default_pdf_conversion_call_args(self, mock_convert):
    mock_convert.return_value = [b"page1"]
    composite_doc = standardized_composite_medical_document.CompositeDocument(
        segments=[]
    )
    self.mock_classifier.classify.return_value = composite_doc
    self.mock_classifier.process_handwritten_medical_pages.return_value = (
        composite_doc
    )

    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=self.standardizers,
        )
    )
    standardizer.standardize(b"fake_pdf_content")

    mock_convert.assert_called_once_with(
        b"fake_pdf_content",
        composite_document_standardizer.TARGET_PDF_TO_IMAGE_DPI,
        max_workers=None,
        max_pages=None,
    )

  @mock.patch.object(
      pdf_util,
      "convert_pdf_pages_to_png_images",
      autospec=True,
  )
  def test_standardize_logs_and_reraises_unrecovered_error_when_not_fail_fast(
      self, mock_convert
  ):
    class _UnrecoveredSdkError(Exception):
      pass

    mock_convert.return_value = [b"page1"]
    seg_lab = standardized_composite_medical_document.DocumentSegment(
        reasoning="Lab report",
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
        start_page=1,
        end_page=1,
    )
    composite_doc = standardized_composite_medical_document.CompositeDocument(
        segments=[seg_lab]
    )
    self.mock_classifier.classify.return_value = composite_doc
    self.mock_classifier.process_handwritten_medical_pages.return_value = (
        composite_doc
    )
    self.mock_standardizer.standardize.side_effect = _UnrecoveredSdkError(
        "upstream api error"
    )

    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=self.standardizers,
            config=composite_document_standardizer.CompositeStandardizerConfig(
                max_workers=1,
                fail_on_segment_error=False,
            ),
        )
    )

    with self.assertLogs(level="ERROR") as log_watcher:
      with self.assertRaisesRegex(_UnrecoveredSdkError, "upstream api error"):
        standardizer.standardize(b"fake_pdf_content")

    self.assertTrue(
        any(
            "Segment standardization FAILED" in msg
            for msg in log_watcher.output
        ),
        log_watcher.output,
    )

  @mock.patch.object(
      pdf_util,
      "convert_pdf_pages_to_png_images",
      autospec=True,
  )
  def test_standardize_recovers_from_llm_client_error_when_not_fail_fast(
      self, mock_convert
  ):
    mock_convert.return_value = [b"page1", b"page2"]
    seg_lab = standardized_composite_medical_document.DocumentSegment(
        reasoning="Lab report",
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
        start_page=1,
        end_page=1,
    )
    seg_presc = standardized_composite_medical_document.DocumentSegment(
        reasoning="Prescription",
        document_type=document_types.MedicalDocumentType.PRESCRIPTION,
        start_page=2,
        end_page=2,
    )
    composite_doc = standardized_composite_medical_document.CompositeDocument(
        segments=[seg_lab, seg_presc]
    )
    self.mock_classifier.classify.return_value = composite_doc
    self.mock_classifier.process_handwritten_medical_pages.return_value = (
        composite_doc
    )

    mock_presc_std = mock.create_autospec(
        medical_document_standardizer.MedicalDocumentStandardizer, instance=True
    )
    mock_presc_std.standardize.side_effect = llm_client.TransientError(
        "GenAI API request failed: 503 UNAVAILABLE"
    )
    self.mock_standardizer.standardize.return_value = (
        mock.Mock(),
        {"resourceType": "Bundle"},
        {"extraction": 1.0},
    )
    standardizers = {
        document_types.MedicalDocumentType.LABORATORY_REPORT: (
            self.mock_standardizer
        ),
        document_types.MedicalDocumentType.PRESCRIPTION: mock_presc_std,
    }

    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=standardizers,
            config=composite_document_standardizer.CompositeStandardizerConfig(
                max_workers=1,
                fail_on_segment_error=False,
            ),
        )
    )
    result = standardizer.standardize(b"fake_pdf_content")

    self.assertEqual(result.n_documents, 2)
    self.assertIsNotNone(result.standardized_medical_documents[0].fhir_bundle)
    self.assertEqual(
        result.standardized_medical_documents[1].document_type,
        document_types.MedicalDocumentType.PRESCRIPTION,
    )
    self.assertIsNone(result.standardized_medical_documents[1].fhir_bundle)
    self.assertEqual(
        result.standardized_medical_documents[1].error,
        "TransientError",
    )

  @mock.patch.object(
      pdf_util,
      "convert_pdf_pages_to_png_images",
      autospec=True,
  )
  def test_standardize_failed_segment_records_error_and_metadata_vs_passthrough(
      self, mock_convert
  ):
    mock_convert.return_value = [b"page1", b"page2", b"page3"]
    seg_lab = standardized_composite_medical_document.DocumentSegment(
        reasoning="Lab report",
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
        start_page=1,
        end_page=1,
    )
    seg_presc = standardized_composite_medical_document.DocumentSegment(
        reasoning="Prescription",
        document_type=document_types.MedicalDocumentType.PRESCRIPTION,
        start_page=2,
        end_page=2,
    )
    seg_other = standardized_composite_medical_document.DocumentSegment(
        reasoning="Cover sheet",
        document_type=document_types.MedicalDocumentType.NON_MEDICAL,
        start_page=3,
        end_page=3,
    )
    composite_doc = standardized_composite_medical_document.CompositeDocument(
        segments=[seg_lab, seg_presc, seg_other]
    )
    self.mock_classifier.classify.return_value = composite_doc
    self.mock_classifier.process_handwritten_medical_pages.return_value = (
        composite_doc
    )

    def _failing_presc(*unused_args, **unused_kwargs):
      usages = token_usage_var.get()
      if usages is not None:
        usages.append(
            LLMUsage(prompt_tokens=50, completion_tokens=12, total_tokens=62)
        )
      try:
        raise TimeoutError("https://us-central1-aiplatform.googleapis.com/p/1")
      except TimeoutError as cause:
        raise llm_client.TransientError(
            "Vertex AI request failed: https://secret-project/endpoints/123"
        ) from cause

    mock_presc_std = mock.create_autospec(
        medical_document_standardizer.MedicalDocumentStandardizer, instance=True
    )
    mock_presc_std.standardize.side_effect = _failing_presc
    self.mock_standardizer.standardize.return_value = (
        mock.Mock(),
        {"resourceType": "Bundle"},
        {"extraction": 1.0},
    )
    standardizers = {
        document_types.MedicalDocumentType.LABORATORY_REPORT: (
            self.mock_standardizer
        ),
        document_types.MedicalDocumentType.PRESCRIPTION: mock_presc_std,
    }

    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=standardizers,
            config=composite_document_standardizer.CompositeStandardizerConfig(
                max_workers=1,
                fail_on_segment_error=False,
                return_metadata=True,
                log_metrics=True,
            ),
        )
    )
    with self.assertLogs(level="INFO") as info_logs:
      result = standardizer.standardize(b"fake_pdf_content")

    self.assertEqual(result.n_documents, 3)
    lab_doc, presc_doc, passthrough_doc = result.standardized_medical_documents
    self.assertIsNotNone(lab_doc.fhir_bundle)
    self.assertIsNone(lab_doc.error)
    self.assertIsNone(presc_doc.fhir_bundle)
    self.assertEqual(presc_doc.error, "TransientError(TimeoutError)")
    self.assertIsNone(passthrough_doc.fhir_bundle)
    self.assertIsNone(passthrough_doc.error)

    self.assertIsNotNone(result.metadata)
    assert result.metadata is not None
    lat_segments = result.metadata.latency_ms["standardization"]["segments"]
    self.assertLen(lat_segments, 2)
    failed_lat = next(
        s
        for s in lat_segments
        if s["document_type"] == document_types.MedicalDocumentType.PRESCRIPTION
    )
    self.assertEqual(failed_lat["error"], "TransientError(TimeoutError)")
    self.assertGreaterEqual(failed_lat["latency_ms"], 0.0)

    assert result.metadata.token_usage is not None
    usage_segments = result.metadata.token_usage["standardization"]
    self.assertLen(usage_segments, 2)
    failed_usage = next(
        s
        for s in usage_segments
        if s["document_type"] == document_types.MedicalDocumentType.PRESCRIPTION
    )
    self.assertEqual(failed_usage["error"], "TransientError(TimeoutError)")
    self.assertLen(failed_usage["calls"], 1)
    self.assertEqual(failed_usage["calls"][0]["total_tokens"], 62)

    combined_logs = "\n".join(info_logs.output)
    self.assertIn("FAILED (TransientError(TimeoutError)) | Call 1:", combined_logs)
    self.assertNotIn("secret-project", combined_logs)
    self.assertNotIn("  (Latency:", combined_logs)

  @mock.patch.object(
      pdf_util,
      "convert_pdf_pages_to_png_images",
      autospec=True,
  )
  def test_standardize_redacts_parsing_and_validation_error_messages(
      self, mock_convert
  ):
    class _PatientRecord(pydantic.BaseModel):
      age: int

    try:
      _PatientRecord.model_validate({"age": "SENSITIVE_PATIENT_PHI"})
    except pydantic.ValidationError as exc:
      validation_err = exc
    else:
      self.fail("Expected pydantic.ValidationError")

    mock_convert.return_value = [b"page1", b"page2"]
    seg_lab = standardized_composite_medical_document.DocumentSegment(
        reasoning="Lab report",
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
        start_page=1,
        end_page=1,
    )
    seg_presc = standardized_composite_medical_document.DocumentSegment(
        reasoning="Prescription",
        document_type=document_types.MedicalDocumentType.PRESCRIPTION,
        start_page=2,
        end_page=2,
    )
    composite_doc = standardized_composite_medical_document.CompositeDocument(
        segments=[seg_lab, seg_presc]
    )
    self.mock_classifier.classify.return_value = composite_doc
    self.mock_classifier.process_handwritten_medical_pages.return_value = (
        composite_doc
    )

    self.mock_standardizer.standardize.side_effect = (
        llm_client.ResponseParsingError(
            "Invalid JSON from model: RAW_LLM_PATIENT_TEXT"
        )
    )
    mock_presc_std = mock.create_autospec(
        medical_document_standardizer.MedicalDocumentStandardizer, instance=True
    )
    mock_presc_std.standardize.side_effect = validation_err
    standardizers = {
        document_types.MedicalDocumentType.LABORATORY_REPORT: (
            self.mock_standardizer
        ),
        document_types.MedicalDocumentType.PRESCRIPTION: mock_presc_std,
    }

    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=standardizers,
            config=composite_document_standardizer.CompositeStandardizerConfig(
                max_workers=1,
                fail_on_segment_error=False,
                return_metadata=True,
                log_metrics=True,
            ),
        )
    )
    with self.assertLogs(level="INFO") as log_watcher:
      result = standardizer.standardize(b"fake_pdf_content")

    lab_doc, presc_doc = result.standardized_medical_documents
    self.assertEqual(lab_doc.error, "ResponseParsingError")
    self.assertEqual(presc_doc.error, "ValidationError")

    assert result.metadata is not None
    lat_by_type = {
        s["document_type"]: s["error"]
        for s in result.metadata.latency_ms["standardization"]["segments"]
    }
    self.assertEqual(
        lat_by_type,
        {
            document_types.MedicalDocumentType.LABORATORY_REPORT: (
                "ResponseParsingError"
            ),
            document_types.MedicalDocumentType.PRESCRIPTION: "ValidationError",
        },
    )
    usage_by_type = {
        s["document_type"]: s["error"]
        for s in result.metadata.token_usage["standardization"]
    }
    self.assertEqual(usage_by_type, lat_by_type)

    combined_logs = "\n".join(log_watcher.output)
    self.assertNotIn("RAW_LLM_PATIENT_TEXT", combined_logs)
    self.assertNotIn("SENSITIVE_PATIENT_PHI", combined_logs)
    self.assertIn("FAILED (ResponseParsingError) (Latency:", combined_logs)
    self.assertIn("FAILED (ValidationError) (Latency:", combined_logs)
    self.assertNotIn("  (Latency:", combined_logs)

  @mock.patch.object(
      pdf_util,
      "convert_pdf_pages_to_png_images",
      autospec=True,
  )
  def test_standardize_reraises_permanent_llm_client_error_when_not_fail_fast(
      self, mock_convert
  ):
    mock_convert.return_value = [b"page1"]
    seg_lab = standardized_composite_medical_document.DocumentSegment(
        reasoning="Lab report",
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
        start_page=1,
        end_page=1,
    )
    composite_doc = standardized_composite_medical_document.CompositeDocument(
        segments=[seg_lab]
    )
    self.mock_classifier.classify.return_value = composite_doc
    self.mock_classifier.process_handwritten_medical_pages.return_value = (
        composite_doc
    )
    self.mock_standardizer.standardize.side_effect = llm_client.PermanentError(
        "GenAI API request failed: 401 UNAUTHENTICATED"
    )

    standardizer = (
        composite_document_standardizer.CompositeDocumentStandardizer(
            classifier=self.mock_classifier,
            standardizers=self.standardizers,
            config=composite_document_standardizer.CompositeStandardizerConfig(
                max_workers=1,
                fail_on_segment_error=False,
            ),
        )
    )
    with self.assertRaises(llm_client.PermanentError):
      standardizer.standardize(b"fake_pdf_content")


if __name__ == "__main__":
  absltest.main()
