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
"""Standardizer for composite medical documents (pdfs)."""

import base64
from collections.abc import Mapping
import concurrent.futures
import dataclasses
import json
import logging
import time
from typing import Any

from src.document_to_fhir.common import file_util
from src.document_to_fhir.common import llm_client
from src.document_to_fhir.common import pdf_util
from src.document_to_fhir.common.schema import document_types
from src.document_to_fhir.common.schema import standardized_composite_medical_document
from src.document_to_fhir.core.classification import classifier as classifier_lib
from src.document_to_fhir.core.fhir import fhir_utils
from src.document_to_fhir.core.fhir.abdm import abdm_bundle_enricher
from src.document_to_fhir.core.orchestrator import medical_document_standardizer


token_usage_var = llm_client.token_usage_var


# Standard DPI for PDF to Image conversion
TARGET_PDF_TO_IMAGE_DPI = 300
_DEFAULT_MAX_WORKERS = 3
_MS_PER_SECOND = 1000
_UNSET: Any = object()
_RECOVERABLE_SEGMENT_ERRORS: tuple[type[Exception], ...] = (
    llm_client.TransientError,
    llm_client.ResponseParsingError,
    ValueError,
    RuntimeError,
    OSError,
)


def _format_segment_error_id(exc: Exception) -> str:
  """Returns a safe, message-free error identifier for outputs and telemetry."""
  exc_name = type(exc).__name__
  if exc.__cause__ is not None:
    return f"{exc_name}({type(exc.__cause__).__name__})"
  return exc_name


def _log_segment_failure(
    segment: standardized_composite_medical_document.DocumentSegment,
    exc: Exception,
) -> None:
  """Logs a structured error message when segment standardization fails."""
  logging.error(
      "Segment standardization FAILED | Type: %s | Pages: %d-%d | Error: %s",
      segment.document_type,
      segment.start_page,
      segment.end_page,
      _format_segment_error_id(exc),
  )


@dataclasses.dataclass(frozen=True, slots=True)
class CompositeStandardizerConfig:
  """Immutable settings for `CompositeDocumentStandardizer`.

  Attributes:
    document_standardization_policy: Policy governing unsupported segments.
    attach_document_to_bundle: Whether to attach page binaries to FHIR bundles.
    return_metadata: Whether to attach timing and token metadata to output.
    log_metrics: Whether to emit structured metric log messages.
    pdf_to_image_dpi: Target DPI for rendering PDF pages to PNG images.
    max_pdf_pages: Optional upper bound on PDF page count; `None` allows any
      page count.
    pdf_conversion_workers: Optional maximum parallel worker threads for PDF
      page conversion; `None` uses `pdf_util`'s default (`8`), and `1` converts
      pages sequentially without a thread pool.
    max_workers: Maximum parallel worker threads for segment standardization
      (`1` runs sequentially without a thread pool).
    fail_on_segment_error: If `True`, re-raises segment standardization
      exceptions; if `False`, logs recoverable transient LLM client, parsing,
      runtime, or I/O errors (`llm_client.TransientError`,
      `llm_client.ResponseParsingError`, `ValueError`, `RuntimeError`,
      `OSError`) and records a failed segment stub with `error` set plus segment
      latency and token usage (permanent LLM errors such as
      `llm_client.PermanentError` and other unrecovered exceptions are still
      logged and re-raised).
  """

  document_standardization_policy: (
      document_types.DocumentStandardizationPolicy
  ) = document_types.DocumentStandardizationPolicy.ACCEPT_ALL
  attach_document_to_bundle: bool = False
  return_metadata: bool = False
  log_metrics: bool = True
  pdf_to_image_dpi: int = TARGET_PDF_TO_IMAGE_DPI
  max_pdf_pages: int | None = None
  pdf_conversion_workers: int | None = None
  max_workers: int = _DEFAULT_MAX_WORKERS
  fail_on_segment_error: bool = True

  def __post_init__(self) -> None:
    if self.pdf_to_image_dpi <= 0:
      raise ValueError("pdf_to_image_dpi must be a positive integer.")
    if self.max_pdf_pages is not None and self.max_pdf_pages <= 0:
      raise ValueError("max_pdf_pages must be a positive integer.")
    if (
        self.pdf_conversion_workers is not None
        and self.pdf_conversion_workers < 1
    ):
      raise ValueError("pdf_conversion_workers must be a positive integer.")
    if self.max_workers < 1:
      raise ValueError("max_workers must be a positive integer.")


class CompositeDocumentStandardizer:
  """High-level orchestrator for composite medical documents (pdfs).

  Attributes:
    classifier: Classifier used to segment pages by medical document type.
    document_standardizers: Mapping of document types to per-segment
      standardizers.
    config: Immutable `CompositeStandardizerConfig` controlling policies, PDF
      rendering, concurrency, error handling, and observability.
  """

  def __init__(
      self,
      classifier: classifier_lib.DocumentClassifierBase,
      standardizers: Mapping[
          document_types.MedicalDocumentType,
          medical_document_standardizer.MedicalDocumentStandardizer,
      ],
      # For backward compatibility; prefer passing config=.
      document_standardization_policy: Any = _UNSET,
      attach_document_to_bundle: Any = _UNSET,
      return_metadata: Any = _UNSET,
      log_metrics: Any = _UNSET,
      *,
      config: CompositeStandardizerConfig | None = None,
  ):
    """Initializes the instance.

    Args:
      classifier: Classifier used to segment composite documents.
      standardizers: Per-document-type standardizers invoked for each segment.
      document_standardization_policy: Legacy shortcut for
        `CompositeStandardizerConfig.document_standardization_policy`.
      attach_document_to_bundle: Legacy shortcut for
        `CompositeStandardizerConfig.attach_document_to_bundle`.
      return_metadata: Legacy shortcut for
        `CompositeStandardizerConfig.return_metadata`.
      log_metrics: Legacy shortcut for
        `CompositeStandardizerConfig.log_metrics`.
      config: Optional `CompositeStandardizerConfig`. Cannot be combined with
        the legacy scalar keyword arguments above.

    Raises:
      ValueError: If both `config` and any legacy setting argument are passed.
    """
    legacy_overrides = {
        "document_standardization_policy": document_standardization_policy,
        "attach_document_to_bundle": attach_document_to_bundle,
        "return_metadata": return_metadata,
        "log_metrics": log_metrics,
    }
    provided_legacy = {
        key: value
        for key, value in legacy_overrides.items()
        if value is not _UNSET
    }
    if config is not None and provided_legacy:
      conflict_keys = ", ".join(sorted(provided_legacy))
      raise ValueError(
          "Cannot specify both 'config' and legacy setting arguments:"
          f" {conflict_keys}."
      )

    self.classifier = classifier
    self.document_standardizers = standardizers
    self.config = (
        config
        if config is not None
        else CompositeStandardizerConfig(**provided_legacy)
    )

  # For backward compatibility; prefer reading self.config.*.
  @property
  def document_standardization_policy(
      self,
  ) -> document_types.DocumentStandardizationPolicy:
    """Policy governing unsupported segments."""
    return self.config.document_standardization_policy

  @property
  def attach_document_to_bundle(self) -> bool:
    """Whether to attach page binaries to FHIR bundles."""
    return self.config.attach_document_to_bundle

  @property
  def return_metadata(self) -> bool:
    """Whether to attach timing and token metadata to output."""
    return self.config.return_metadata

  @property
  def log_metrics(self) -> bool:
    """Whether to emit structured metric log messages."""
    return self.config.log_metrics

  def _process_segment(self, segment_images, mime_type, segment):
    """Processes a single document segment.

    This method takes a segment identified by the classifier, and standardizes
    the segment using the appropriate document standardizer based on its type.

    Args:
      segment_images: A list of images for the pages of this segment.
      mime_type: The mime type of the images being processed.
      segment: The document segment object containing type and page range.

    Returns:
      A tuple containing:
        - StandardizedMedicalDocumentWithContext or None if skipped.
        - Latency in milliseconds.
        - List of LLMUsage objects.
        - Per-step latencies dict.
        - Exception class name if the segment failed under
          `fail_on_segment_error=False`, or `None` on success.
    """
    start_time = time.perf_counter()
    segment_usages = []
    token = token_usage_var.set(segment_usages)
    try:
      document_type = segment.document_type

      standardizer = self.document_standardizers.get(document_type)

      medical_document, fhir_bundle = None, None
      step_latencies = {}

      if standardizer:
        medical_document, fhir_bundle, step_latencies = (
            standardizer.standardize(segment_images, mime_type=mime_type)
        )
      else:
        logging.warning("No standardizer for %s. Skipping.", document_type)

      # Wrap in our Pydantic segment model
      fhir_str = fhir_utils.serialize_fhir_bundle_to_json_string(fhir_bundle)
      fhir_json = json.loads(fhir_str) if fhir_str is not None else None
      standardized_document = standardized_composite_medical_document.StandardizedMedicalDocumentWithContext(
          document_type=document_type,
          start_page=segment.start_page,
          end_page=segment.end_page,
          medical_document=medical_document,
          fhir_bundle=fhir_json,
      )
      latency_ms = (time.perf_counter() - start_time) * _MS_PER_SECOND
      return (
          standardized_document,
          latency_ms,
          segment_usages,
          step_latencies,
          None,
      )
    except _RECOVERABLE_SEGMENT_ERRORS as exc:
      _log_segment_failure(segment, exc)
      if self.config.fail_on_segment_error:
        raise
      latency_ms = (time.perf_counter() - start_time) * _MS_PER_SECOND
      error_id = _format_segment_error_id(exc)
      failed_document = standardized_composite_medical_document.StandardizedMedicalDocumentWithContext(
          document_type=segment.document_type,
          start_page=segment.start_page,
          end_page=segment.end_page,
          error=error_id,
      )
      return (
          failed_document,
          latency_ms,
          segment_usages,
          {},
          error_id,
      )
    except Exception as exc:
      _log_segment_failure(segment, exc)
      raise
    finally:
      token_usage_var.reset(token)

  def _partition_segments(
      self,
      segments: list[standardized_composite_medical_document.DocumentSegment],
  ) -> tuple[
      list[standardized_composite_medical_document.DocumentSegment],
      list[standardized_composite_medical_document.DocumentSegment],
  ]:
    """Partitions segments into those to process and those to pass through.

    Args:
      segments: A list of DocumentSegment objects to be partitioned.

    Returns:
      A tuple (segments_to_process, segments_to_pass_through).
      If segments_to_process is empty, the document should be discarded.
    """
    unsupported_segments = [
        seg
        for seg in segments
        if seg.document_type not in self.document_standardizers
    ]
    has_unsupported_types = len(unsupported_segments) > 0

    is_only_unsupported_type_non_medical = all(
        seg.document_type
        in (
            document_types.MedicalDocumentType.NON_MEDICAL,
            document_types.MedicalDocumentType.SMART_REPORT,
            document_types.MedicalDocumentType.RADIOLOGY_IMAGE,
        )
        for seg in unsupported_segments
    )

    # Check policy
    if (
        self.document_standardization_policy
        == document_types.DocumentStandardizationPolicy.ALLOW_ONLY_SUPPORTED
        and has_unsupported_types
    ):
      return [], segments

    if (
        self.document_standardization_policy
        == document_types.DocumentStandardizationPolicy.ALLOW_UNSUPPORTED_NON_MEDICAL
        and not is_only_unsupported_type_non_medical
    ):
      return [], segments

    # Proceeding
    segments_to_process = [
        seg
        for seg in segments
        if seg.document_type in self.document_standardizers
    ]
    segments_to_pass_through = [
        seg
        for seg in segments
        if seg.document_type not in self.document_standardizers
    ]

    return segments_to_process, segments_to_pass_through

  def _log_pipeline_metrics(
      self,
      total_pages: int,
      latencies: dict[str, Any],
      token_usages: dict[str, Any],
      composite_doc: (
          standardized_composite_medical_document.CompositeDocument | None
      ) = None,
  ):
    """Logs detailed pipeline metrics including latencies and token usages."""
    classify_calls = token_usages.get("classification", [])
    classify_lats = latencies.get("classification_calls", [])
    classify_calls_log_parts = []
    for i, u in enumerate(classify_calls):
      lat_str = (
          f" | Latency: {classify_lats[i]:.2f}ms"
          if i < len(classify_lats)
          else ""
      )
      classify_calls_log_parts.append(
          f"  - Call {i+1}: [Prompt Tokens: {u['prompt_tokens']}, Completion"
          f" Tokens: {u['completion_tokens']}, Total Tokens:"
          f" {u['total_tokens']}]"
          f"{lat_str}"
      )

    segments_log_parts = []
    if composite_doc and composite_doc.segments:
      segments_log_parts.append("  Segments:")
      for i, seg in enumerate(composite_doc.segments):
        segments_log_parts.append(
            f"    - Segment {i+1}: {seg.document_type} (Pages:"
            f" {seg.start_page}-{seg.end_page})"
        )
    segments_str = "\n".join(segments_log_parts)

    classify_log = "\n".join(classify_calls_log_parts)
    if segments_str:
      classify_log += f"\n{segments_str}"

    standardize_calls_log_parts = []
    standardize_token_usages = token_usages.get("standardization", [])
    for seg in standardize_token_usages:
      calls_str_list = []
      for i, c in enumerate(seg["calls"]):
        calls_str_list.append(
            f"Call {i+1}: [Prompt Tokens: {c['prompt_tokens']}, Completion"
            f" Tokens: {c['completion_tokens']}, Total Tokens:"
            f" {c['total_tokens']}]"
        )
      calls_str = ", ".join(calls_str_list)
      seg_latency = seg.get("latency_ms", 0.0)
      seg_error = seg.get("error")

      step_lats = seg.get("step_latencies", {})
      step_lats_str = ""
      if step_lats:
        step_lats_str = (
            f"\n      - Extraction: {step_lats.get('extraction', 0.0):.2f}ms\n "
            "     - Terminology Mapping:"
            f" {step_lats.get('terminology_mapping', 0.0):.2f}ms\n      - FHIR"
            f" Generation: {step_lats.get('fhir_generation', 0.0):.2f}ms"
        )

      detail_parts = []
      if seg_error:
        detail_parts.append(f"FAILED ({seg_error})")
      if calls_str:
        detail_parts.append(calls_str)
      detail_prefix = f"{' | '.join(detail_parts)} " if detail_parts else ""
      standardize_calls_log_parts.append(
          f"  - {seg['document_type']} (Pages:"
          f" {seg['start_page']}-{seg['end_page']}): {detail_prefix}(Latency:"
          f" {seg_latency:.2f}ms){step_lats_str}"
      )
    standardize_calls_log = "\n".join(standardize_calls_log_parts)

    preprocess_latency = latencies.get("pre_processing", 0.0)
    log_msg = (
        "MDDAS Pipeline Metrics: "
        f"Pages: {total_pages} | "
        f"Total Latency: {latencies['total']:.2f}ms\n"
        f"--- Pre-processing (Latency: {preprocess_latency:.2f}ms) ---\n"
        "--- Classification (Total Latency:"
        f" {latencies['classification']:.2f}ms) ---\n"
        f"{classify_log}\n"
        "--- Standardization (Total Latency:"
        f" {latencies['standardization']['total']:.2f}ms) ---\n"
        f"{standardize_calls_log}"
    )
    logging.info(log_msg)

  def _record_segment_result(
      self,
      standardized_composite_document: (
          standardized_composite_medical_document.StandardizedCompositeMedicalDocumentWithContext
      ),
      segment_latencies: list[dict[str, Any]],
      segment_token_usages: list[dict[str, Any]],
      standardized_document: (
          standardized_composite_medical_document.StandardizedMedicalDocumentWithContext
          | None
      ),
      segment_latency: float,
      segment_usages: list[llm_client.LLMUsage],
      step_latencies: dict[str, float],
      error_type: str | None = None,
  ) -> None:
    """Records metrics and appends a standardized segment to the composite."""
    if not standardized_document:
      return
    calls_str_list = [
        f"Call {i+1}: [Prompt: {c.prompt_tokens}, Completion:"
        f" {c.completion_tokens}]"
        for i, c in enumerate(segment_usages)
    ]
    calls_str = ", ".join(calls_str_list) if calls_str_list else "N/A"

    step_lats_str = ""
    if step_latencies:
      step_lats_str = (
          " | Steps: [Extraction:"
          f" {step_latencies.get('extraction', 0.0):.2f}ms,"
          " Terminology:"
          f" {step_latencies.get('terminology_mapping', 0.0):.2f}ms,"
          " FHIR Gen:"
          f" {step_latencies.get('fhir_generation', 0.0):.2f}ms]"
      )

    if standardized_document.error is None:
      logging.info(
          (
              "Segment standardization completed | Type: %s | Pages:"
              " %d-%d | Tokens: %s | Total Segment Latency:"
              " %.2fms%s"
          ),
          standardized_document.document_type,
          standardized_document.start_page,
          standardized_document.end_page,
          calls_str,
          segment_latency,
          step_lats_str,
      )

    standardized_composite_document.add_standardized_document(
        standardized_document
    )
    latency_entry: dict[str, Any] = {
        "document_type": standardized_document.document_type,
        "latency_ms": segment_latency,
        "start_page": standardized_document.start_page,
        "end_page": standardized_document.end_page,
    }
    token_entry: dict[str, Any] = {
        "document_type": standardized_document.document_type,
        "start_page": standardized_document.start_page,
        "end_page": standardized_document.end_page,
        "latency_ms": segment_latency,
        "step_latencies": step_latencies,
        "calls": [
            {
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
                "total_tokens": u.total_tokens,
            }
            for u in segment_usages
        ],
    }
    if error_type is not None:
      latency_entry["error"] = error_type
      token_entry["error"] = error_type
    segment_latencies.append(latency_entry)
    segment_token_usages.append(token_entry)

  def _standardize_segments(
      self,
      segments_to_process: list[
          standardized_composite_medical_document.DocumentSegment
      ],
      all_pages_as_images: list[bytes],
      working_mime_type: str,
      standardized_composite_document: (
          standardized_composite_medical_document.StandardizedCompositeMedicalDocumentWithContext
      ),
  ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Standardizes segments sequentially or in parallel based on config."""
    segment_latencies: list[dict[str, Any]] = []
    segment_token_usages: list[dict[str, Any]] = []
    segments_with_images: list[
        tuple[
            standardized_composite_medical_document.DocumentSegment,
            list[bytes],
        ]
    ] = []
    for segment in segments_to_process:
      try:
        segment_images = file_util.fetch_images_by_page_range(
            all_pages_as_images, segment.start_page, segment.end_page
        )
      except ValueError as e:
        logging.warning("Skipping %s: %s", segment.document_type, e)
        continue
      segments_with_images.append((segment, segment_images))

    if not segments_with_images:
      return segment_latencies, segment_token_usages

    if self.config.max_workers == 1:
      for segment, segment_images in segments_with_images:
        (
            standardized_document,
            segment_latency,
            segment_usages,
            step_latencies,
            error_type,
        ) = self._process_segment(segment_images, working_mime_type, segment)
        self._record_segment_result(
            standardized_composite_document,
            segment_latencies,
            segment_token_usages,
            standardized_document,
            segment_latency,
            segment_usages,
            step_latencies,
            error_type=error_type,
        )
    else:
      with concurrent.futures.ThreadPoolExecutor(
          max_workers=min(self.config.max_workers, len(segments_with_images))
      ) as executor:
        futures = [
            executor.submit(
                self._process_segment,
                segment_images,
                working_mime_type,
                segment,
            )
            for segment, segment_images in segments_with_images
        ]

        for future in concurrent.futures.as_completed(futures):
          (
              standardized_document,
              segment_latency,
              segment_usages,
              step_latencies,
              error_type,
          ) = future.result()
          self._record_segment_result(
              standardized_composite_document,
              segment_latencies,
              segment_token_usages,
              standardized_document,
              segment_latency,
              segment_usages,
              step_latencies,
              error_type=error_type,
          )

    return segment_latencies, segment_token_usages

  def standardize(
      self,
      data: bytes,
      mime_type: str = "application/pdf",
  ) -> (
      standardized_composite_medical_document.StandardizedCompositeMedicalDocumentWithContext
  ):
    """Standardizes a composite medical document from input bytes.

    This method first classifies the document to identify segments of different
    document types. It then standardizes each segment sequentially or in
    parallel according to `self.config.max_workers`.

    Args:
      data: The raw bytes of the document (PDF or image).
      mime_type: The format of the data. Defaults to "application/pdf".

    Returns:
      A StandardizedCompositeMedicalDocumentWithContext containing the
      standardized medical documents for each segment, or an empty composite
      document if classification fails.
    """
    start_total = time.perf_counter()
    latencies = {}
    token_usages = {}
    composite_doc = None

    if mime_type not in ("application/pdf", "image/png", "image/jpeg"):
      raise ValueError(
          f"Unsupported mime_type: {mime_type}. Supported formats are:"
          " 'application/pdf', 'image/png', 'image/jpeg'."
      )

    # 1. Input Pre-processing
    start_preprocess = time.perf_counter()
    if mime_type == "application/pdf":
      all_pages_as_images = pdf_util.convert_pdf_pages_to_png_images(
          data,
          self.config.pdf_to_image_dpi,
          max_workers=self.config.pdf_conversion_workers,
          max_pages=self.config.max_pdf_pages,
      )
      working_mime_type = "image/png"
    else:
      # Assume single image content
      all_pages_as_images = [data]
      working_mime_type = mime_type

    total_pages = len(all_pages_as_images)
    latencies["pre_processing"] = (
        time.perf_counter() - start_preprocess
    ) * _MS_PER_SECOND

    logging.info(
        "Input pre-processing completed | Pages: %d | Latency: %.2fms",
        total_pages,
        latencies["pre_processing"],
    )

    # 2. Classification
    start_classify = time.perf_counter()
    usages_classify = []
    classify_latencies = []
    token = token_usage_var.set(usages_classify)
    token_lats = classifier_lib.classification_latencies_var.set(
        classify_latencies
    )
    try:
      composite_doc = self.classifier.classify(
          all_pages_as_images, temperature=0, mime_type=working_mime_type
      )
      composite_doc = self.classifier.process_handwritten_medical_pages(
          composite_doc
      )
    finally:
      token_usage_var.reset(token)
      classifier_lib.classification_latencies_var.reset(token_lats)
      latencies["classification_calls"] = classify_latencies

    latencies["classification"] = (
        time.perf_counter() - start_classify
    ) * _MS_PER_SECOND

    token_usages["classification"] = [
        {
            "prompt_tokens": u.prompt_tokens,
            "completion_tokens": u.completion_tokens,
            "total_tokens": u.total_tokens,
        }
        for u in usages_classify
    ]

    classify_tokens_str = "N/A"
    if token_usages["classification"]:
      total_prompt = sum(
          u["prompt_tokens"] for u in token_usages["classification"]
      )
      total_completion = sum(
          u["completion_tokens"] for u in token_usages["classification"]
      )
      classify_tokens_str = (
          f"[Prompt: {total_prompt}, Completion: {total_completion}]"
      )

    segments_details = []
    for i, seg in enumerate(composite_doc.segments):
      segments_details.append(
          f"  - Segment {i+1}: {seg.document_type} (Pages:"
          f" {seg.start_page}-{seg.end_page})"
      )
    segments_str = (
        "\n".join(segments_details)
        if segments_details
        else "  - No segments identified"
    )

    logging.info(
        (
            "Document classification completed | Segments: %d | Tokens: %s |"
            " Latency: %.2fms\n%s"
        ),
        len(composite_doc.segments),
        classify_tokens_str,
        latencies["classification"],
        segments_str,
    )

    segments_to_process, segments_to_pass_through = self._partition_segments(
        composite_doc.segments
    )

    # Create a standardized composite document with pass through segments
    standardized_composite_document = (
        standardized_composite_medical_document.StandardizedCompositeMedicalDocumentWithContext()
    )
    for segment in segments_to_pass_through:
      standardized_composite_document.add_standardized_document(
          standardized_composite_medical_document.StandardizedMedicalDocumentWithContext(
              document_type=segment.document_type,
              start_page=segment.start_page,
              end_page=segment.end_page,
          )
      )

    if not segments_to_process:
      logging.warning(
          "Unsupported types violate policy. Discarding document. "
          "Passing through segments: %s",
          segments_to_pass_through,
      )
      latencies["total"] = (time.perf_counter() - start_total) * _MS_PER_SECOND
      if self.return_metadata:
        standardized_composite_document.metadata = (
            standardized_composite_medical_document.PipelineMetadata(
                latency_ms=latencies,
                token_usage=token_usages,
            )
        )
      return standardized_composite_document

    # 3. Segment Standardization
    start_standardize = time.perf_counter()
    segment_latencies, segment_token_usages = self._standardize_segments(
        segments_to_process,
        all_pages_as_images,
        working_mime_type,
        standardized_composite_document,
    )

    latencies["standardization"] = {
        "total": (time.perf_counter() - start_standardize) * _MS_PER_SECOND,
        "segments": segment_latencies,
    }

    token_usages["standardization"] = segment_token_usages

    standardized_composite_document.sort_documents_by_page_number()

    # Attach original file base64 encoded to the first available fhir_bundle
    if self.attach_document_to_bundle:
      encoded_data = base64.b64encode(data).decode("utf-8")

      for doc in standardized_composite_document.standardized_medical_documents:
        if doc.document_type in (
            document_types.MedicalDocumentType.LABORATORY_REPORT,
            document_types.MedicalDocumentType.RADIOLOGY_REPORT,
            document_types.MedicalDocumentType.PRESCRIPTION,
            document_types.MedicalDocumentType.IMMUNIZATION,
        ):
          if doc.fhir_bundle:
            updated_bundle, modified = (
                abdm_bundle_enricher.add_document_reference_to_bundle(
                    doc.fhir_bundle, encoded_data, mime_type
                )
            )
            if modified:
              doc.fhir_bundle = updated_bundle
              break

    # Calculate total latency
    latencies["total"] = (time.perf_counter() - start_total) * _MS_PER_SECOND

    if self.return_metadata:
      standardized_composite_document.metadata = (
          standardized_composite_medical_document.PipelineMetadata(
              latency_ms=latencies,
              token_usage=token_usages,
          )
      )

    # Log metrics for production visibility if enabled
    if self.log_metrics:
      self._log_pipeline_metrics(
          total_pages, latencies, token_usages, composite_doc
      )

    return standardized_composite_document
