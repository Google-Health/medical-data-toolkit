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
"""Schema factory for ABDM documents."""

import dataclasses
import json
from typing import Any

import immutabledict
import pydantic

from src.document_to_fhir.common import llm_client
from src.document_to_fhir.common.schema import document_types
from src.document_to_fhir.common.schema.abdm import abdm_medical_documents
from src.document_to_fhir.core.extraction import medical_extractor
from src.document_to_fhir.core.extraction.extractors import immunization_extractor
from src.document_to_fhir.core.extraction.extractors import lab_report_extractor
from src.document_to_fhir.core.extraction.extractors import prescription_extractor
from src.document_to_fhir.core.extraction.extractors import radiology_report_extractor
from src.document_to_fhir.core.fhir.abdm import abdm_immunization_fhir_generator
from src.document_to_fhir.core.fhir.abdm import abdm_lab_report_fhir_generator
from src.document_to_fhir.core.fhir.abdm import abdm_prescription_fhir_generator
from src.document_to_fhir.core.fhir.abdm import abdm_radiology_report_fhir_generator


@dataclasses.dataclass(frozen=True)
class AbdmDocumentConfig:
  """Typed component configuration for an ABDM medical document type.

  Attributes:
    document_type: The canonical `MedicalDocumentType` enum value.
    extractor_class: The `MedicalExtractor` subclass for this document type.
    schema: The Pydantic `BaseModel` schema class for structured extraction.
    fhir_generator_class: The `IFhirGenerator` subclass that converts the
      extracted schema into an ABDM FHIR R4 Bundle.
  """

  document_type: document_types.MedicalDocumentType
  extractor_class: type[Any]
  schema: type[pydantic.BaseModel]
  fhir_generator_class: type[Any]

  def get_json_schema(self, indent: int = 2) -> str:
    """Returns the JSON schema string for `self.schema`."""
    return json.dumps(self.schema.model_json_schema(), indent=indent)

  def instantiate_fhir_generator(self) -> Any:
    """Instantiates and returns the FHIR generator for this document type."""
    return self.fhir_generator_class()

  def instantiate_extractor(
      self,
      client: llm_client.LLMClient,
      *,
      prompt: str | None = None,
  ) -> medical_extractor.MedicalExtractor:
    """Instantiates and returns the extractor for this document type.

    Args:
      client: LLM client passed to the document extractor.
      prompt: Optional extraction prompt override. Pass `None` to fall back to
        the extractor's default prompt.

    Returns:
      An initialized `MedicalExtractor` configured with `self.schema`.
    """
    return self.extractor_class(
        client=client,
        schema=self.schema,
        prompt=prompt,
    )


ABDM_DOCUMENT_TYPE_MAPPING: immutabledict.immutabledict[
    document_types.MedicalDocumentType, AbdmDocumentConfig
] = immutabledict.immutabledict({
    document_types.MedicalDocumentType.LABORATORY_REPORT: AbdmDocumentConfig(
        document_type=document_types.MedicalDocumentType.LABORATORY_REPORT,
        extractor_class=lab_report_extractor.LabReportExtractor,
        schema=abdm_medical_documents.AbdmLabReport,
        fhir_generator_class=(
            abdm_lab_report_fhir_generator.AbdmLabReportFhirGenerator
        ),
    ),
    document_types.MedicalDocumentType.RADIOLOGY_REPORT: AbdmDocumentConfig(
        document_type=document_types.MedicalDocumentType.RADIOLOGY_REPORT,
        extractor_class=radiology_report_extractor.RadiologyReportExtractor,
        schema=abdm_medical_documents.AbdmRadiologyReport,
        fhir_generator_class=(
            abdm_radiology_report_fhir_generator.AbdmRadiologyReportFhirGenerator
        ),
    ),
    document_types.MedicalDocumentType.PRESCRIPTION: AbdmDocumentConfig(
        document_type=document_types.MedicalDocumentType.PRESCRIPTION,
        extractor_class=prescription_extractor.PrescriptionExtractor,
        schema=abdm_medical_documents.AbdmPrescription,
        fhir_generator_class=(
            abdm_prescription_fhir_generator.AbdmPrescriptionFhirGenerator
        ),
    ),
    document_types.MedicalDocumentType.IMMUNIZATION: AbdmDocumentConfig(
        document_type=document_types.MedicalDocumentType.IMMUNIZATION,
        extractor_class=immunization_extractor.ImmunizationExtractor,
        schema=abdm_medical_documents.AbdmImmunizationRecord,
        fhir_generator_class=(
            abdm_immunization_fhir_generator.AbdmImmunizationFhirGenerator
        ),
    ),
})


def get_abdm_document_config(
    document_type: document_types.MedicalDocumentType | str,
) -> AbdmDocumentConfig:
  """Returns the full component mapping (extractor, schema, generator) for a given document type.

  Args:
    document_type: The document type enum or string.

  Returns:
    An `AbdmDocumentConfig` containing the extractor class, schema, and
    generator class for the given document type.

  Raises:
    ValueError: If the document type is not supported or mapped in code.
  """
  try:
    doc_type = document_types.MedicalDocumentType(document_type)
  except ValueError as exc:
    raise ValueError(
        f'Document type {document_type} is not supported or mapped in code.'
    ) from exc
  if doc_type not in ABDM_DOCUMENT_TYPE_MAPPING:
    raise ValueError(
        f'Document type {document_type} is not supported or mapped in code.'
    )
  return ABDM_DOCUMENT_TYPE_MAPPING[doc_type]
