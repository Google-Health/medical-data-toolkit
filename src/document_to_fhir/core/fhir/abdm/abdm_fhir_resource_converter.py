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
"""Converts internal medical document models to ABDM FHIR resources."""

from collections.abc import Sequence
import datetime
import decimal
import logging
import re

import immutabledict

from google.fhir.r4.proto.core import codes_pb2
from google.fhir.r4.proto.core import datatypes_pb2
from google.fhir.r4.proto.core import valuesets_pb2
from google.fhir.r4.proto.core.resources import diagnostic_report_pb2
from google.fhir.r4.proto.core.resources import document_reference_pb2
from google.fhir.r4.proto.core.resources import encounter_pb2
from google.fhir.r4.proto.core.resources import immunization_pb2
from google.fhir.r4.proto.core.resources import medication_request_pb2
from google.fhir.r4.proto.core.resources import observation_pb2
from google.fhir.r4.proto.core.resources import organization_pb2
from google.fhir.r4.proto.core.resources import patient_pb2
from google.fhir.r4.proto.core.resources import practitioner_pb2
from src.document_to_fhir.common.schema import resources
from src.document_to_fhir.common.schema.abdm import abdm_resources
from src.document_to_fhir.core.fhir import fhir_utils
from src.document_to_fhir.core.medical_coding.loinc.radiology import mappings

_LOINC_SYSTEM = "http://loinc.org"
_V2_0074_SYSTEM = "http://terminology.hl7.org/CodeSystem/v2-0074"
# LOINC codes used to structure imaging reports.
_DIAGNOSTIC_IMAGING_STUDY_LOINC = ("18748-4", "Diagnostic imaging study")
_FINDINGS_LOINC = ("18782-3", "Radiology Study observation (narrative)")
_IMPRESSION_LOINC = (
    "19005-8",
    "Radiology Imaging study [Impression] (narrative)",
)
# HL7 v2-0074 diagnostic service sections for RSNA modality types. Modalities
# without an exact v2-0074 concept (e.g. MG, PT, RF) are emitted as text only.
_V2_0074_BY_MODALITY = immutabledict.immutabledict({
    "CT": ("CT", "CAT Scan"),
    "XR": ("RX", "Radiograph"),
    "US": ("RUS", "Radiology Ultrasound"),
    "MR": ("NMR", "Nuclear Magnetic Resonance"),
    "NM": ("NMS", "Nuclear Medicine Scan"),
})
_MODALITY_PATTERNS = tuple(
    (re.compile(pattern), normalized)
    for pattern, normalized in mappings.MODALITY_PATTERNS.items()
)


def _normalize_fhir_decimal(val_str: str) -> str | None:
  try:
    d = decimal.Decimal(val_str)
    if d.is_finite():
      return str(d)
  except (decimal.InvalidOperation, ValueError):
    pass
  return None


def _add_identifier(
    resource_fhir, system: str, value: str, code: str, display: str
):
  """Adds an identifier to a FHIR resource."""
  resource_fhir.identifier.add(
      system=datatypes_pb2.Uri(value=system),
      value=datatypes_pb2.String(value=value),
      type=datatypes_pb2.CodeableConcept(
          coding=[
              datatypes_pb2.Coding(
                  system=datatypes_pb2.Uri(
                      value="http://terminology.hl7.org/CodeSystem/v2-0203"
                  ),
                  code=datatypes_pb2.Code(value=code),
                  display=datatypes_pb2.String(value=display),
              )
          ]
      ),
  )


def create_patient(
    patient: resources.Patient,
    patient_id: str,
    identifier_system_uri: str = "http://hospital.smarthealthit.org",
) -> patient_pb2.Patient:
  """Creates a FHIR Patient resource."""
  if not patient:
    raise ValueError("Patient cannot be None")
  patient_fhir = patient_pb2.Patient(
      id=datatypes_pb2.Id(value=patient_id),
      meta=datatypes_pb2.Meta(
          profile=[
              datatypes_pb2.Canonical(
                  value="https://nrces.in/ndhm/fhir/r4/StructureDefinition/Patient"
              )
          ]
      ),
  )
  if patient.identifiers and patient.identifiers.mr:
    _add_identifier(
        patient_fhir,
        identifier_system_uri,
        patient.identifiers.mr,
        "MR",
        "Medical Record Number",
    )
  else:
    _add_identifier(
        patient_fhir,
        identifier_system_uri,
        "0",
        "MR",
        "Medical Record Number",
    )
  if patient.name:
    patient_fhir.name.append(fhir_utils.parse_name(patient.name))
  if patient.dob:
    patient_fhir.birth_date.CopyFrom(fhir_utils.to_fhir_date(patient.dob))
  patient_fhir.gender.value = fhir_utils.to_fhir_administrative_gender(
      patient.gender
  )
  return patient_fhir


def create_practitioner(
    practitioner: resources.Practitioner[
        abdm_resources.AbdmPractitionerIdentifiers
    ],
    practitioner_id: str,
    identifier_system_uri: str = "http://hospital.smarthealthit.org",
) -> practitioner_pb2.Practitioner:
  """Creates a FHIR Practitioner resource."""
  if not practitioner:
    raise ValueError("Practitioner cannot be None")
  practitioner_fhir = practitioner_pb2.Practitioner(
      id=datatypes_pb2.Id(value=practitioner_id),
      meta=datatypes_pb2.Meta(
          profile=[
              datatypes_pb2.Canonical(
                  value="https://nrces.in/ndhm/fhir/r4/StructureDefinition/Practitioner"
              )
          ]
      ),
  )
  identifiers = practitioner.identifiers
  if identifiers and identifiers.md:
    _add_identifier(
        practitioner_fhir,
        "https://doctor.ndhm.gov.in",
        identifiers.md,
        "MD",
        "Medical License number",
    )
  else:
    _add_identifier(
        practitioner_fhir,
        "https://doctor.ndhm.gov.in",
        "0",
        "MD",
        "Medical License number",
    )
  if practitioner.name:
    practitioner_fhir.name.append(fhir_utils.parse_name(practitioner.name))
  return practitioner_fhir


def create_organization(
    organization: resources.Organization[
        abdm_resources.AbdmOrganizationIdentifiers
    ],
    organization_id: str,
) -> organization_pb2.Organization:
  """Creates a FHIR Organization resource."""
  if not organization:
    raise ValueError("Organization cannot be None")
  org_fhir = organization_pb2.Organization(
      id=datatypes_pb2.Id(value=organization_id),
      meta=datatypes_pb2.Meta(
          profile=[
              datatypes_pb2.Canonical(
                  value="https://nrces.in/ndhm/fhir/r4/StructureDefinition/Organization"
              )
          ]
      ),
  )
  if organization.name:
    org_fhir.name.value = organization.name

  identifiers = organization.identifiers
  if identifiers and identifiers.prn:
    _add_identifier(
        org_fhir,
        "https://facility.ndhm.gov.in",
        identifiers.prn,
        "PRN",
        "Provider number",
    )
  else:
    _add_identifier(
        org_fhir,
        "https://facility.ndhm.gov.in",
        "0",
        "PRN",
        "Provider number",
    )

  if organization.address:
    org_fhir.address.add().CopyFrom(
        fhir_utils.to_fhir_address(organization.address)
    )

  if organization.contact:
    for telecom in fhir_utils.to_fhir_telecom(organization.contact):
      org_fhir.telecom.add().CopyFrom(telecom)
  return org_fhir


def create_encounter(
    encounter_id: str,
    patient_uri_ref: str,
    period_start_dt: datatypes_pb2.DateTime | None,
    practitioner_uri_ref: str | None = None,
    organization_uri_ref: str | None = None,
) -> encounter_pb2.Encounter:
  """Creates a FHIR Encounter resource."""
  encounter = encounter_pb2.Encounter(
      id=datatypes_pb2.Id(value=encounter_id),
      meta=datatypes_pb2.Meta(
          profile=[
              datatypes_pb2.Canonical(
                  value="https://nrces.in/ndhm/fhir/r4/StructureDefinition/Encounter"
              )
          ]
      ),
      status=encounter_pb2.Encounter.StatusCode(
          value=codes_pb2.EncounterStatusCode.FINISHED
      ),
      class_value=datatypes_pb2.Coding(
          system=datatypes_pb2.Uri(
              value="http://terminology.hl7.org/CodeSystem/v3-ActCode"
          ),
          code=datatypes_pb2.Code(value="AMB"),
          display=datatypes_pb2.String(value="ambulatory"),
      ),
      period=datatypes_pb2.Period(),
  )
  if period_start_dt:
    encounter.period.start.CopyFrom(period_start_dt)
  encounter.subject.uri.value = patient_uri_ref
  if practitioner_uri_ref:
    participant = encounter.participant.add()
    participant.individual.uri.value = practitioner_uri_ref
    participant.type.add(
        coding=[
            datatypes_pb2.Coding(
                system=datatypes_pb2.Uri(
                    value="http://terminology.hl7.org/CodeSystem/v3-ParticipationType"
                ),
                code=datatypes_pb2.Code(value="PPRF"),
                display=datatypes_pb2.String(value="primary performer"),
            )
        ]
    )
  if organization_uri_ref:
    encounter.service_provider.uri.value = organization_uri_ref
  return encounter


def create_lab_observation(
    lab_test: resources.LabTest,
    observation_id: str,
    patient_uri_ref: str,
    specimen_ref: str | None,
    effective_dt: datatypes_pb2.DateTime | None,
    organization_ref: str | None = None,
) -> observation_pb2.Observation:
  """Creates a FHIR Observation resource."""
  if not lab_test:
    raise ValueError("LabTest cannot be None")
  specimen_reference = None
  if specimen_ref:
    specimen_reference = datatypes_pb2.Reference()
    specimen_reference.uri.value = specimen_ref

  obs = observation_pb2.Observation(
      id=datatypes_pb2.Id(value=observation_id),
      meta=datatypes_pb2.Meta(
          profile=[
              datatypes_pb2.Canonical(
                  value="https://nrces.in/ndhm/fhir/r4/StructureDefinition/Observation"
              )
          ]
      ),
      status=observation_pb2.Observation.StatusCode(
          value=codes_pb2.ObservationStatusCode.FINAL
      ),
      category=[
          datatypes_pb2.CodeableConcept(
              coding=[
                  datatypes_pb2.Coding(
                      system=datatypes_pb2.Uri(
                          value="http://terminology.hl7.org/CodeSystem/observation-category"
                      ),
                      code=datatypes_pb2.Code(value="laboratory"),
                      display=datatypes_pb2.String(value="Laboratory"),
                  )
              ]
          )
      ],
  )
  if effective_dt:
    obs.effective.date_time.CopyFrom(effective_dt)
  if lab_test.loinc_code:
    obs.code.coding.add(
        system=datatypes_pb2.Uri(value="http://loinc.org"),
        code=datatypes_pb2.Code(value=lab_test.loinc_code),
        display=datatypes_pb2.String(
            value=lab_test.loinc_common_name or lab_test.name
        ),
    )
  if lab_test.loinc_common_name:
    obs.code.text.value = lab_test.loinc_common_name
  elif lab_test.name:
    obs.code.text.value = lab_test.name
  obs.subject.uri.value = patient_uri_ref
  if specimen_reference:
    obs.specimen.CopyFrom(specimen_reference)

  if organization_ref:
    obs.performer.add().uri.value = organization_ref

  if lab_test.result is not None and lab_test.result.strip() != "":
    norm_result = _normalize_fhir_decimal(lab_test.result)
    if norm_result is not None:
      obs.value.quantity.value.value = norm_result
      if lab_test.unit:
        obs.value.quantity.unit.value = lab_test.unit
        obs.value.quantity.system.value = "http://unitsofmeasure.org"
        obs.value.quantity.code.value = lab_test.unit
    else:
      obs.value.string_value.value = str(lab_test.result)

  if lab_test.reference_range:
    for ref_range in lab_test.reference_range:
      rr = obs.reference_range.add()
      if ref_range.low:
        norm_low = _normalize_fhir_decimal(ref_range.low)
        if norm_low:
          rr.low.value.value = norm_low
          rr.low.system.value = "http://unitsofmeasure.org"
          if lab_test.unit:
            rr.low.unit.value = lab_test.unit
            rr.low.code.value = lab_test.unit
      if ref_range.high:
        norm_high = _normalize_fhir_decimal(ref_range.high)
        if norm_high:
          rr.high.value.value = norm_high
          rr.high.system.value = "http://unitsofmeasure.org"
          if lab_test.unit:
            rr.high.unit.value = lab_test.unit
            rr.high.code.value = lab_test.unit
      if ref_range.text:
        rr.text.value = ref_range.text

  return obs


def create_panel_observation(
    observation_id: str,
    patient_uri_ref: str,
    effective_dt: datatypes_pb2.DateTime | None,
    panel_name: str,
    panel_loinc_code: str | None,
    member_refs: list[str],
) -> observation_pb2.Observation:
  """Creates a FHIR Observation resource for a panel (Master Observation)."""
  obs = observation_pb2.Observation(
      id=datatypes_pb2.Id(value=observation_id),
      meta=datatypes_pb2.Meta(
          profile=[
              datatypes_pb2.Canonical(
                  value="https://nrces.in/ndhm/fhir/r4/StructureDefinition/Observation"
              )
          ]
      ),
      status=observation_pb2.Observation.StatusCode(
          value=codes_pb2.ObservationStatusCode.FINAL
      ),
      category=[
          datatypes_pb2.CodeableConcept(
              coding=[
                  datatypes_pb2.Coding(
                      system=datatypes_pb2.Uri(
                          value="http://terminology.hl7.org/CodeSystem/observation-category"
                      ),
                      code=datatypes_pb2.Code(value="laboratory"),
                      display=datatypes_pb2.String(value="Laboratory"),
                  )
              ]
          )
      ],
  )
  if effective_dt:
    obs.effective.date_time.CopyFrom(effective_dt)

  if panel_loinc_code:
    obs.code.coding.add(
        system=datatypes_pb2.Uri(value="http://loinc.org"),
        code=datatypes_pb2.Code(value=panel_loinc_code),
        display=datatypes_pb2.String(value=panel_name),
    )
  obs.code.text.value = panel_name

  obs.subject.uri.value = patient_uri_ref

  for member_ref in member_refs:
    obs.has_member.add().uri.value = member_ref

  return obs


def create_diagnostic_report(
    report_id: str,
    patient_uri_ref: str,
    practitioner_ref: str | None,
    organization_ref: str | None,
    encounter_uri_ref: str | None,
    observation_refs: list[str],
    specimen_refs: list[str],
    effective_dt: datatypes_pb2.DateTime | None,
    panel_name: str | None = None,
    panel_loinc_code: str | None = None,
    conclusion: str | None = None,
) -> diagnostic_report_pb2.DiagnosticReport:
  """Creates a FHIR DiagnosticReport resource."""
  codeable_concept = datatypes_pb2.CodeableConcept()
  if panel_loinc_code:
    coding = codeable_concept.coding.add(
        system=datatypes_pb2.Uri(value="http://loinc.org"),
        code=datatypes_pb2.Code(value=panel_loinc_code),
    )
    if panel_name:
      coding.display.value = panel_name
      codeable_concept.text.value = panel_name
    else:
      codeable_concept.text.value = panel_loinc_code
  elif panel_name:
    codeable_concept.text.value = panel_name
  else:
    codeable_concept.text.value = "Laboratory Report"

  encounter_reference = None
  if encounter_uri_ref:
    encounter_reference = datatypes_pb2.Reference()
    encounter_reference.uri.value = encounter_uri_ref

  issued_precision = datatypes_pb2.Instant.SECOND
  if effective_dt:
    if effective_dt.precision == datatypes_pb2.DateTime.MICROSECOND:
      issued_precision = datatypes_pb2.Instant.MICROSECOND
    elif effective_dt.precision == datatypes_pb2.DateTime.MILLISECOND:
      issued_precision = datatypes_pb2.Instant.MILLISECOND

  report = diagnostic_report_pb2.DiagnosticReport(
      id=datatypes_pb2.Id(value=report_id),
      meta=datatypes_pb2.Meta(
          profile=[
              datatypes_pb2.Canonical(
                  value="https://nrces.in/ndhm/fhir/r4/StructureDefinition/DiagnosticReportLab"
              )
          ]
      ),
      status=diagnostic_report_pb2.DiagnosticReport.StatusCode(
          value=codes_pb2.DiagnosticReportStatusCode.FINAL
      ),
      category=[
          datatypes_pb2.CodeableConcept(
              coding=[
                  datatypes_pb2.Coding(
                      system=datatypes_pb2.Uri(value="http://snomed.info/sct"),
                      code=datatypes_pb2.Code(value="4241000179101"),
                      display=datatypes_pb2.String(value="Laboratory report"),
                  )
              ]
          )
      ],
      code=codeable_concept,
  )
  if effective_dt:
    report.effective.date_time.CopyFrom(effective_dt)
    report.issued.value_us = effective_dt.value_us
    report.issued.timezone = effective_dt.timezone
    report.issued.precision = issued_precision
  report.subject.uri.value = patient_uri_ref
  if encounter_reference:
    report.encounter.CopyFrom(encounter_reference)
  for obs_ref in observation_refs:
    report.result.add().uri.value = obs_ref
  for spec_ref in specimen_refs:
    report.specimen.add().uri.value = spec_ref
  if practitioner_ref:
    report.results_interpreter.add().uri.value = practitioner_ref
    report.performer.add().uri.value = practitioner_ref
  if organization_ref:
    report.performer.add().uri.value = organization_ref

  report.conclusion.value = conclusion or "NA"
  return report


def create_radiology_exam_observation(
    exam: resources.RadiologyExam,
    observation_id: str,
    patient_uri_ref: str,
    effective_dt: datatypes_pb2.DateTime | None,
    practitioner_ref: str | None = None,
    organization_ref: str | None = None,
) -> observation_pb2.Observation:
  """Creates a FHIR Observation for one exam of a radiology report.

  The Observation is identified by the exam's procedure LOINC code and carries
  the exam's findings and impression as separate LOINC-coded components.

  Args:
    exam: The radiology exam (one examined region/procedure).
    observation_id: The logical id of the Observation.
    patient_uri_ref: Reference to the Patient.
    effective_dt: Optional study date/time; if None, `effective` is omitted.
    practitioner_ref: Optional reference to the interpreting practitioner; if
      None, no practitioner performer is added.
    organization_ref: Optional reference to the performing organization; if
      None, no organization performer is added.

  Returns:
    The FHIR Observation.
  """
  if not exam:
    raise ValueError("RadiologyExam cannot be None")

  obs = observation_pb2.Observation(
      id=datatypes_pb2.Id(value=observation_id),
      meta=datatypes_pb2.Meta(
          profile=[
              datatypes_pb2.Canonical(
                  value="https://nrces.in/ndhm/fhir/r4/StructureDefinition/Observation"
              )
          ]
      ),
      status=observation_pb2.Observation.StatusCode(
          value=codes_pb2.ObservationStatusCode.FINAL
      ),
      category=[
          datatypes_pb2.CodeableConcept(
              coding=[
                  datatypes_pb2.Coding(
                      system=datatypes_pb2.Uri(
                          value="http://terminology.hl7.org/CodeSystem/observation-category"
                      ),
                      code=datatypes_pb2.Code(value="imaging"),
                      display=datatypes_pb2.String(value="Imaging"),
                  )
              ]
          )
      ],
  )
  if effective_dt:
    obs.effective.date_time.CopyFrom(effective_dt)

  procedure_loinc_code = (exam.procedure_loinc_code or "").strip()
  procedure_loinc_common_name = (exam.procedure_loinc_common_name or "").strip()
  exam_name = (exam.exam_name or "").strip()
  region_imaged = (exam.region_imaged or "").strip()
  laterality = (exam.laterality or "").strip()
  if laterality.lower() == "unspecified":
    laterality = ""

  if procedure_loinc_code:
    coding = obs.code.coding.add(
        system=datatypes_pb2.Uri(value=_LOINC_SYSTEM),
        code=datatypes_pb2.Code(value=procedure_loinc_code),
    )
    display_name = procedure_loinc_common_name or exam_name
    if display_name:
      coding.display.value = display_name

  text_val = exam_name or region_imaged or procedure_loinc_common_name
  if text_val:
    obs.code.text.value = text_val
  elif not obs.code.coding:
    obs.code.text.value = _DIAGNOSTIC_IMAGING_STUDY_LOINC[1]

  obs.subject.uri.value = patient_uri_ref

  if practitioner_ref:
    obs.performer.add().uri.value = practitioner_ref
  if organization_ref:
    obs.performer.add().uri.value = organization_ref

  if region_imaged or laterality:
    if (
        laterality
        and region_imaged
        and not re.search(
            rf"\b{re.escape(laterality)}\b", region_imaged, re.IGNORECASE
        )
    ):
      obs.body_site.text.value = f"{laterality} {region_imaged}"
    else:
      obs.body_site.text.value = region_imaged or laterality

  for (code, display), raw_text in (
      (_FINDINGS_LOINC, exam.findings),
      (_IMPRESSION_LOINC, exam.conclusion),
  ):
    text = (raw_text or "").strip()
    if text:
      component = obs.component.add()
      component.code.coding.add(
          system=datatypes_pb2.Uri(value=_LOINC_SYSTEM),
          code=datatypes_pb2.Code(value=code),
          display=datatypes_pb2.String(value=display),
      )
      component.value.string_value.value = text

  return obs


def _create_imaging_categories(
    exams: Sequence[resources.RadiologyExam],
) -> list[datatypes_pb2.CodeableConcept]:
  """Returns Radiology plus one DiagnosticReport.category per distinct modality."""
  categories = [
      datatypes_pb2.CodeableConcept(
          coding=[
              datatypes_pb2.Coding(
                  system=datatypes_pb2.Uri(value=_V2_0074_SYSTEM),
                  code=datatypes_pb2.Code(value="RAD"),
                  display=datatypes_pb2.String(value="Radiology"),
              )
          ]
      )
  ]
  seen: set[str] = set()
  for exam in exams:
    modality_type = (exam.modality_type or "").strip()
    modality_subtype = (exam.modality_subtype or "").strip()
    modality_text = " ".join(m for m in (modality_type, modality_subtype) if m)
    if not modality_text:
      continue
    normalized_modality = _normalize_modality(modality_type)
    key = (normalized_modality or modality_text).lower()
    if key in seen:
      continue
    seen.add(key)
    category = datatypes_pb2.CodeableConcept(
        text=datatypes_pb2.String(value=modality_text)
    )
    service_section = _V2_0074_BY_MODALITY.get(normalized_modality)
    if service_section:
      category.coding.add(
          system=datatypes_pb2.Uri(value=_V2_0074_SYSTEM),
          code=datatypes_pb2.Code(value=service_section[0]),
          display=datatypes_pb2.String(value=service_section[1]),
      )
    categories.append(category)
  return categories


def _normalize_modality(modality: str | None) -> str:
  """Normalizes free-text modality (e.g. "X-Ray", "MRI") to RSNA codes."""
  if not modality or not modality.strip():
    return ""
  text = modality.lower()
  for pattern, normalized in _MODALITY_PATTERNS:
    if pattern.search(text):
      return normalized
  return modality.strip().upper()


def _create_imaging_report_code(
    exams: Sequence[resources.RadiologyExam],
) -> datatypes_pb2.CodeableConcept:
  """Returns DiagnosticReport.code for the exams in an imaging report.

  CodeableConcept.coding entries must be equivalent translations of a single
  concept, so different procedure LOINC codes cannot be combined here. A
  single-exam report with a matched procedure LOINC uses that code; an uncoded
  or multi-exam report uses the generic LOINC 18748-4 and the per-exam codes
  are carried on the per-exam Observations referenced from
  DiagnosticReport.result.

  Args:
    exams: The radiology exams in the report.

  Returns:
    The DiagnosticReport.code CodeableConcept.
  """
  codeable_concept = datatypes_pb2.CodeableConcept()
  single_loinc_code = (
      (exams[0].procedure_loinc_code or "").strip() if len(exams) == 1 else ""
  )
  if single_loinc_code:
    exam = exams[0]
    coding = codeable_concept.coding.add(
        system=datatypes_pb2.Uri(value=_LOINC_SYSTEM),
        code=datatypes_pb2.Code(value=single_loinc_code),
    )
    display_name = (exam.procedure_loinc_common_name or "").strip() or (
        exam.exam_name or ""
    ).strip()
    if display_name:
      coding.display.value = display_name
  else:
    codeable_concept.coding.add(
        system=datatypes_pb2.Uri(value=_LOINC_SYSTEM),
        code=datatypes_pb2.Code(value=_DIAGNOSTIC_IMAGING_STUDY_LOINC[0]),
        display=datatypes_pb2.String(value=_DIAGNOSTIC_IMAGING_STUDY_LOINC[1]),
    )
  exam_names = []
  for exam in exams:
    name = (exam.exam_name or "").strip() or (
        exam.procedure_loinc_common_name or ""
    ).strip()
    if name:
      exam_names.append(name)
  if exam_names:
    codeable_concept.text.value = ", ".join(exam_names)
  elif not single_loinc_code:
    codeable_concept.text.value = _DIAGNOSTIC_IMAGING_STUDY_LOINC[1]
  return codeable_concept


def _create_imaging_conclusion(
    exams: Sequence[resources.RadiologyExam],
) -> str:
  """Returns DiagnosticReport.conclusion built from per-exam impressions.

  DiagnosticReport.conclusion is defined as the report's interpretation /
  impression, so each exam contributes its impression. Exams without an
  impression contribute their findings (prefixed "Findings:") so that clinical
  content is not lost for consumers that only read the conclusion. Full
  findings and impressions are always available on the per-exam Observations.

  Args:
    exams: The radiology exams in the report.

  Returns:
    The conclusion text, or "NA" (ABDM requires conclusion 1..1).
  """
  lines = []
  for exam in exams:
    conclusion = (exam.conclusion or "").strip()
    findings = (exam.findings or "").strip()
    if conclusion:
      text = conclusion
    elif findings:
      text = f"Findings: {findings}"
    else:
      continue
    label = (exam.exam_name or "").strip() or (exam.region_imaged or "").strip()
    if len(exams) > 1 and label:
      text = f"{label}: {text}"
    lines.append(text)
  return "\n".join(lines) if lines else "NA"


def create_imaging_diagnostic_report(
    report_id: str,
    patient_uri_ref: str,
    practitioner_ref: str | None,
    organization_ref: str | None,
    encounter_uri_ref: str | None,
    effective_dt: datatypes_pb2.DateTime | None,
    exams: Sequence[resources.RadiologyExam],
    observation_refs: Sequence[str] | None = None,
) -> diagnostic_report_pb2.DiagnosticReport:
  """Creates an ABDM DiagnosticReportImaging for one or more imaging exams.

  FHIR R4/R4B workaround for multi-exam (multi-region) reports:
    - category: Radiology plus one entry per distinct modality.
    - code: the exam's procedure LOINC, or generic 18748-4 when >1 exam or
      uncoded.
    - result: one Observation per exam (procedure LOINC code, body site,
      findings 18782-3 and impression 19005-8 components).
    - conclusion: per-exam impressions (findings when impression is absent).

  TODO(R5): When upgrading to FHIR R5, replace this workaround with:
    - DiagnosticReport.composition -> a report Composition with one section
      per exam (procedure LOINC) and Findings / Impression sub-sections
      whose entries reference the per-exam Observations.
    - DiagnosticReport.supportingInfo -> one Procedure per performed exam.
    - Observation.bodyStructure -> BodyStructure with laterality.
    - DiagnosticReport.conclusion as markdown.

  Args:
    report_id: The logical id of the DiagnosticReport.
    patient_uri_ref: Reference to the Patient.
    practitioner_ref: Optional reference to the interpreting practitioner; if
      None, `results_interpreter` and the practitioner performer are omitted.
    organization_ref: Optional reference to the performing organization; if
      None, no organization performer is added.
    encounter_uri_ref: Optional reference to the Encounter; if None,
      `encounter` is omitted.
    effective_dt: Optional study date/time; if None, `effective` and `issued`
      are omitted.
    exams: The radiology exams in the report.
    observation_refs: Optional references to the per-exam Observations; if
      None, `result` is omitted.

  Returns:
    The FHIR DiagnosticReport.
  """
  encounter_reference = None
  if encounter_uri_ref:
    encounter_reference = datatypes_pb2.Reference()
    encounter_reference.uri.value = encounter_uri_ref

  issued_precision = datatypes_pb2.Instant.SECOND
  if effective_dt:
    if effective_dt.precision == datatypes_pb2.DateTime.MICROSECOND:
      issued_precision = datatypes_pb2.Instant.MICROSECOND
    elif effective_dt.precision == datatypes_pb2.DateTime.MILLISECOND:
      issued_precision = datatypes_pb2.Instant.MILLISECOND

  report = diagnostic_report_pb2.DiagnosticReport(
      id=datatypes_pb2.Id(value=report_id),
      meta=datatypes_pb2.Meta(
          profile=[
              datatypes_pb2.Canonical(
                  value="https://nrces.in/ndhm/fhir/r4/StructureDefinition/DiagnosticReportImaging"
              )
          ]
      ),
      status=diagnostic_report_pb2.DiagnosticReport.StatusCode(
          value=codes_pb2.DiagnosticReportStatusCode.FINAL
      ),
      category=_create_imaging_categories(exams),
      code=_create_imaging_report_code(exams),
  )
  if effective_dt:
    report.effective.date_time.CopyFrom(effective_dt)
    report.issued.value_us = effective_dt.value_us
    report.issued.timezone = effective_dt.timezone
    report.issued.precision = issued_precision
  report.subject.uri.value = patient_uri_ref
  if encounter_reference:
    report.encounter.CopyFrom(encounter_reference)
  if observation_refs:
    for obs_ref in observation_refs:
      report.result.add().uri.value = obs_ref
  if practitioner_ref:
    report.results_interpreter.add().uri.value = practitioner_ref
    report.performer.add().uri.value = practitioner_ref
  if organization_ref:
    report.performer.add().uri.value = organization_ref

  report.conclusion.value = _create_imaging_conclusion(exams)

  for exam in exams:
    conclusion_code = (exam.conclusion_code or "").strip()
    if conclusion_code:
      display_val = (exam.conclusion or "").strip() or "Coded Conclusion"
      report.conclusion_code.add(
          coding=[
              datatypes_pb2.Coding(
                  system=datatypes_pb2.Uri(value="http://snomed.info/sct"),
                  code=datatypes_pb2.Code(value=conclusion_code),
                  display=datatypes_pb2.String(value=display_val),
              )
          ]
      )

  return report


def create_document_reference(
    doc_ref_id: str,
    patient_ref: str,
    mime_type: str,
    encoded_data: str,
    creation_time: datetime.datetime,
    type_code: str = "4241000179101",
    type_display: str = "Laboratory report",
    type_system: str = "http://snomed.info/sct",
) -> document_reference_pb2.DocumentReference:
  """Creates a FHIR DocumentReference resource."""
  doc_ref = document_reference_pb2.DocumentReference(
      id=datatypes_pb2.Id(value=doc_ref_id),
      meta=datatypes_pb2.Meta(
          profile=[
              datatypes_pb2.Canonical(
                  value="https://nrces.in/ndhm/fhir/r4/StructureDefinition/DocumentReference"
              )
          ]
      ),
      status=document_reference_pb2.DocumentReference.StatusCode(
          value=codes_pb2.DocumentReferenceStatusCode.CURRENT
      ),
      doc_status=document_reference_pb2.DocumentReference.DocStatusCode(
          value=codes_pb2.CompositionStatusCode.FINAL
      ),
      type=datatypes_pb2.CodeableConcept(
          coding=[
              datatypes_pb2.Coding(
                  system=datatypes_pb2.Uri(value=type_system),
                  code=datatypes_pb2.Code(value=type_code),
                  display=datatypes_pb2.String(value=type_display),
              )
          ],
          text=datatypes_pb2.String(value=type_display),
      ),
      subject=datatypes_pb2.Reference(
          uri=datatypes_pb2.String(value=patient_ref)
      ),
  )

  content = doc_ref.content.add()
  content.attachment.content_type.value = mime_type
  content.attachment.language.value = "en-IN"
  content.attachment.data.value = encoded_data.encode("utf-8")
  content.attachment.title.value = type_display
  content.attachment.creation.CopyFrom(
      fhir_utils.to_fhir_datetime(creation_time)
  )

  return doc_ref


def create_medication_request(
    medication: resources.Medication | None,
    medication_request_id: str,
    patient_uri_ref: str,
    practitioner_uri_ref: str | None = None,
    authored_on_date: datetime.datetime | None = None,
    encounter_uri_ref: str | None = None,
) -> medication_request_pb2.MedicationRequest:
  """Creates a FHIR MedicationRequest resource from a Medication object."""
  if not medication:
    raise ValueError("Medication cannot be None")
  med_req = medication_request_pb2.MedicationRequest(
      id=datatypes_pb2.Id(value=medication_request_id),
      meta=datatypes_pb2.Meta(
          profile=[
              datatypes_pb2.Canonical(
                  value="https://nrces.in/ndhm/fhir/r4/StructureDefinition/MedicationRequest"
              )
          ]
      ),
      status=medication_request_pb2.MedicationRequest.StatusCode(
          value=codes_pb2.MedicationrequestStatusCode.ACTIVE
      ),
      intent=medication_request_pb2.MedicationRequest.IntentCode(
          value=codes_pb2.MedicationRequestIntentCode.ORDER
      ),
  )
  med_req.subject.uri.value = patient_uri_ref
  if practitioner_uri_ref:
    med_req.requester.uri.value = practitioner_uri_ref
  if authored_on_date:
    med_req.authored_on.CopyFrom(fhir_utils.to_fhir_datetime(authored_on_date))
  elif medication.start_date:
    start_dt = datetime.datetime.combine(
        medication.start_date, datetime.time.min
    ).replace(tzinfo=datetime.timezone.utc)
    med_req.authored_on.CopyFrom(fhir_utils.to_fhir_datetime(start_dt))

  if encounter_uri_ref:
    med_req.encounter.uri.value = encounter_uri_ref

  if medication.medication_code and medication.medication_code_name:
    med_req.medication.codeable_concept.coding.add(
        system=datatypes_pb2.Uri(value="http://snomed.info/sct"),
        code=datatypes_pb2.Code(value=medication.medication_code),
        display=datatypes_pb2.String(value=medication.medication_code_name),
    )
    med_req.medication.codeable_concept.text.value = (
        medication.medication_code_name
    )
  elif medication.name:
    med_req.medication.codeable_concept.text.value = medication.name

  if medication.dosage_instructions:
    instruction = medication.dosage_instructions
    dosage = med_req.dosage_instruction.add()
    dosage_text_parts = []
    if instruction.dose_value is not None and instruction.dose_unit:
      dosage_text_parts.append(
          f"{instruction.dose_value} {instruction.dose_unit}"
      )
    if medication.route:
      dosage_text_parts.append(medication.route)
      dosage.route.text.value = medication.route
    if instruction.frequency is not None:
      if (
          instruction.frequency_period is not None
          and instruction.frequency_period_unit
      ):
        dosage_text_parts.append(
            f"{instruction.frequency} times per"
            f" {instruction.frequency_period}"
            f" {instruction.frequency_period_unit}"
        )
      elif instruction.frequency_period_unit:
        dosage_text_parts.append(
            f"{instruction.frequency} times per"
            f" {instruction.frequency_period_unit}"
        )
    if dosage_text_parts:
      dosage.text.value = " ".join(dosage_text_parts)
    if instruction.instruction:
      dosage.patient_instruction.value = instruction.instruction
  elif medication.route:
    dosage = med_req.dosage_instruction.add()
    dosage.route.text.value = medication.route
    dosage.text.value = medication.route

  return med_req


def create_immunization(
    immunization: resources.Immunization | None,
    immunization_id: str,
    patient_uri_ref: str,
    practitioner_uri_ref: str | None = None,
    occurrence_date: datetime.date | datetime.datetime | None = None,
    encounter_uri_ref: str | None = None,
    primary_source: bool = False,
) -> immunization_pb2.Immunization:
  """Creates a FHIR Immunization resource from an Immunization object."""
  if not immunization:
    raise ValueError("Immunization cannot be None")

  imm = immunization_pb2.Immunization(
      id=datatypes_pb2.Id(value=immunization_id),
      meta=datatypes_pb2.Meta(
          profile=[
              datatypes_pb2.Canonical(
                  value=(
                      "https://nrces.in/ndhm/fhir/r4/StructureDefinition/Immunization"
                  )
              )
          ]
      ),
      status=immunization_pb2.Immunization.StatusCode(
          value=valuesets_pb2.ImmunizationStatusCodesValueSet.COMPLETED
      ),
      primary_source=datatypes_pb2.Boolean(value=primary_source),
  )
  imm.patient.uri.value = patient_uri_ref

  if practitioner_uri_ref:
    performer = imm.performer.add()
    performer.actor.uri.value = practitioner_uri_ref
    performer.function.coding.add(
        system=datatypes_pb2.Uri(
            value="http://terminology.hl7.org/CodeSystem/v2-0443"
        ),
        code=datatypes_pb2.Code(value="AP"),
        display=datatypes_pb2.String(value="Administering Provider"),
    )

  target_date = (
      occurrence_date if occurrence_date is not None else immunization.date
  )
  if target_date is not None:
    imm.occurrence.date_time.CopyFrom(
        fhir_utils.to_fhir_datetime(fhir_utils.to_utc_datetime(target_date))
    )

  if encounter_uri_ref:
    imm.encounter.uri.value = encounter_uri_ref

  if lot_number := (immunization.lot_number or "").strip():
    imm.lot_number.value = lot_number

  if manufacturer := (immunization.manufacturer or "").strip():
    imm.manufacturer.display.value = manufacturer

  if immunization.vaccine_code and immunization.vaccine_code_name:
    imm.vaccine_code.coding.add(
        system=datatypes_pb2.Uri(value="http://snomed.info/sct"),
        code=datatypes_pb2.Code(value=immunization.vaccine_code),
        display=datatypes_pb2.String(value=immunization.vaccine_code_name),
    )
    imm.vaccine_code.text.value = immunization.vaccine_code_name
  elif immunization.vaccine_name:
    imm.vaccine_code.text.value = immunization.vaccine_name

  return imm
