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
"""Unit tests for ABDM FHIR resource converters.

This module tests helper functions in `abdm_fhir_resource_converter` that
convert internal medical document data models into Ayushman Bharat Digital
Mission (ABDM) compliant FHIR R4 resources.

The test cases verify proper schema translation, ABDM profile URIs, identifier
systems, coding systems (e.g. SNOMED, LOINC, RxNorm), reference linking, and
data normalization for generated FHIR resources.
"""

import datetime

from absl.testing import absltest
from absl.testing import parameterized

from google.fhir.r4.proto.core import datatypes_pb2
from google.fhir.r4.proto.core import valuesets_pb2
from src.document_to_fhir.common.schema import resources
from src.document_to_fhir.common.schema.abdm import abdm_resources
from src.document_to_fhir.core.fhir.abdm import abdm_fhir_resource_converter


class AbdmFhirResourceConverterTest(parameterized.TestCase):

  def test_create_patient(self):
    patient_data = resources.Patient(
        name="John Doe",
        identifiers=resources.PatientIdentifiers(mr="MR123"),
        dob=datetime.date(1990, 1, 1),
        gender="male",
    )
    patient_fhir = abdm_fhir_resource_converter.create_patient(
        patient_data, "patient-id"
    )
    self.assertEqual(patient_fhir.id.value, "patient-id")
    self.assertEqual(
        patient_fhir.meta.profile[0].value,
        "https://nrces.in/ndhm/fhir/r4/StructureDefinition/Patient",
    )
    self.assertEqual(patient_fhir.identifier[0].value.value, "MR123")

  def test_create_patient_missing_identifier(self):
    patient_data = resources.Patient(
        name="John Doe",
        dob=datetime.date(1990, 1, 1),
        gender="male",
    )
    patient_fhir = abdm_fhir_resource_converter.create_patient(
        patient_data, "patient-id"
    )
    self.assertEqual(patient_fhir.id.value, "patient-id")
    self.assertEqual(patient_fhir.identifier[0].value.value, "0")
    self.assertEqual(
        patient_fhir.identifier[0].system.value, "http://hospital.smarthealthit.org"
    )

  def test_create_practitioner(self):
    practitioner_data = resources.Practitioner(
        name="Dr. Smith",
        identifiers=abdm_resources.AbdmPractitionerIdentifiers(md="MD123"),
    )
    practitioner_fhir = abdm_fhir_resource_converter.create_practitioner(
        practitioner_data, "practitioner-id"
    )
    self.assertEqual(practitioner_fhir.id.value, "practitioner-id")
    self.assertEqual(
        practitioner_fhir.meta.profile[0].value,
        "https://nrces.in/ndhm/fhir/r4/StructureDefinition/Practitioner",
    )

  def test_create_practitioner_missing_identifier(self):
    practitioner_data = resources.Practitioner(
        name="Dr. Smith",
    )
    practitioner_fhir = abdm_fhir_resource_converter.create_practitioner(
        practitioner_data, "practitioner-id"
    )
    self.assertEqual(practitioner_fhir.id.value, "practitioner-id")
    self.assertEqual(practitioner_fhir.identifier[0].value.value, "0")
    self.assertEqual(
        practitioner_fhir.identifier[0].system.value, "https://doctor.ndhm.gov.in"
    )

  def test_create_organization(self):
    org_data = resources.Organization(
        name="General Hospital",
        identifiers=abdm_resources.AbdmOrganizationIdentifiers(prn="PRNORG"),
    )
    org_fhir = abdm_fhir_resource_converter.create_organization(
        org_data, "org-id"
    )
    self.assertEqual(org_fhir.id.value, "org-id")
    self.assertEqual(
        org_fhir.meta.profile[0].value,
        "https://nrces.in/ndhm/fhir/r4/StructureDefinition/Organization",
    )
    self.assertEqual(org_fhir.identifier[0].value.value, "PRNORG")

  def test_create_organization_missing_identifier(self):
    org_data = resources.Organization(
        name="General Hospital",
    )
    org_fhir = abdm_fhir_resource_converter.create_organization(
        org_data, "org-id"
    )
    self.assertEqual(org_fhir.id.value, "org-id")
    self.assertEqual(org_fhir.identifier[0].value.value, "0")
    self.assertEqual(
        org_fhir.identifier[0].system.value, "https://facility.ndhm.gov.in"
    )

  def test_create_encounter(self):
    start_dt = datatypes_pb2.DateTime(value_us=12345)
    encounter_fhir = abdm_fhir_resource_converter.create_encounter(
        "encounter-id", "Patient/patient-id", start_dt
    )
    self.assertEqual(encounter_fhir.id.value, "encounter-id")
    self.assertEqual(encounter_fhir.subject.uri.value, "Patient/patient-id")

  def test_create_lab_observation(self):
    lab_test = resources.LabTest(
        core_analyte="Glucose",
        name="Glucose",
        result="100",
        unit="mg/dL",
        loinc_code="2345-7",
    )
    effective_dt = datatypes_pb2.DateTime(value_us=12345)
    obs_fhir = abdm_fhir_resource_converter.create_lab_observation(
        lab_test, "obs-id", "Patient/patient-id", None, effective_dt
    )
    self.assertEqual(obs_fhir.id.value, "obs-id")
    self.assertEqual(
        obs_fhir.meta.profile[0].value,
        "https://nrces.in/ndhm/fhir/r4/StructureDefinition/Observation",
    )

  def test_create_diagnostic_report(self):
    effective_dt = datatypes_pb2.DateTime(value_us=12345)
    report_fhir = abdm_fhir_resource_converter.create_diagnostic_report(
        "report-id",
        "Patient/patient-id",
        "Practitioner/prac-id",
        "Organization/org-id",
        "Encounter/enc-id",
        ["Observation/obs-id"],
        ["Specimen/spec-id"],
        effective_dt,
    )
    self.assertEqual(report_fhir.id.value, "report-id")
    self.assertEqual(
        report_fhir.meta.profile[0].value,
        "https://nrces.in/ndhm/fhir/r4/StructureDefinition/DiagnosticReportLab",
    )

  def test_create_imaging_diagnostic_report(self):
    effective_dt = datatypes_pb2.DateTime(value_us=12345)
    exam = resources.RadiologyExam(
        exam_name="CT Brain",
        modality_type="CT",
        findings="Some findings",
        conclusion="Some conclusion",
        conclusion_code="123456",
    )
    report_fhir = abdm_fhir_resource_converter.create_imaging_diagnostic_report(
        report_id="report-id",
        patient_uri_ref="Patient/patient-id",
        practitioner_ref="Practitioner/prac-id",
        organization_ref="Organization/org-id",
        encounter_uri_ref="Encounter/enc-id",
        effective_dt=effective_dt,
        exams=[exam],
        observation_refs=["Observation/obs-id"],
    )
    self.assertEqual(report_fhir.id.value, "report-id")
    self.assertEqual(
        report_fhir.meta.profile[0].value,
        "https://nrces.in/ndhm/fhir/r4/StructureDefinition/DiagnosticReportImaging",
    )
    self.assertEqual(report_fhir.code.text.value, "CT Brain")
    self.assertLen(report_fhir.code.coding, 1)
    self.assertEqual(
        report_fhir.code.coding[0].system.value, "http://loinc.org"
    )
    self.assertEqual(report_fhir.code.coding[0].code.value, "18748-4")
    self.assertEqual(
        report_fhir.code.coding[0].display.value,
        "Diagnostic imaging study",
    )
    self.assertEqual(report_fhir.conclusion.value, "Some conclusion")
    self.assertLen(report_fhir.category, 2)
    self.assertEqual(report_fhir.category[0].coding[0].code.value, "RAD")
    self.assertEqual(report_fhir.category[1].coding[0].code.value, "CT")
    self.assertEqual(report_fhir.category[1].text.value, "CT")
    self.assertEqual(
        report_fhir.conclusion_code[0].coding[0].code.value, "123456"
    )
    self.assertEqual(
        report_fhir.conclusion_code[0].coding[0].display.value,
        "Some conclusion",
    )
    self.assertEqual(report_fhir.result[0].uri.value, "Observation/obs-id")

  def test_create_imaging_diagnostic_report_with_loinc(self):
    exam = resources.RadiologyExam(
        exam_name="CT Brain",
        modality_type="CT",
        modality_subtype="Angio",
        procedure_loinc_code="82692-5",
        procedure_loinc_common_name="CT Head and Neck WO contrast",
    )
    report_fhir = abdm_fhir_resource_converter.create_imaging_diagnostic_report(
        report_id="report-id",
        patient_uri_ref="Patient/patient-id",
        practitioner_ref=None,
        organization_ref=None,
        encounter_uri_ref=None,
        effective_dt=None,
        exams=[exam],
    )
    self.assertEqual(report_fhir.code.text.value, "CT Brain")
    self.assertLen(report_fhir.code.coding, 1)
    self.assertEqual(
        report_fhir.code.coding[0].system.value, "http://loinc.org"
    )
    self.assertEqual(report_fhir.code.coding[0].code.value, "82692-5")
    self.assertEqual(
        report_fhir.code.coding[0].display.value,
        "CT Head and Neck WO contrast",
    )
    self.assertEqual(report_fhir.category[1].text.value, "CT Angio")
    self.assertEqual(report_fhir.category[1].coding[0].code.value, "CT")

  def test_create_imaging_diagnostic_report_with_loinc_no_exam_name(self):
    exam = resources.RadiologyExam(
        exam_name="",
        procedure_loinc_code="82692-5",
        procedure_loinc_common_name="CT Head and Neck WO contrast",
    )
    report_fhir = abdm_fhir_resource_converter.create_imaging_diagnostic_report(
        report_id="report-id",
        patient_uri_ref="Patient/patient-id",
        practitioner_ref=None,
        organization_ref=None,
        encounter_uri_ref=None,
        effective_dt=None,
        exams=[exam],
    )
    self.assertEqual(
        report_fhir.code.text.value, "CT Head and Neck WO contrast"
    )
    self.assertLen(report_fhir.code.coding, 1)
    self.assertEqual(
        report_fhir.code.coding[0].system.value, "http://loinc.org"
    )
    self.assertEqual(report_fhir.code.coding[0].code.value, "82692-5")
    self.assertEqual(
        report_fhir.code.coding[0].display.value,
        "CT Head and Neck WO contrast",
    )

  def test_create_imaging_diagnostic_report_with_loinc_no_common_name(self):
    exam = resources.RadiologyExam(
        exam_name="CT Brain",
        procedure_loinc_code="82692-5",
        procedure_loinc_common_name=None,
    )
    report_fhir = abdm_fhir_resource_converter.create_imaging_diagnostic_report(
        report_id="report-id",
        patient_uri_ref="Patient/patient-id",
        practitioner_ref=None,
        organization_ref=None,
        encounter_uri_ref=None,
        effective_dt=None,
        exams=[exam],
    )
    self.assertEqual(report_fhir.code.text.value, "CT Brain")
    self.assertLen(report_fhir.code.coding, 1)
    self.assertEqual(
        report_fhir.code.coding[0].system.value, "http://loinc.org"
    )
    self.assertEqual(report_fhir.code.coding[0].code.value, "82692-5")
    self.assertEqual(
        report_fhir.code.coding[0].display.value,
        "CT Brain",
    )

  def test_create_imaging_diagnostic_report_with_loinc_only_code(self):
    exam = resources.RadiologyExam(
        exam_name="",
        procedure_loinc_code="82692-5",
        procedure_loinc_common_name=None,
    )
    report_fhir = abdm_fhir_resource_converter.create_imaging_diagnostic_report(
        report_id="report-id",
        patient_uri_ref="Patient/patient-id",
        practitioner_ref=None,
        organization_ref=None,
        encounter_uri_ref=None,
        effective_dt=None,
        exams=[exam],
    )
    self.assertFalse(report_fhir.code.HasField("text"))
    self.assertLen(report_fhir.code.coding, 1)
    self.assertEqual(
        report_fhir.code.coding[0].system.value, "http://loinc.org"
    )
    self.assertEqual(report_fhir.code.coding[0].code.value, "82692-5")
    self.assertFalse(report_fhir.code.coding[0].HasField("display"))

  def test_create_imaging_diagnostic_report_empty_exam_and_loinc(self):
    report_fhir = abdm_fhir_resource_converter.create_imaging_diagnostic_report(
        report_id="report-id",
        patient_uri_ref="Patient/patient-id",
        practitioner_ref=None,
        organization_ref=None,
        encounter_uri_ref=None,
        effective_dt=None,
        exams=[resources.RadiologyExam(exam_name="")],
    )
    self.assertEqual(report_fhir.code.text.value, "Diagnostic imaging study")
    self.assertLen(report_fhir.code.coding, 1)
    self.assertEqual(
        report_fhir.code.coding[0].system.value, "http://loinc.org"
    )
    self.assertEqual(report_fhir.code.coding[0].code.value, "18748-4")
    self.assertEqual(
        report_fhir.code.coding[0].display.value,
        "Diagnostic imaging study",
    )

  def test_create_imaging_diagnostic_report_no_modality(self):
    exam = resources.RadiologyExam(
        exam_name="CT Brain",
        modality_type=None,
    )
    report_fhir = abdm_fhir_resource_converter.create_imaging_diagnostic_report(
        report_id="report-id",
        patient_uri_ref="Patient/patient-id",
        practitioner_ref="Practitioner/prac-id",
        organization_ref="Organization/org-id",
        encounter_uri_ref="Encounter/enc-id",
        effective_dt=None,
        exams=[exam],
    )
    self.assertLen(report_fhir.category, 1)
    self.assertEqual(report_fhir.category[0].coding[0].code.value, "RAD")
    self.assertFalse(report_fhir.category[0].HasField("text"))
    self.assertEqual(report_fhir.conclusion.value, "NA")

  def test_create_imaging_diagnostic_report_multiple_exams(self):
    exams = [
        resources.RadiologyExam(
            exam_name="Thoracic spine",
            modality_type="XR",
            procedure_loinc_code="37905-7",
            findings="No acute fracture.",
            conclusion="Disc degeneration.",
        ),
        resources.RadiologyExam(
            exam_name="Left RIBS",
            modality_type="X-Ray",
            procedure_loinc_code="36314-3",
            findings="No displaced fracture.",
        ),
        resources.RadiologyExam(
            exam_name="Head",
            modality_type="MG",
            conclusion="Normal.",
        ),
    ]
    report_fhir = abdm_fhir_resource_converter.create_imaging_diagnostic_report(
        report_id="report-id",
        patient_uri_ref="Patient/patient-id",
        practitioner_ref=None,
        organization_ref=None,
        encounter_uri_ref=None,
        effective_dt=None,
        exams=exams,
    )
    # Different procedures cannot share one CodeableConcept, so the report
    # uses the generic imaging study LOINC code.
    self.assertLen(report_fhir.code.coding, 1)
    self.assertEqual(report_fhir.code.coding[0].code.value, "18748-4")
    self.assertEqual(
        report_fhir.code.text.value, "Thoracic spine, Left RIBS, Head"
    )
    # Radiology + one category per distinct normalized modality ("XR" and
    # "X-Ray" collapse into a single v2-0074 RX entry).
    self.assertEqual(
        [c.text.value for c in report_fhir.category],
        ["", "XR", "MG"],
    )
    self.assertEqual(report_fhir.category[1].coding[0].code.value, "RX")
    self.assertEmpty(report_fhir.category[2].coding)
    # Impressions per exam, with findings when the impression is absent.
    self.assertEqual(
        report_fhir.conclusion.value,
        "Thoracic spine: Disc degeneration.\n"
        "Left RIBS: Findings: No displaced fracture.\n"
        "Head: Normal.",
    )

  @parameterized.named_parameters(
      (
          "microsecond",
          datatypes_pb2.DateTime.Precision.MICROSECOND,
          datatypes_pb2.Instant.Precision.MICROSECOND,
      ),
      (
          "millisecond",
          datatypes_pb2.DateTime.Precision.MILLISECOND,
          datatypes_pb2.Instant.Precision.MILLISECOND,
      ),
      (
          "second",
          datatypes_pb2.DateTime.Precision.SECOND,
          datatypes_pb2.Instant.Precision.SECOND,
      ),
  )
  def test_create_imaging_diagnostic_report_precision(
      self, dt_precision, expected_instant_precision
  ):
    effective_dt = datatypes_pb2.DateTime(
        value_us=12345, precision=dt_precision
    )
    report_fhir = abdm_fhir_resource_converter.create_imaging_diagnostic_report(
        report_id="report-id",
        patient_uri_ref="Patient/patient-id",
        practitioner_ref=None,
        organization_ref=None,
        encounter_uri_ref=None,
        effective_dt=effective_dt,
        exams=[resources.RadiologyExam(exam_name="CT Brain")],
    )
    self.assertEqual(report_fhir.issued.precision, expected_instant_precision)

  def test_create_radiology_exam_observation(self):
    effective_dt = datatypes_pb2.DateTime(value_us=12345)
    exam = resources.RadiologyExam(
        exam_name="Left RIBS",
        modality_type="XR",
        region_imaged="Ribs",
        view_type="3 Views",
        laterality="Left",
        findings="No evidence for displaced fracture.",
        conclusion="No displaced fracture.",
        procedure_loinc_code="36314-3",
        procedure_loinc_common_name="XR Ribs - left 3 Views",
    )
    obs_fhir = abdm_fhir_resource_converter.create_radiology_exam_observation(
        exam=exam,
        observation_id="obs-ribs-1",
        patient_uri_ref="urn:uuid:patient-id",
        effective_dt=effective_dt,
        practitioner_ref="urn:uuid:prac-id",
        organization_ref="urn:uuid:org-id",
    )
    self.assertEqual(obs_fhir.id.value, "obs-ribs-1")
    self.assertEqual(
        obs_fhir.meta.profile[0].value,
        "https://nrces.in/ndhm/fhir/r4/StructureDefinition/Observation",
    )
    self.assertEqual(obs_fhir.category[0].coding[0].code.value, "imaging")
    self.assertEqual(obs_fhir.code.coding[0].system.value, "http://loinc.org")
    self.assertEqual(obs_fhir.code.coding[0].code.value, "36314-3")
    self.assertEqual(
        obs_fhir.code.coding[0].display.value, "XR Ribs - left 3 Views"
    )
    self.assertEqual(obs_fhir.code.text.value, "Left RIBS")
    self.assertEqual(obs_fhir.body_site.text.value, "Left Ribs")
    self.assertFalse(obs_fhir.HasField("value"))
    self.assertLen(obs_fhir.component, 2)
    self.assertEqual(
        obs_fhir.component[0].code.coding[0].code.value, "18782-3"
    )
    self.assertEqual(
        obs_fhir.component[0].value.string_value.value,
        "No evidence for displaced fracture.",
    )
    self.assertEqual(
        obs_fhir.component[1].code.coding[0].code.value, "19005-8"
    )
    self.assertEqual(
        obs_fhir.component[1].value.string_value.value,
        "No displaced fracture.",
    )

  def test_create_radiology_exam_observation_without_impression(self):
    exam = resources.RadiologyExam(
        exam_name="Chest X-Ray", findings="Clear lungs."
    )
    obs_fhir = abdm_fhir_resource_converter.create_radiology_exam_observation(
        exam=exam,
        observation_id="obs-1",
        patient_uri_ref="urn:uuid:patient-id",
        effective_dt=None,
    )
    self.assertLen(obs_fhir.component, 1)
    self.assertEqual(
        obs_fhir.component[0].code.coding[0].code.value, "18782-3"
    )
    self.assertEmpty(obs_fhir.code.coding)
    self.assertEqual(obs_fhir.code.text.value, "Chest X-Ray")

  def test_create_radiology_code_fallbacks_when_empty(self):
    report_fhir = abdm_fhir_resource_converter.create_imaging_diagnostic_report(
        report_id="report-empty",
        patient_uri_ref="Patient/patient-id",
        practitioner_ref=None,
        organization_ref=None,
        encounter_uri_ref=None,
        effective_dt=None,
        exams=[],
    )
    self.assertEqual(report_fhir.code.coding[0].code.value, "18748-4")
    self.assertEqual(report_fhir.code.text.value, "Diagnostic imaging study")

    blank_exam = resources.RadiologyExam(exam_name="")
    single_blank_report = (
        abdm_fhir_resource_converter.create_imaging_diagnostic_report(
            report_id="report-blank-exam",
            patient_uri_ref="Patient/patient-id",
            practitioner_ref=None,
            organization_ref=None,
            encounter_uri_ref=None,
            effective_dt=None,
            exams=[blank_exam],
        )
    )
    self.assertEqual(single_blank_report.code.coding[0].code.value, "18748-4")
    self.assertEqual(
        single_blank_report.code.text.value, "Diagnostic imaging study"
    )

    obs_fhir = abdm_fhir_resource_converter.create_radiology_exam_observation(
        exam=blank_exam,
        observation_id="obs-blank",
        patient_uri_ref="urn:uuid:patient-id",
        effective_dt=None,
    )
    self.assertEmpty(obs_fhir.code.coding)
    self.assertEqual(obs_fhir.code.text.value, "Diagnostic imaging study")

  def test_create_radiology_exam_observation_missing_exam(self):
    with self.assertRaisesRegex(ValueError, "RadiologyExam cannot be None"):
      abdm_fhir_resource_converter.create_radiology_exam_observation(
          exam=None,
          observation_id="obs-none",
          patient_uri_ref="urn:uuid:patient-id",
          effective_dt=None,
      )

  @parameterized.named_parameters(
      ("unspecified_with_region", "Ribs", "Unspecified", "Ribs"),
      ("laterality_already_in_region", "left ribs", "Left", "left ribs"),
      (
          "laterality_substring_not_whole_word",
          "Cleft palate",
          "Left",
          "Left Cleft palate",
      ),
  )
  def test_create_radiology_exam_observation_body_site_hygiene(
      self, region_imaged, laterality, expected_body_site
  ):
    exam = resources.RadiologyExam(
        exam_name="XR Exam",
        region_imaged=region_imaged,
        laterality=laterality,
    )
    obs_fhir = abdm_fhir_resource_converter.create_radiology_exam_observation(
        exam=exam,
        observation_id="obs-site",
        patient_uri_ref="urn:uuid:patient-id",
        effective_dt=None,
    )
    self.assertEqual(obs_fhir.body_site.text.value, expected_body_site)

  def test_create_radiology_exam_observation_omits_unspecified_body_site(self):
    exam = resources.RadiologyExam(
        exam_name="XR Exam",
        region_imaged=None,
        laterality="unspecified",
    )
    obs_fhir = abdm_fhir_resource_converter.create_radiology_exam_observation(
        exam=exam,
        observation_id="obs-site",
        patient_uri_ref="urn:uuid:patient-id",
        effective_dt=None,
    )
    self.assertFalse(obs_fhir.HasField("body_site"))

  def test_create_radiology_whitespace_only_fields_use_fallbacks(self):
    whitespace_exam = resources.RadiologyExam(
        exam_name="   ",
        modality_type="  ",
        modality_subtype="\t",
        region_imaged=" ",
        laterality="  ",
        findings=" \n ",
        conclusion="   ",
        conclusion_code="  ",
        procedure_loinc_code="  ",
        procedure_loinc_common_name="  ",
    )
    obs_fhir = abdm_fhir_resource_converter.create_radiology_exam_observation(
        exam=whitespace_exam,
        observation_id="obs-ws",
        patient_uri_ref="urn:uuid:patient-id",
        effective_dt=None,
    )
    self.assertEmpty(obs_fhir.code.coding)
    self.assertEqual(obs_fhir.code.text.value, "Diagnostic imaging study")
    self.assertFalse(obs_fhir.HasField("body_site"))
    self.assertEmpty(obs_fhir.component)

    report_fhir = abdm_fhir_resource_converter.create_imaging_diagnostic_report(
        report_id="report-ws",
        patient_uri_ref="Patient/patient-id",
        practitioner_ref=None,
        organization_ref=None,
        encounter_uri_ref=None,
        effective_dt=None,
        exams=[whitespace_exam],
    )
    self.assertEqual(report_fhir.code.coding[0].code.value, "18748-4")
    self.assertEqual(report_fhir.code.text.value, "Diagnostic imaging study")
    self.assertLen(report_fhir.category, 1)
    self.assertEqual(report_fhir.category[0].coding[0].code.value, "RAD")
    self.assertEqual(report_fhir.conclusion.value, "NA")
    self.assertEmpty(report_fhir.conclusion_code)

    coded_ws_conclusion_exam = resources.RadiologyExam(
        exam_name="CT Brain",
        conclusion="   ",
        conclusion_code=" 386661006 ",
    )
    coded_report = (
        abdm_fhir_resource_converter.create_imaging_diagnostic_report(
            report_id="report-coded-ws",
            patient_uri_ref="Patient/patient-id",
            practitioner_ref=None,
            organization_ref=None,
            encounter_uri_ref=None,
            effective_dt=None,
            exams=[coded_ws_conclusion_exam],
        )
    )
    self.assertLen(coded_report.conclusion_code, 1)
    self.assertEqual(
        coded_report.conclusion_code[0].coding[0].code.value, "386661006"
    )
    self.assertEqual(
        coded_report.conclusion_code[0].coding[0].display.value,
        "Coded Conclusion",
    )

  def test_create_imaging_diagnostic_report_deduplicates_v2_0074_modalities(
      self,
  ):
    exams = [
        resources.RadiologyExam(
            exam_name="CTA Brain",
            modality_type="CT",
            modality_subtype="Angio",
            conclusion="Normal CTA.",
        ),
        resources.RadiologyExam(
            exam_name="CT Brain",
            modality_type="CT",
            modality_subtype=None,
            conclusion="Normal CT.",
        ),
        resources.RadiologyExam(
            exam_name="CTA Neck",
            modality_type="CTA",
            modality_subtype=None,
            conclusion="Normal CTA Neck.",
        ),
        resources.RadiologyExam(
            exam_name="Vascular Doppler",
            modality_type="Doppler",
            modality_subtype=None,
            conclusion="Normal Doppler.",
        ),
        resources.RadiologyExam(
            exam_name="Carotid Doppler",
            modality_type=None,
            modality_subtype="doppler",
            conclusion="Normal Carotid Doppler.",
        ),
    ]
    report_fhir = abdm_fhir_resource_converter.create_imaging_diagnostic_report(
        report_id="report-dedup",
        patient_uri_ref="Patient/patient-id",
        practitioner_ref=None,
        organization_ref=None,
        encounter_uri_ref=None,
        effective_dt=None,
        exams=exams,
    )
    self.assertLen(report_fhir.category, 3)
    self.assertEqual(report_fhir.category[0].coding[0].code.value, "RAD")
    self.assertEqual(report_fhir.category[1].coding[0].code.value, "CT")
    self.assertEqual(report_fhir.category[1].text.value, "CT Angio")
    self.assertEmpty(report_fhir.category[2].coding)
    self.assertEqual(report_fhir.category[2].text.value, "Doppler")

  @parameterized.named_parameters(
      (
          "zero_prefix_normalization",
          "Eosinophils",
          "Absolute Eosinophil Count",
          "00",
          "cells/mcL",
          [resources.ReferenceRange(low="00", high="450", text="00-450")],
          "0",
          "0",
          "450",
      ),
      (
          "threshold_and_decimal_normalization",
          "Glucose",
          "Glucose",
          "01.0",
          "mg/dL",
          [resources.ReferenceRange(high="01", text="< 01")],
          "1.0",
          None,
          "1",
      ),
  )
  def test_create_lab_observation_normalization(
      self,
      core_analyte,
      name,
      result,
      unit,
      reference_range,
      expected_value,
      expected_low,
      expected_high,
  ):
    lab_test = resources.LabTest(
        core_analyte=core_analyte,
        name=name,
        result=result,
        unit=unit,
        reference_range=reference_range,
    )
    obs_fhir = abdm_fhir_resource_converter.create_lab_observation(
        lab_test, "obs-id", "Patient/patient-id", None, None
    )
    self.assertEqual(obs_fhir.value.quantity.value.value, expected_value)
    self.assertLen(obs_fhir.reference_range, 1)
    if expected_low is not None:
      self.assertEqual(
          obs_fhir.reference_range[0].low.value.value, expected_low
      )
    else:
      self.assertFalse(obs_fhir.reference_range[0].low.HasField("value"))

    if expected_high is not None:
      self.assertEqual(
          obs_fhir.reference_range[0].high.value.value, expected_high
      )
    else:
      self.assertFalse(obs_fhir.reference_range[0].high.HasField("value"))

  @parameterized.named_parameters(
      ("unparseable_text", "M: 1 - 7 / F: 3 - 12", "M: 1 - 7 / F: 3 - 12"),
      ("invalid_decimals", "1.2.3-4.5.6", "1.2.3-4.5.6"),
  )
  def test_create_lab_observation_invalid_range_fallback(
      self, reference_range_str, expected_text
  ):
    lab_test = resources.LabTest(
        core_analyte="ESR",
        name="ESR",
        result="23",
        unit="mm",
        reference_range=[resources.ReferenceRange(text=reference_range_str)],
    )
    obs_fhir = abdm_fhir_resource_converter.create_lab_observation(
        lab_test, "obs-id", "Patient/patient-id", None, None
    )
    self.assertLen(obs_fhir.reference_range, 1)
    self.assertFalse(obs_fhir.reference_range[0].low.HasField("value"))
    self.assertFalse(obs_fhir.reference_range[0].high.HasField("value"))
    self.assertEqual(obs_fhir.reference_range[0].text.value, expected_text)

  @parameterized.named_parameters(
      ("empty_string", ""),
      ("whitespace_only", "   "),
  )
  def test_create_lab_observation_empty_result(self, result):
    lab_test = resources.LabTest(
        core_analyte="WBC",
        name="White Blood Cell Count",
        result=result,
        unit="Thousand/uL",
    )
    obs_fhir = abdm_fhir_resource_converter.create_lab_observation(
        lab_test, "obs-id", "Patient/patient-id", None, None
    )
    self.assertFalse(obs_fhir.HasField("value"))

  def test_create_lab_observation_reference_range_fields(self):
    lab_test = resources.LabTest(
        core_analyte="HbA1c",
        name="HbA1c",
        result="5.5",
        unit="%",
        reference_range=[
            resources.ReferenceRange(
                low="4.5",
                high="6.0",
                text="Male 18+ 4.5-6.0",
            )
        ],
    )
    obs_fhir = abdm_fhir_resource_converter.create_lab_observation(
        lab_test, "obs-id", "Patient/patient-id", None, None
    )
    self.assertLen(obs_fhir.reference_range, 1)
    rr = obs_fhir.reference_range[0]
    self.assertEqual(rr.low.value.value, "4.5")
    self.assertEqual(rr.high.value.value, "6.0")
    self.assertEqual(rr.text.value, "Male 18+ 4.5-6.0")

  def test_create_medication_request(self):
    medication = resources.Medication(
        name="Azithromycin 250 mg Tablet",
        brand_name="Azithromycin",
        strength="250 mg",
        medicine_form="Tablet",
        medication_code="1145423002",
        medication_code_name="Azithromycin 250 mg oral tablet",
        dosage_instructions=resources.Dosage(
            instruction="One tablet at once with or after food",
            dose_value=1.0,
            dose_unit="TAB",
            frequency=1,
            frequency_period=1.0,
            frequency_period_unit="d",
        ),
        route="Oral",
    )
    authored_date = datetime.datetime(2026, 1, 1, 10, 0, 0)
    med_req = abdm_fhir_resource_converter.create_medication_request(
        medication,
        "med-req-id",
        "urn:uuid:patient-id",
        "urn:uuid:practitioner-id",
        authored_date,
        "urn:uuid:encounter-id",
    )
    self.assertEqual(med_req.id.value, "med-req-id")
    self.assertEqual(
        med_req.meta.profile[0].value,
        "https://nrces.in/ndhm/fhir/r4/StructureDefinition/MedicationRequest",
    )
    self.assertEqual(med_req.subject.uri.value, "urn:uuid:patient-id")
    self.assertEqual(med_req.requester.uri.value, "urn:uuid:practitioner-id")
    self.assertEqual(med_req.encounter.uri.value, "urn:uuid:encounter-id")
    self.assertEqual(
        med_req.medication.codeable_concept.coding[0].system.value,
        "http://snomed.info/sct",
    )
    self.assertEqual(
        med_req.medication.codeable_concept.coding[0].code.value, "1145423002"
    )
    self.assertEqual(
        med_req.medication.codeable_concept.text.value,
        "Azithromycin 250 mg oral tablet",
    )
    self.assertLen(med_req.dosage_instruction, 1)
    self.assertEqual(
        med_req.dosage_instruction[0].patient_instruction.value,
        "One tablet at once with or after food",
    )
    self.assertEqual(
        med_req.dosage_instruction[0].text.value,
        "1.0 TAB Oral 1 times per 1.0 d",
    )
    self.assertEqual(
        med_req.dosage_instruction[0].route.text.value,
        "Oral",
    )

  def test_create_medication_request_missing_medication(self):
    with self.assertRaises(ValueError):
      abdm_fhir_resource_converter.create_medication_request(
          None, "med-req-id", "urn:uuid:patient-id"
      )

  def test_create_medication_request_start_date_fallback(self):
    medication = resources.Medication(
        name="Amoxicillin 500 MG",
        start_date=datetime.date(2026, 2, 1),
    )
    med_req = abdm_fhir_resource_converter.create_medication_request(
        medication,
        "med-req-id",
        "urn:uuid:patient-id",
        authored_on_date=None,
    )
    self.assertTrue(med_req.HasField("authored_on"))
    expected_us = int(
        datetime.datetime(2026, 2, 1, tzinfo=datetime.timezone.utc).timestamp()
        * 1000000
    )
    self.assertEqual(med_req.authored_on.value_us, expected_us)
    self.assertEqual(
        med_req.authored_on.precision,
        datatypes_pb2.DateTime.Precision.SECOND,
    )

  def test_create_medication_request_dosage_frequency_with_period(self):
    medication = resources.Medication(
        name="Paracetamol 500 MG",
        dosage_instructions=resources.Dosage(
            instruction="Take every 8 hours",
            dose_value=500.0,
            dose_unit="mg",
            frequency=1,
            frequency_period=8.0,
            frequency_period_unit="h",
        ),
    )
    med_req = abdm_fhir_resource_converter.create_medication_request(
        medication, "med-req-id", "urn:uuid:patient-id"
    )
    self.assertLen(med_req.dosage_instruction, 1)
    self.assertEqual(
        med_req.dosage_instruction[0].text.value,
        "500.0 mg 1 times per 8.0 h",
    )
    self.assertEqual(
        med_req.dosage_instruction[0].patient_instruction.value,
        "Take every 8 hours",
    )

  def test_create_medication_request_dosage_frequency_period_unit_only(self):
    medication = resources.Medication(
        name="Paracetamol 500 MG",
        dosage_instructions=resources.Dosage(
            instruction="Take 2 times daily",
            frequency=2,
            frequency_period_unit="d",
        ),
    )
    med_req = abdm_fhir_resource_converter.create_medication_request(
        medication, "med-req-id", "urn:uuid:patient-id"
    )
    self.assertLen(med_req.dosage_instruction, 1)
    self.assertEqual(med_req.dosage_instruction[0].text.value, "2 times per d")

  def test_create_medication_request_dosage_dose_only(self):
    medication = resources.Medication(
        name="Syrup",
        dosage_instructions=resources.Dosage(
            dose_value=5.0,
            dose_unit="mL",
        ),
    )
    med_req = abdm_fhir_resource_converter.create_medication_request(
        medication, "med-req-id", "urn:uuid:patient-id"
    )
    self.assertLen(med_req.dosage_instruction, 1)
    self.assertEqual(med_req.dosage_instruction[0].text.value, "5.0 mL")

  def test_create_medication_request_route_only_no_dosage_instructions(self):
    medication = resources.Medication(
        name="Ibuprofen 400 MG",
        route="Oral",
    )
    med_req = abdm_fhir_resource_converter.create_medication_request(
        medication, "med-req-id", "urn:uuid:patient-id"
    )
    self.assertLen(med_req.dosage_instruction, 1)
    self.assertEqual(med_req.dosage_instruction[0].route.text.value, "Oral")
    self.assertEqual(med_req.dosage_instruction[0].text.value, "Oral")

  def test_create_medication_request_name_only_no_code(self):
    medication = resources.Medication(name="Custom Syrup")
    med_req = abdm_fhir_resource_converter.create_medication_request(
        medication, "med-req-id", "urn:uuid:patient-id"
    )
    self.assertEqual(
        med_req.medication.codeable_concept.text.value, "Custom Syrup"
    )
    self.assertFalse(med_req.medication.codeable_concept.coding)

  def test_create_medication_request_code_only_no_name(self):
    medication = resources.Medication(medication_code="1145423002")
    med_req = abdm_fhir_resource_converter.create_medication_request(
        medication, "med-req-id", "urn:uuid:patient-id"
    )
    self.assertEmpty(med_req.medication.codeable_concept.coding)
    self.assertFalse(med_req.medication.codeable_concept.HasField("text"))

  def test_create_immunization_full_fields(self):
    immunization = resources.Immunization(
        dosage_reason="First dose",
        dosage="1",
        vaccine_name="Covaxin",
        date=datetime.datetime(
            2026, 1, 15, 14, 30, tzinfo=datetime.timezone.utc
        ),
        patient_type=resources.PatientType.ADULT,
        lot_number="LOT-2026-A1",
        manufacturer="Bharat Biotech",
        vaccine_code="1119349007",
        vaccine_code_name="Severe acute respiratory syndrome coronavirus 2 antigen",
    )
    imm = abdm_fhir_resource_converter.create_immunization(
        immunization=immunization,
        immunization_id="imm-id",
        patient_uri_ref="urn:uuid:patient-id",
        practitioner_uri_ref="urn:uuid:practitioner-id",
        encounter_uri_ref="urn:uuid:encounter-id",
        primary_source=True,
    )
    self.assertEqual(imm.id.value, "imm-id")
    self.assertEqual(
        imm.meta.profile[0].value,
        "https://nrces.in/ndhm/fhir/r4/StructureDefinition/Immunization",
    )
    self.assertEqual(
        imm.status.value,
        valuesets_pb2.ImmunizationStatusCodesValueSet.COMPLETED,
    )
    self.assertTrue(imm.primary_source.value)
    self.assertEqual(imm.patient.uri.value, "urn:uuid:patient-id")
    self.assertEqual(imm.encounter.uri.value, "urn:uuid:encounter-id")
    self.assertLen(imm.performer, 1)
    self.assertEqual(
        imm.performer[0].actor.uri.value, "urn:uuid:practitioner-id"
    )
    self.assertEqual(imm.performer[0].function.coding[0].code.value, "AP")
    self.assertEqual(
        imm.performer[0].function.coding[0].display.value,
        "Administering Provider",
    )
    self.assertLen(imm.vaccine_code.coding, 1)
    self.assertEqual(
        imm.vaccine_code.coding[0].system.value,
        "http://snomed.info/sct",
    )
    self.assertEqual(
        imm.vaccine_code.coding[0].code.value,
        "1119349007",
    )
    self.assertEqual(
        imm.vaccine_code.coding[0].display.value,
        "Severe acute respiratory syndrome coronavirus 2 antigen",
    )
    self.assertEqual(
        imm.vaccine_code.text.value,
        "Severe acute respiratory syndrome coronavirus 2 antigen",
    )
    self.assertEqual(imm.lot_number.value, "LOT-2026-A1")
    self.assertEqual(imm.manufacturer.display.value, "Bharat Biotech")
    self.assertTrue(imm.occurrence.HasField("date_time"))
    expected_us = int(
        datetime.datetime(
            2026, 1, 15, 14, 30, tzinfo=datetime.timezone.utc
        ).timestamp()
        * 1000000
    )
    self.assertEqual(imm.occurrence.date_time.value_us, expected_us)
    self.assertEqual(imm.occurrence.date_time.timezone, "UTC")

  def test_create_immunization_name_only_no_code(self):
    immunization = resources.Immunization(
        dosage="1",
        vaccine_name="BCG Vaccine",
        date=datetime.datetime(
            2026, 1, 15, 10, 0, tzinfo=datetime.timezone.utc
        ),
    )
    imm = abdm_fhir_resource_converter.create_immunization(
        immunization=immunization,
        immunization_id="imm-id",
        patient_uri_ref="urn:uuid:patient-id",
    )
    self.assertEqual(imm.vaccine_code.text.value, "BCG Vaccine")
    self.assertEmpty(imm.vaccine_code.coding)
    self.assertFalse(imm.primary_source.value)
    self.assertEmpty(imm.performer)
    self.assertFalse(imm.HasField("encounter"))
    self.assertFalse(imm.HasField("lot_number"))
    self.assertFalse(imm.HasField("manufacturer"))

  def test_create_immunization_datetime_with_timezone_offset(self):
    tz_ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    immunization = resources.Immunization(
        dosage="1",
        vaccine_name="Covaxin",
        date=datetime.datetime(2026, 6, 25, 18, 27, tzinfo=tz_ist),
    )
    imm = abdm_fhir_resource_converter.create_immunization(
        immunization=immunization,
        immunization_id="imm-id",
        patient_uri_ref="urn:uuid:patient-id",
    )
    expected_us = int(
        datetime.datetime(
            2026, 6, 25, 12, 57, tzinfo=datetime.timezone.utc
        ).timestamp()
        * 1000000
    )
    self.assertEqual(imm.occurrence.date_time.value_us, expected_us)
    self.assertEqual(imm.occurrence.date_time.timezone, "UTC")

  def test_create_immunization_naive_datetime(self):
    immunization = resources.Immunization(
        dosage="1",
        vaccine_name="Covaxin",
        date=datetime.datetime(2026, 6, 25, 9, 15),
    )
    imm = abdm_fhir_resource_converter.create_immunization(
        immunization=immunization,
        immunization_id="imm-id",
        patient_uri_ref="urn:uuid:patient-id",
    )
    expected_us = int(
        datetime.datetime(
            2026, 6, 25, 9, 15, tzinfo=datetime.timezone.utc
        ).timestamp()
        * 1000000
    )
    self.assertEqual(imm.occurrence.date_time.value_us, expected_us)
    self.assertEqual(imm.occurrence.date_time.timezone, "UTC")

  def test_create_immunization_lot_number_and_manufacturer_whitespace(self):
    imm_blank = abdm_fhir_resource_converter.create_immunization(
        immunization=resources.Immunization(
            dosage="1",
            vaccine_name="Covaxin",
            lot_number="   ",
            manufacturer="",
        ),
        immunization_id="imm-id",
        patient_uri_ref="urn:uuid:patient-id",
    )
    self.assertFalse(imm_blank.HasField("lot_number"))
    self.assertFalse(imm_blank.HasField("manufacturer"))

    imm_trimmed = abdm_fhir_resource_converter.create_immunization(
        immunization=resources.Immunization(
            dosage="1",
            vaccine_name="Covaxin",
            lot_number="  LOT-99  ",
            manufacturer="  ZOTA  ",
        ),
        immunization_id="imm-id",
        patient_uri_ref="urn:uuid:patient-id",
    )
    self.assertEqual(imm_trimmed.lot_number.value, "LOT-99")
    self.assertEqual(imm_trimmed.manufacturer.display.value, "ZOTA")

  def test_create_immunization_missing_immunization(self):
    with self.assertRaises(ValueError):
      abdm_fhir_resource_converter.create_immunization(
          None, "imm-id", "urn:uuid:patient-id"
      )

  def test_create_immunization_occurrence_date_datetime_override(self):
    immunization = resources.Immunization(
        dosage="1",
        vaccine_name="Covishield",
        date=datetime.datetime(
            2026, 1, 1, 9, 0, tzinfo=datetime.timezone.utc
        ),
    )
    tz_ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    custom_dt = datetime.datetime(2026, 2, 1, 16, 0, tzinfo=tz_ist)
    imm = abdm_fhir_resource_converter.create_immunization(
        immunization=immunization,
        immunization_id="imm-id",
        patient_uri_ref="urn:uuid:patient-id",
        occurrence_date=custom_dt,
    )
    expected_us = int(
        datetime.datetime(
            2026, 2, 1, 10, 30, tzinfo=datetime.timezone.utc
        ).timestamp()
        * 1000000
    )
    self.assertEqual(imm.occurrence.date_time.value_us, expected_us)
    self.assertEqual(imm.occurrence.date_time.timezone, "UTC")

  def test_create_immunization_occurrence_date_date_override(self):
    immunization = resources.Immunization(
        dosage="1",
        vaccine_name="Covishield",
    )
    custom_date = datetime.date(2026, 3, 15)
    imm = abdm_fhir_resource_converter.create_immunization(
        immunization=immunization,
        immunization_id="imm-id",
        patient_uri_ref="urn:uuid:patient-id",
        occurrence_date=custom_date,
    )
    expected_us = int(
        datetime.datetime(2026, 3, 15, tzinfo=datetime.timezone.utc).timestamp()
        * 1000000
    )
    self.assertEqual(imm.occurrence.date_time.value_us, expected_us)


if __name__ == "__main__":
  absltest.main()
