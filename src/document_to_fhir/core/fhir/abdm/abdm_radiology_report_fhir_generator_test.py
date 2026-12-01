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
"""Tests for verifying ABDM FHIR generation for radiology reports."""

import datetime
import os
from unittest import mock
import uuid

from absl.testing import absltest

from google.fhir.r4.proto.core import codes_pb2
from google.fhir.r4.proto.core.resources import bundle_and_contained_resource_pb2
from google.fhir.r4 import json_format
from src.document_to_fhir.common.schema import resources
from src.document_to_fhir.common.schema.abdm import abdm_medical_documents
from src.document_to_fhir.common.schema.abdm import abdm_resources
from src.document_to_fhir.core.fhir import fhir_test_utils
from src.document_to_fhir.core.fhir.abdm import abdm_radiology_report_fhir_generator

TESTDATA_DIR = os.path.join(os.path.dirname(__file__), "data/radiology_report")


class AbdmRadiologyReportFhirGeneratorTest(
    absltest.TestCase,
):

  def _create_default_patient(self) -> resources.Patient:
    return resources.Patient(
        name="John Doe",
        identifiers=resources.PatientIdentifiers(mr="MR123"),
        dob=None,
        gender="male",
    )

  def _create_default_organization(
      self,
  ) -> resources.Organization[abdm_resources.AbdmOrganizationIdentifiers]:
    return resources.Organization[abdm_resources.AbdmOrganizationIdentifiers](
        name="General Hospital",
        identifiers=None,
        address=None,
        contact=None,
    )

  def test_generate_fhir_success(self):
    generator = (
        abdm_radiology_report_fhir_generator.AbdmRadiologyReportFhirGenerator()
    )

    patient_data = self._create_default_patient()
    practitioner_data = resources.Practitioner(
        name="Dr. Smith",
        identifiers=abdm_resources.AbdmPractitionerIdentifiers(md="MD123"),
    )
    org_data = self._create_default_organization()

    doc = abdm_medical_documents.AbdmRadiologyReport(
        patient=patient_data,
        practitioner=practitioner_data,
        service_provider=org_data,
        study_date=datetime.datetime(2026, 1, 1, 10, 0, 0),
        exams=[
            resources.RadiologyExam(
                exam_name="CT Brain",
                modality_type="CT",
                findings="No abnormalities detected.",
                conclusion="Normal CT Brain.",
            )
        ],
    )

    bundle = generator.generate_fhir(doc)

    self.assertIsInstance(bundle, bundle_and_contained_resource_pb2.Bundle)
    self.assertEqual(bundle.type.value, codes_pb2.BundleTypeCode.DOCUMENT)
    self.assertEqual(
        bundle.meta.profile[0].value,
        "https://nrces.in/ndhm/fhir/r4/StructureDefinition/DocumentBundle",
    )

    # Verify first entry is Composition
    self.assertTrue(bundle.entry[0].resource.HasField("composition"))
    composition = bundle.entry[0].resource.composition
    self.assertEqual(composition.title.value, "Diagnostic Report Record")
    self.assertEqual(
        composition.meta.profile[0].value,
        "https://nrces.in/ndhm/fhir/r4/StructureDefinition/DiagnosticReportRecord",
    )

    # Verify DiagnosticReport is present and has correct profile
    report = None
    for entry in bundle.entry:
      if entry.resource.HasField("diagnostic_report"):
        report = entry.resource.diagnostic_report
        break

    self.assertIsNotNone(report)
    self.assertEqual(
        report.meta.profile[0].value,
        "https://nrces.in/ndhm/fhir/r4/StructureDefinition/DiagnosticReportImaging",
    )
    self.assertEqual(report.code.text.value, "CT Brain")
    self.assertEqual(report.conclusion.value, "Normal CT Brain.")

    # Verify category: Radiology + modality service section.
    self.assertLen(report.category, 2)
    category_coding = report.category[0].coding[0]
    self.assertEqual(
        category_coding.system.value,
        "http://terminology.hl7.org/CodeSystem/v2-0074",
    )
    self.assertEqual(category_coding.code.value, "RAD")
    self.assertEqual(report.category[1].coding[0].code.value, "CT")

    # Verify the single exam Observation carries findings and impression.
    observations = [
        entry.resource.observation
        for entry in bundle.entry
        if entry.resource.HasField("observation")
    ]
    self.assertLen(observations, 1)
    self.assertEqual(
        [c.value.string_value.value for c in observations[0].component],
        ["No abnormalities detected.", "Normal CT Brain."],
    )
    self.assertEqual(
        report.result[0].uri.value, f"urn:uuid:{observations[0].id.value}"
    )

    # Verify Patient is present
    patient = None
    for entry in bundle.entry:
      if entry.resource.HasField("patient"):
        patient = entry.resource.patient
        break
    self.assertIsNotNone(patient)
    patient_ref = f"urn:uuid:{patient.id.value}"

    # Verify Practitioner is present
    practitioner = None
    for entry in bundle.entry:
      if entry.resource.HasField("practitioner"):
        practitioner = entry.resource.practitioner
        break
    self.assertIsNotNone(practitioner)
    self.assertEqual(practitioner.name[0].text.value, "Dr. Smith")
    practitioner_ref = f"urn:uuid:{practitioner.id.value}"

    # Verify Organization is present
    organization = None
    for entry in bundle.entry:
      if entry.resource.HasField("organization"):
        organization = entry.resource.organization
        break
    self.assertIsNotNone(organization)
    self.assertEqual(organization.name.value, "General Hospital")
    organization_ref = f"urn:uuid:{organization.id.value}"

    # Verify Encounter is present and has correct references
    encounter = None
    for entry in bundle.entry:
      if entry.resource.HasField("encounter"):
        encounter = entry.resource.encounter
        break
    self.assertIsNotNone(encounter)
    self.assertEqual(encounter.subject.uri.value, patient_ref)
    self.assertEqual(
        encounter.participant[0].individual.uri.value, practitioner_ref
    )
    self.assertEqual(encounter.service_provider.uri.value, organization_ref)

    # Verify encounter period start matches study_date
    assert doc.study_date is not None
    expected_study_date_us = int(doc.study_date.timestamp() * 1_000_000)
    self.assertEqual(encounter.period.start.value_us, expected_study_date_us)

    # Verify Composition Author
    self.assertLen(composition.author, 1)
    self.assertEqual(composition.author[0].uri.value, practitioner_ref)

    # Verify Bundle ID and Identifier
    self.assertTrue(bundle.id.value)
    self.assertTrue(bundle.identifier.value.value)
    self.assertEqual(bundle.id.value, bundle.identifier.value.value)

  def test_generate_fhir_with_loinc_and_modality_subtype(self):
    generator = (
        abdm_radiology_report_fhir_generator.AbdmRadiologyReportFhirGenerator()
    )

    patient_data = self._create_default_patient()
    org_data = self._create_default_organization()

    doc = abdm_medical_documents.AbdmRadiologyReport(
        patient=patient_data,
        practitioner=None,
        service_provider=org_data,
        study_date=datetime.datetime(2026, 1, 1, 10, 0, 0),
        exams=[
            resources.RadiologyExam(
                exam_name="CTA Brain",
                modality_type="CT",
                modality_subtype="Angio",
                region_imaged="Head",
                contrast_used="W contrast",
                procedure_loinc_code="82692-5",
                procedure_loinc_common_name="CT Head and Neck WO contrast",
                findings="No abnormalities detected.",
                conclusion="Normal CTA Brain.",
            )
        ],
    )

    bundle = generator.generate_fhir(doc)

    report = None
    for entry in bundle.entry:
      if entry.resource.HasField("diagnostic_report"):
        report = entry.resource.diagnostic_report
        break

    self.assertIsNotNone(report)
    self.assertEqual(report.code.text.value, "CTA Brain")
    self.assertLen(report.code.coding, 1)
    self.assertEqual(report.code.coding[0].system.value, "http://loinc.org")
    self.assertEqual(report.code.coding[0].code.value, "82692-5")
    self.assertEqual(
        report.code.coding[0].display.value,
        "CT Head and Neck WO contrast",
    )
    self.assertEqual(report.category[1].text.value, "CT Angio")

  def test_generate_fhir_with_loinc_no_common_name(self):
    generator = (
        abdm_radiology_report_fhir_generator.AbdmRadiologyReportFhirGenerator()
    )

    patient_data = self._create_default_patient()
    org_data = self._create_default_organization()

    doc = abdm_medical_documents.AbdmRadiologyReport(
        patient=patient_data,
        practitioner=None,
        service_provider=org_data,
        study_date=datetime.datetime(2026, 1, 1, 10, 0, 0),
        exams=[
            resources.RadiologyExam(
                exam_name="CT Brain",
                modality_type="CT",
                modality_subtype=None,
                region_imaged="Head",
                contrast_used=None,
                procedure_loinc_code="82692-5",
                procedure_loinc_common_name=None,
                findings="Normal.",
                conclusion="Normal.",
            )
        ],
    )

    bundle = generator.generate_fhir(doc)

    report = None
    for entry in bundle.entry:
      if entry.resource.HasField("diagnostic_report"):
        report = entry.resource.diagnostic_report
        break

    self.assertIsNotNone(report)
    self.assertEqual(report.code.text.value, "CT Brain")
    self.assertLen(report.code.coding, 1)
    self.assertEqual(report.code.coding[0].system.value, "http://loinc.org")
    self.assertEqual(report.code.coding[0].code.value, "82692-5")
    self.assertEqual(
        report.code.coding[0].display.value,
        "CT Brain",
    )
    self.assertEqual(report.category[1].text.value, "CT")

  def test_generate_fhir_missing_study_date_date_fallback(self):
    fixed_time = datetime.datetime(
        2026, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc
    )

    class MockDateTime(datetime.datetime):

      @classmethod
      def now(cls, tz=None):
        return fixed_time

    patient_data = self._create_default_patient()
    org_data = self._create_default_organization()
    doc = abdm_medical_documents.AbdmRadiologyReport(
        patient=patient_data,
        practitioner=None,
        service_provider=org_data,
        study_date=None,
        exams=[resources.RadiologyExam(exam_name="Chest X-Ray")],
    )

    generator = (
        abdm_radiology_report_fhir_generator.AbdmRadiologyReportFhirGenerator()
    )

    with mock.patch.object(
        abdm_radiology_report_fhir_generator.datetime, "datetime", MockDateTime
    ):
      bundle = generator.generate_fhir(doc)

    comp = bundle.entry[0].resource.composition
    expected_us = int(fixed_time.timestamp() * 1_000_000)
    self.assertEqual(comp.date.value_us, expected_us)
    self.assertEqual(comp.date.timezone, "UTC")

  def test_generate_fhir_multi_region_radiology_report(self):
    generator = (
        abdm_radiology_report_fhir_generator.AbdmRadiologyReportFhirGenerator()
    )

    patient_data = self._create_default_patient()
    practitioner_data = resources.Practitioner(
        name="Dr. Smith",
        identifiers=abdm_resources.AbdmPractitionerIdentifiers(md="MD123"),
    )
    org_data = self._create_default_organization()

    doc = abdm_medical_documents.AbdmRadiologyReport(
        patient=patient_data,
        practitioner=practitioner_data,
        service_provider=org_data,
        study_date=datetime.datetime(2026, 1, 1, 10, 0, 0),
        exams=[
            resources.RadiologyExam(
                exam_name="Thoracic spine",
                modality_type="XR",
                region_imaged="Thoracic spine",
                view_type="2 Views",
                procedure_loinc_code="37905-7",
                procedure_loinc_common_name="XR Thoracic spine 2 Views",
                findings=(
                    "Multiple radiographic views demonstrate no radiographic"
                    " evidence for acute fracture, dislocation or focal soft"
                    " tissue abnormality."
                ),
                conclusion=(
                    "No acute fracture. There is diffuse thoracic disc"
                    " degeneration and spondylosis."
                ),
            ),
            resources.RadiologyExam(
                exam_name="Left RIBS",
                modality_type="XR",
                region_imaged="Ribs",
                view_type="3 Views",
                laterality="Left",
                procedure_loinc_code="36314-3",
                procedure_loinc_common_name="XR Ribs - left 3 Views",
                findings=(
                    "Multiple radiographic views of the ribs fail to reveal"
                    " evidence for displaced fracture, dislocation or focal"
                    " soft tissue pathology."
                ),
                conclusion=(
                    "No evidence for a displaced fracture. Images are less"
                    " than ideal and if there is further concern a bone scan"
                    " might be considered."
                ),
            ),
            resources.RadiologyExam(
                exam_name="Lumbar spine",
                modality_type="XR",
                region_imaged="Lumbar spine",
                view_type="3 Views",
                procedure_loinc_code="30775-1",
                procedure_loinc_common_name="XR Lumbar spine 3 Views",
                findings=(
                    "There is diffuse degenerative disc disease without"
                    " evidence for fracture or dislocation. There is"
                    " levoscoliosis."
                ),
                conclusion=(
                    "Diffuse degenerative disc disease with levoscoliosis."
                    " There does not appear to be substantive interval change"
                    " from a prior study."
                ),
            ),
        ],
    )

    bundle = generator.generate_fhir(doc)

    generated_fhir_string = json_format.print_fhir_to_json_string(bundle)
    generated_fhir_dict = json_format.load_json(generated_fhir_string)
    fhir_test_utils.assert_fhir_references_valid(self, generated_fhir_dict)

    observations = [
        entry.resource.observation
        for entry in bundle.entry
        if entry.resource.HasField("observation")
    ]
    self.assertLen(observations, 3)

    self.assertEqual(observations[0].code.coding[0].code.value, "37905-7")
    self.assertEqual(observations[0].code.text.value, "Thoracic spine")
    self.assertEqual(observations[0].body_site.text.value, "Thoracic spine")
    self.assertEqual(
        [c.code.coding[0].code.value for c in observations[0].component],
        ["18782-3", "19005-8"],
    )
    self.assertStartsWith(
        observations[0].component[0].value.string_value.value,
        "Multiple radiographic views demonstrate",
    )
    self.assertStartsWith(
        observations[0].component[1].value.string_value.value,
        "No acute fracture.",
    )

    self.assertEqual(observations[1].code.coding[0].code.value, "36314-3")
    self.assertEqual(observations[1].code.text.value, "Left RIBS")
    self.assertEqual(observations[1].body_site.text.value, "Left Ribs")

    self.assertEqual(observations[2].code.coding[0].code.value, "30775-1")
    self.assertEqual(observations[2].code.text.value, "Lumbar spine")
    self.assertEqual(observations[2].body_site.text.value, "Lumbar spine")

    report = next(
        entry.resource.diagnostic_report
        for entry in bundle.entry
        if entry.resource.HasField("diagnostic_report")
    )
    self.assertLen(report.result, 3)
    self.assertEqual(
        [r.uri.value for r in report.result],
        [f"urn:uuid:{obs.id.value}" for obs in observations],
    )
    # Multi-exam report uses the generic imaging study code; per-exam
    # procedure codes live on the Observations.
    self.assertEqual(
        [c.code.value for c in report.code.coding], ["18748-4"]
    )
    self.assertEqual(
        report.code.text.value, "Thoracic spine, Left RIBS, Lumbar spine"
    )
    self.assertEqual(
        [c.coding[0].code.value for c in report.category], ["RAD", "RX"]
    )
    conclusion_lines = report.conclusion.value.split("\n")
    self.assertLen(conclusion_lines, 3)
    self.assertStartsWith(conclusion_lines[0], "Thoracic spine: No acute")
    self.assertStartsWith(conclusion_lines[1], "Left RIBS: No evidence")
    self.assertStartsWith(conclusion_lines[2], "Lumbar spine: Diffuse")
    self.assertNotIn("Findings:", report.conclusion.value)


if __name__ == "__main__":
  absltest.main()
