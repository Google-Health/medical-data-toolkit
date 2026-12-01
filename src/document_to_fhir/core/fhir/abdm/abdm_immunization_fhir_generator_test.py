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
import datetime
import json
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
from src.document_to_fhir.core.fhir.abdm import abdm_immunization_fhir_generator

TESTDATA_DIR = os.path.join(os.path.dirname(__file__), "data/immunization")


class AbdmImmunizationFhirGeneratorTest(
    absltest.TestCase,
):

  def test_generate_fhir(self):
    generator = abdm_immunization_fhir_generator.AbdmImmunizationFhirGenerator()

    patient_data = resources.Patient(
        name="Jane Doe",
        identifiers=resources.PatientIdentifiers(mr="MR456"),
    )
    practitioner_data = resources.Practitioner(
        name="Dr. Patel",
        identifiers=abdm_resources.AbdmPractitionerIdentifiers(md="MD456"),
    )
    org_data = resources.Organization(name="City Hospital")
    imm_1 = resources.Immunization(
        dosage_reason="First dose",
        dosage="1",
        vaccine_name="Covaxin",
        date=datetime.datetime(
            2026, 1, 15, 14, 30, tzinfo=datetime.timezone.utc
        ),
        patient_type=resources.PatientType.ADULT,
        lot_number="LOT-2026-01",
        manufacturer="Bharat Biotech",
        vaccine_code="1119349007",
    )
    imm_2 = resources.Immunization(
        dosage_reason="Booster dose",
        dosage="booster",
        vaccine_name="Polio Vaccine",
        date=datetime.datetime(
            2026, 2, 1, 9, 15, tzinfo=datetime.timezone.utc
        ),
        patient_type=resources.PatientType.ADULT,
        lot_number="LOT-2026-02",
        manufacturer="Serum Institute of India",
    )

    doc = abdm_medical_documents.AbdmImmunizationRecord(
        patient=patient_data,
        practitioner=practitioner_data,
        service_provider=org_data,
        immunizations=[imm_1, imm_2],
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
    self.assertEqual(composition.title.value, "Immunization record")
    self.assertEqual(
        composition.meta.profile[0].value,
        "https://nrces.in/ndhm/fhir/r4/StructureDefinition/ImmunizationRecord",
    )
    self.assertEqual(
        composition.type.coding[0].system.value,
        "http://snomed.info/sct",
    )
    self.assertEqual(
        composition.type.coding[0].code.value,
        "41000179103",
    )
    self.assertEqual(
        composition.type.coding[0].display.value,
        "Immunization record",
    )

    # Verify composition section
    self.assertLen(composition.section, 1)
    self.assertEqual(composition.section[0].title.value, "Immunization record")
    self.assertLen(composition.section[0].entry, 2)
    self.assertEqual(composition.section[0].entry[0].type.value, "Immunization")
    self.assertEqual(composition.section[0].entry[1].type.value, "Immunization")

    # Verify Immunization entries are present
    imm_entries = [
        e for e in bundle.entry if e.resource.HasField("immunization")
    ]
    self.assertLen(imm_entries, 2)
    self.assertEqual(
        imm_entries[0].resource.immunization.vaccine_code.text.value,
        "Covaxin",
    )
    self.assertEqual(
        imm_entries[0].resource.immunization.lot_number.value,
        "LOT-2026-01",
    )
    self.assertEqual(
        imm_entries[0].resource.immunization.manufacturer.display.value,
        "Bharat Biotech",
    )
    self.assertEqual(
        imm_entries[1].resource.immunization.vaccine_code.text.value,
        "Polio Vaccine",
    )
    self.assertEqual(
        imm_entries[1].resource.immunization.lot_number.value,
        "LOT-2026-02",
    )
    self.assertEqual(
        imm_entries[1].resource.immunization.manufacturer.display.value,
        "Serum Institute of India",
    )

    # Verify bundle resource ordering: Composition, Patient, Practitioner,
    # Organization, Encounter, Immunizations
    entry_types = [
        e.resource.WhichOneof("oneof_resource") for e in bundle.entry
    ]
    self.assertEqual(
        entry_types,
        [
            "composition",
            "patient",
            "practitioner",
            "organization",
            "encounter",
            "immunization",
            "immunization",
        ],
    )

  def test_generate_fhir_missing_patient(self):
    generator = abdm_immunization_fhir_generator.AbdmImmunizationFhirGenerator()
    doc = abdm_medical_documents.AbdmImmunizationRecord.model_construct(
        patient=None,
        immunizations=[],
    )
    with self.assertRaises(ValueError):
      generator.generate_fhir(doc)

  def test_generate_fhir_invalid_type(self):
    generator = abdm_immunization_fhir_generator.AbdmImmunizationFhirGenerator()
    with self.assertRaises(TypeError):
      generator.generate_fhir(mock.MagicMock())

  def test_generate_fhir_missing_date_fallback(self):
    generator = abdm_immunization_fhir_generator.AbdmImmunizationFhirGenerator()
    patient_data = resources.Patient(name="Jane Doe")
    imm = resources.Immunization(
        vaccine_name="BCG",
        dosage="1",
    )
    doc = abdm_medical_documents.AbdmImmunizationRecord(
        patient=patient_data,
        immunizations=[imm],
    )
    bundle = generator.generate_fhir(doc)
    self.assertTrue(bundle.entry[0].resource.HasField("composition"))
    self.assertTrue(bundle.entry[0].resource.composition.HasField("date"))

  def test_generate_fhir_missing_practitioner_author_fallback(self):
    generator = abdm_immunization_fhir_generator.AbdmImmunizationFhirGenerator()
    patient_data = resources.Patient(name="Jane Doe")
    org_data = resources.Organization(name="City Hospital")
    doc = abdm_medical_documents.AbdmImmunizationRecord(
        patient=patient_data,
        practitioner=None,
        service_provider=org_data,
        immunizations=[],
    )
    bundle = generator.generate_fhir(doc)
    composition = bundle.entry[0].resource.composition
    self.assertLen(composition.author, 1)
    self.assertEqual(
        composition.author[0].uri.value,
        f"urn:uuid:{bundle.entry[2].resource.organization.id.value}",
    )

  def test_generate_fhir_no_practitioner_no_organization(self):
    generator = abdm_immunization_fhir_generator.AbdmImmunizationFhirGenerator()
    patient_data = resources.Patient(name="Jane Doe")
    doc = abdm_medical_documents.AbdmImmunizationRecord(
        patient=patient_data,
        practitioner=None,
        service_provider=None,
        immunizations=[],
    )
    bundle = generator.generate_fhir(doc)
    composition = bundle.entry[0].resource.composition
    self.assertEmpty(composition.author)

  def test_generate_fhir_preserves_datetime_offset_and_vaccine_metadata(self):
    generator = abdm_immunization_fhir_generator.AbdmImmunizationFhirGenerator()
    tz_ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    patient_data = resources.Patient(name="Jane Doe")
    imm = resources.Immunization(
        vaccine_name="Covaxin",
        date=datetime.datetime(2026, 6, 25, 18, 27, tzinfo=tz_ist),
        lot_number="AA-0987",
        manufacturer="ZOTA",
        dosage="1",
    )
    doc = abdm_medical_documents.AbdmImmunizationRecord(
        patient=patient_data,
        immunizations=[imm],
    )

    bundle = generator.generate_fhir(doc)

    expected_us = int(
        datetime.datetime(
            2026, 6, 25, 12, 57, tzinfo=datetime.timezone.utc
        ).timestamp()
        * 1000000
    )
    composition = bundle.entry[0].resource.composition
    self.assertEqual(composition.date.value_us, expected_us)
    self.assertEqual(composition.date.timezone, "UTC")

    encounter = next(
        e.resource.encounter
        for e in bundle.entry
        if e.resource.HasField("encounter")
    )
    self.assertEqual(encounter.period.start.value_us, expected_us)
    self.assertEqual(encounter.period.start.timezone, "UTC")

    imm_fhir = next(
        e.resource.immunization
        for e in bundle.entry
        if e.resource.HasField("immunization")
    )
    self.assertEqual(imm_fhir.occurrence.date_time.value_us, expected_us)
    self.assertEqual(imm_fhir.occurrence.date_time.timezone, "UTC")
    self.assertEqual(imm_fhir.lot_number.value, "AA-0987")
    self.assertEqual(imm_fhir.manufacturer.display.value, "ZOTA")

    fhir_json_str = json_format.print_fhir_to_json_string(bundle)
    fhir_dict = json_format.load_json(fhir_json_str)
    fhir_test_utils.assert_fhir_references_valid(self, fhir_dict)


if __name__ == "__main__":
  absltest.main()
