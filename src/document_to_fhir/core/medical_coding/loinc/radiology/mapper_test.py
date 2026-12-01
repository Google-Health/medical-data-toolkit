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
"""Unit tests for RSNA Playbook Radiology LOINC query engine."""

from absl.testing import absltest
from absl.testing import parameterized

from src.document_to_fhir.common.schema import medical_documents
from src.document_to_fhir.common.schema import resources
from src.document_to_fhir.core.medical_coding.loinc.radiology import config
from src.document_to_fhir.core.medical_coding.loinc.radiology import mappings
from src.document_to_fhir.core.medical_coding.loinc.radiology import query as rsna_mapper

# Test dataset fixture simulating precomputed RSNA Playbook records
TEST_RECORDS = [
    {
        config.FIELD_LOINC_NUM: "24627-2",
        config.FIELD_LONG_COMMON_NAME: "XR Chest PA and Lateral",
        config.FIELD_MODALITY_TYPE: "XR",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Chest",
        config.FIELD_CONTRAST_USED: "WO contrast",
        config.FIELD_VIEW_TYPE: "PA and Lateral",
        config.FIELD_LATERALITY: "",
        config.FIELD_SEARCH_TEXT: "xr chest pa and lateral",
    },
    {
        config.FIELD_LOINC_NUM: "30745-4",
        config.FIELD_LONG_COMMON_NAME: "XR Chest PA",
        config.FIELD_MODALITY_TYPE: "XR",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Chest",
        config.FIELD_CONTRAST_USED: "WO contrast",
        config.FIELD_VIEW_TYPE: "PA",
        config.FIELD_LATERALITY: "",
        config.FIELD_SEARCH_TEXT: "xr chest pa",
    },
    {
        config.FIELD_LOINC_NUM: "30746-2",
        config.FIELD_LONG_COMMON_NAME: "XR Chest AP",
        config.FIELD_MODALITY_TYPE: "XR",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Chest",
        config.FIELD_CONTRAST_USED: "WO contrast",
        config.FIELD_VIEW_TYPE: "AP",
        config.FIELD_LATERALITY: "",
        config.FIELD_SEARCH_TEXT: "xr chest ap",
    },
    {
        config.FIELD_LOINC_NUM: "24628-0",
        config.FIELD_LONG_COMMON_NAME: "XR Chest Lordotic",
        config.FIELD_MODALITY_TYPE: "XR",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Chest",
        config.FIELD_CONTRAST_USED: "WO contrast",
        config.FIELD_VIEW_TYPE: "Lordotic",
        config.FIELD_LATERALITY: "",
        config.FIELD_SEARCH_TEXT: "xr chest lordotic",
    },
    {
        config.FIELD_LOINC_NUM: "30932-8",
        config.FIELD_LONG_COMMON_NAME: "CT Chest with contrast",
        config.FIELD_MODALITY_TYPE: "CT",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Chest",
        config.FIELD_CONTRAST_USED: "W contrast",
        config.FIELD_VIEW_TYPE: "",
        config.FIELD_LATERALITY: "",
        config.FIELD_SEARCH_TEXT: "ct chest with contrast",
    },
    {
        config.FIELD_LOINC_NUM: "30934-4",
        config.FIELD_LONG_COMMON_NAME: "CT Chest without contrast",
        config.FIELD_MODALITY_TYPE: "CT",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Chest",
        config.FIELD_CONTRAST_USED: "WO contrast",
        config.FIELD_VIEW_TYPE: "",
        config.FIELD_LATERALITY: "",
        config.FIELD_SEARCH_TEXT: "ct chest without contrast",
    },
    {
        config.FIELD_LOINC_NUM: "24725-4",
        config.FIELD_LONG_COMMON_NAME: "CT Head without contrast",
        config.FIELD_MODALITY_TYPE: "CT",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Head",
        config.FIELD_CONTRAST_USED: "WO contrast",
        config.FIELD_VIEW_TYPE: "",
        config.FIELD_LATERALITY: "",
        config.FIELD_SEARCH_TEXT: "ct head without contrast",
    },
    {
        config.FIELD_LOINC_NUM: "103898-3",
        config.FIELD_LONG_COMMON_NAME: "CTA Head and Neck with contrast",
        config.FIELD_MODALITY_TYPE: "CT",
        config.FIELD_MODALITY_SUBTYPE: "Angio",
        config.FIELD_REGION_IMAGED: "Head",
        config.FIELD_CONTRAST_USED: "W contrast",
        config.FIELD_VIEW_TYPE: "",
        config.FIELD_LATERALITY: "",
        config.FIELD_SEARCH_TEXT: (
            "cta head and neck with contrast ct angio head"
        ),
    },
    {
        config.FIELD_LOINC_NUM: "24629-8",
        config.FIELD_LONG_COMMON_NAME: "MRI Brain without contrast",
        config.FIELD_MODALITY_TYPE: "MR",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Brain",
        config.FIELD_CONTRAST_USED: "WO contrast",
        config.FIELD_VIEW_TYPE: "",
        config.FIELD_LATERALITY: "",
        config.FIELD_SEARCH_TEXT: "mri brain without contrast mr brain",
    },
    {
        config.FIELD_LOINC_NUM: "24882-3",
        config.FIELD_LONG_COMMON_NAME: "XR Knee Left AP and Lateral",
        config.FIELD_MODALITY_TYPE: "XR",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Knee",
        config.FIELD_CONTRAST_USED: "WO contrast",
        config.FIELD_VIEW_TYPE: "PA and Lateral",
        config.FIELD_LATERALITY: "Left",
        config.FIELD_SEARCH_TEXT: "xr knee left ap and lateral",
    },
    {
        config.FIELD_LOINC_NUM: "103912-2",
        config.FIELD_LONG_COMMON_NAME: "CT Cervical spine without contrast",
        config.FIELD_MODALITY_TYPE: "CT",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Spine Cervical",
        config.FIELD_CONTRAST_USED: "WO contrast",
        config.FIELD_VIEW_TYPE: "",
        config.FIELD_LATERALITY: "",
        config.FIELD_SEARCH_TEXT: (
            "ct cervical spine without contrast ct spine cervical wo contrast"
        ),
    },
    {
        config.FIELD_LOINC_NUM: "24958-1",
        config.FIELD_LONG_COMMON_NAME: "XR Wrist 2 Views",
        config.FIELD_MODALITY_TYPE: "XR",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Extremity upper Wrist",
        config.FIELD_CONTRAST_USED: "WO contrast",
        config.FIELD_VIEW_TYPE: "PA and Lateral",
        config.FIELD_LATERALITY: "",
        config.FIELD_SEARCH_TEXT: "xr wrist 2 views xr extremity upper wrist",
    },
    {
        config.FIELD_LOINC_NUM: "37905-7",
        config.FIELD_LONG_COMMON_NAME: "XR Thoracic spine 2 Views",
        config.FIELD_MODALITY_TYPE: "XR",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Chest Spine.thoracic",
        config.FIELD_CONTRAST_USED: "",
        config.FIELD_VIEW_TYPE: "Views 2",
        config.FIELD_LATERALITY: "",
        config.FIELD_SEARCH_TEXT: (
            "xr thoracic spine 2 views xr chest spine thoracic views 2"
        ),
    },
    {
        config.FIELD_LOINC_NUM: "36314-3",
        config.FIELD_LONG_COMMON_NAME: "XR Ribs - left 3 Views",
        config.FIELD_MODALITY_TYPE: "XR",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Chest Ribs",
        config.FIELD_CONTRAST_USED: "",
        config.FIELD_VIEW_TYPE: "Views 3",
        config.FIELD_LATERALITY: "Left",
        config.FIELD_SEARCH_TEXT: (
            "xr ribs left 3 views xr chest ribs views 3 left"
        ),
    },
    {
        config.FIELD_LOINC_NUM: "30775-1",
        config.FIELD_LONG_COMMON_NAME: "XR Lumbar spine 3 Views",
        config.FIELD_MODALITY_TYPE: "XR",
        config.FIELD_MODALITY_SUBTYPE: "",
        config.FIELD_REGION_IMAGED: "Abdomen Spine.lumbar",
        config.FIELD_CONTRAST_USED: "",
        config.FIELD_VIEW_TYPE: "Views 3",
        config.FIELD_LATERALITY: "",
        config.FIELD_SEARCH_TEXT: (
            "xr lumbar spine 3 views xr abdomen spine lumbar views 3"
        ),
    },
]


class RsnaPlaybookQueryEngineTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.query_engine = rsna_mapper.RsnaPlaybookQueryEngine(TEST_RECORDS)

  @parameterized.named_parameters(
      dict(
          testcase_name="exact_tuple_match_ct_chest",
          report_fields={
              "exam_name": "CT Chest with contrast",
              "modality_type": "CT",
              "region_imaged": "Chest",
              "contrast_used": "W contrast",
              "findings": "Lungs are clear without focal consolidation.",
              "conclusion": "Normal CT examination of the chest.",
          },
          expected_loinc="30932-8",
          expected_common_name="CT Chest with contrast",
      ),
      dict(
          testcase_name="xr_view_type_matching_pa_and_lateral",
          report_fields={
              "exam_name": "Chest X-Ray PA and Lateral View",
              "modality_type": "XR",
              "region_imaged": "Chest",
              "view_type": "PA and Lateral",
          },
          expected_loinc="24627-2",
          expected_common_name="XR Chest PA and Lateral",
      ),
      dict(
          testcase_name="xr_view_type_matching_pa_only",
          report_fields={
              "exam_name": "Chest X-Ray PA View",
              "modality_type": "XR",
              "region_imaged": "Chest",
              "view_type": "PA",
          },
          expected_loinc="30745-4",
          expected_common_name="XR Chest PA",
      ),
      dict(
          testcase_name="xr_view_type_partial_match_record_view_in_query_view",
          report_fields={
              "exam_name": "Chest X-Ray Lordotic View",
              "modality_type": "XR",
              "region_imaged": "Chest",
              "view_type": "Lordotic View",
          },
          expected_loinc="24628-0",
          expected_common_name="XR Chest Lordotic",
      ),
      dict(
          testcase_name="laterality_match_xr_knee",
          report_fields={
              "exam_name": "XR Left Knee AP and Lateral",
              "modality_type": "XR",
              "region_imaged": "Knee",
              "contrast_used": "WO contrast",
              "view_type": "PA and Lateral",
              "laterality": "Left",
          },
          expected_loinc="24882-3",
          expected_common_name="XR Knee Left AP and Lateral",
      ),
      dict(
          testcase_name="preserves_existing_loinc_codes",
          report_fields={
              "exam_name": "CT Head without contrast",
              "modality_type": "CT",
              "region_imaged": "Head",
              "procedure_loinc_code": "CUSTOM-123",
              "findings": "Findings text",
              "conclusion": "Impression text",
          },
          expected_loinc="CUSTOM-123",
          expected_common_name=None,
      ),
      dict(
          testcase_name="unstandardized_modality_matching",
          report_fields={
              "exam_name": "Magnetic Resonance Img of Brain",
              "modality_type": "Magnetic Resonance Img",
              "region_imaged": "Brain",
              "contrast_used": "without contrast",
          },
          expected_loinc="24629-8",
          expected_common_name="MRI Brain without contrast",
      ),
      dict(
          testcase_name="modality_type_only_maps_to_standard_code",
          report_fields={
              "exam_name": "CT Head without contrast",
              "modality_type": "CT",
              "modality_subtype": None,
              "region_imaged": "Head",
              "contrast_used": "WO contrast",
          },
          expected_loinc="24725-4",
          expected_common_name="CT Head without contrast",
      ),
      dict(
          testcase_name="modality_type_and_subtype_maps_to_specialized_code",
          report_fields={
              "exam_name": "CTA Head and Neck with contrast",
              "modality_type": "CT",
              "modality_subtype": "Angio",
              "region_imaged": "Head",
              "contrast_used": "W contrast",
          },
          expected_loinc="103898-3",
          expected_common_name="CTA Head and Neck with contrast",
      ),
      dict(
          testcase_name="combined_region_and_focus_matching_cervical_spine",
          report_fields={
              "exam_name": "CT Cervical Spine without contrast",
              "modality_type": "CT",
              "region_imaged": "Cervical Spine",
              "contrast_used": "without contrast",
          },
          expected_loinc="103912-2",
          expected_common_name="CT Cervical spine without contrast",
      ),
      dict(
          testcase_name="combined_region_and_focus_matching_wrist",
          report_fields={
              "exam_name": "XR Wrist 2 Views",
              "modality_type": "XR",
              "region_imaged": "Wrist",
              "view_type": "2 Views",
          },
          expected_loinc="24958-1",
          expected_common_name="XR Wrist 2 Views",
      ),
      dict(
          testcase_name=(
              "similarity_score_matches_when_contrast_and_view_omitted"
          ),
          report_fields={
              "exam_name": "CT Chest examination with contrast",
              "modality_type": "CT",
              "region_imaged": "Chest",
          },
          expected_loinc="30932-8",
          expected_common_name="CT Chest with contrast",
      ),
      dict(
          testcase_name="similarity_score_filters_candidates_by_modality_type",
          report_fields={
              "exam_name": "XR Chest PA and Lateral view",
              "modality_type": "CT",
              "region_imaged": "Chest",
          },
          expected_loinc="30932-8",
          expected_common_name="CT Chest with contrast",
      ),
      dict(
          testcase_name=(
              "similarity_score_filters_candidates_by_modality_subtype"
          ),
          report_fields={
              "exam_name": "CT Head without contrast scan",
              "modality_type": "CT",
              "modality_subtype": "Angio",
              "region_imaged": "Head",
          },
          expected_loinc="103898-3",
          expected_common_name="CTA Head and Neck with contrast",
      ),
      dict(
          testcase_name="similarity_score_filters_candidates_by_region",
          report_fields={
              "exam_name": "XR Chest PA and Lateral",
              "modality_type": "XR",
              "region_imaged": "Knee",
          },
          expected_loinc="24882-3",
          expected_common_name="XR Knee Left AP and Lateral",
      ),
  )
  def test_map_exam(
      self,
      report_fields: dict[str, str | None],
      expected_loinc: str,
      expected_common_name: str | None = None,
  ):
    exam = resources.RadiologyExam(**report_fields)
    self.query_engine.map_exam(exam)

    self.assertEqual(exam.procedure_loinc_code, expected_loinc)
    if expected_common_name is not None:
      self.assertEqual(exam.procedure_loinc_common_name, expected_common_name)

  def test_map_report_with_multiple_regional_exams(self):
    report = medical_documents.RadiologyReport(
        patient=resources.Patient(name="Test Patient"),
        exams=[
            resources.RadiologyExam(
                exam_name="Thoracic spine",
                modality_type="XR",
                region_imaged="Thoracic spine",
                view_type="2 Views",
                findings=(
                    "Multiple radiographic views demonstrate no radiographic"
                    " evidence for acute fracture."
                ),
                conclusion=(
                    "No acute fracture. Diffuse thoracic disc degeneration."
                ),
            ),
            resources.RadiologyExam(
                exam_name="Left RIBS",
                modality_type="XR",
                region_imaged="Ribs",
                view_type="3 Views",
                laterality="Left",
                findings=(
                    "Multiple radiographic views of the ribs fail to reveal"
                    " evidence for displaced fracture."
                ),
                conclusion="No evidence for a displaced fracture.",
            ),
            resources.RadiologyExam(
                exam_name="Lumbar spine",
                modality_type="XR",
                region_imaged="Lumbar spine",
                view_type="3 Views",
                findings="Diffuse degenerative disc disease.",
                conclusion=(
                    "Diffuse degenerative disc disease with levoscoliosis."
                ),
            ),
        ],
    )
    self.query_engine.map_report(report)

    self.assertEqual(report.exams[0].procedure_loinc_code, "37905-7")
    self.assertEqual(
        report.exams[0].procedure_loinc_common_name,
        "XR Thoracic spine 2 Views",
    )
    self.assertEqual(report.exams[1].procedure_loinc_code, "36314-3")
    self.assertEqual(
        report.exams[1].procedure_loinc_common_name,
        "XR Ribs - left 3 Views",
    )
    self.assertEqual(report.exams[2].procedure_loinc_code, "30775-1")
    self.assertEqual(
        report.exams[2].procedure_loinc_common_name,
        "XR Lumbar spine 3 Views",
    )

  @parameterized.parameters(
      ("CTA", "CT"),
      ("CT", "CT"),
      ("Computed Tomography", "CT"),
      ("cat scan", "CT"),
      ("MRA", "MR"),
      ("MRV", "MR"),
      ("fMRI", "MR"),
      ("Magnetic Resonance Imaging", "MR"),
      ("Chest X-Ray", "XR"),
      ("plain film", "XR"),
      ("CR", "XR"),
      ("PET/CT", "PT+CT"),
      ("PET", "PT"),
      ("Ultrasound", "US"),
      ("USG", "US"),
      ("DBT", "MG"),
      ("Mammogram", "MG"),
      ("", ""),
      (None, ""),
  )
  def test_normalize_attribute_modality_type(self, raw_input, expected):
    self.assertEqual(
        rsna_mapper.normalize_attribute(raw_input, mappings.MODALITY_PATTERNS),
        expected,
    )

  @parameterized.parameters(
      ("Angio", "Angio"),
      ("Angiography", "Angio"),
      ("Venography", "Angio"),
      ("CTA", "Angio"),
      ("MRA", "Angio"),
      ("Doppler", "Doppler"),
      ("Color Doppler", "Doppler"),
      ("Duplex", "Doppler"),
      ("Tomosynthesis", "tomosynthesis"),
      ("DBT", "tomosynthesis"),
      ("3D Mammogram", "tomosynthesis"),
      ("SPECT", "SPECT"),
      ("Single Photon", "SPECT"),
      ("Portable", "Portable"),
      ("Bedside", "Portable"),
      ("Functional", "Functional"),
      ("fMRI", "Functional"),
      ("Spectroscopy", "Spectroscopy"),
      ("MRS", "Spectroscopy"),
      ("Elastography", "Elastography"),
      ("", ""),
      (None, ""),
  )
  def test_normalize_attribute_modality_subtype(self, raw_input, expected):
    self.assertEqual(
        rsna_mapper.normalize_attribute(
            raw_input, mappings.MODALITY_SUBTYPE_PATTERNS
        ),
        expected,
    )

  def test_match_procedure_without_region_overlap_returns_none(self):
    loinc_num, loinc_name = self.query_engine.match_procedure(
        modality_type="MR",
        modality_subtype=None,
        region_imaged="Knee",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="MRI of the knee",
    )

    self.assertIsNone(loinc_num)
    self.assertIsNone(loinc_name)

  def test_match_procedure_without_modality_returns_none(self):
    loinc_num, _ = self.query_engine.match_procedure(
        modality_type=None,
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="Chest",
    )

    self.assertIsNone(loinc_num)

  def test_match_procedure_without_region_returns_none(self):
    loinc_num, loinc_name = self.query_engine.match_procedure(
        modality_type="CT",
        modality_subtype=None,
        region_imaged=None,
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="CT",
    )

    self.assertIsNone(loinc_num)
    self.assertIsNone(loinc_name)


def _playbook_record(
    loinc_num: str,
    long_common_name: str,
    modality: str,
    region: str,
    subtype: str = "",
    contrast: str = "",
    view: str = "",
    laterality: str = "",
    rank: str = "0",
    region_group: str = "",
    related_names: str = "",
) -> dict[str, str]:
  """Builds an RSNA Playbook index record."""
  return {
      config.FIELD_LOINC_NUM: loinc_num,
      config.FIELD_LONG_COMMON_NAME: long_common_name,
      config.FIELD_MODALITY_TYPE: modality,
      config.FIELD_MODALITY_SUBTYPE: subtype,
      config.FIELD_REGION_IMAGED: region,
      config.FIELD_CONTRAST_USED: contrast,
      config.FIELD_VIEW_TYPE: view,
      config.FIELD_LATERALITY: laterality,
      config.FIELD_COMMON_TEST_RANK: rank,
      config.FIELD_SEARCH_TEXT: rsna_mapper.normalize_text(
          f"{long_common_name} {modality} {subtype} {region} {contrast}"
          f" {view} {laterality}"
      ),
      config.FIELD_REGION_GROUP: region_group,
      config.FIELD_RELATED_NAMES: related_names,
  }


# Production RSNA Playbook rows for real-world studies, including the
# distractors that an order-dependent matcher used to pick. Related names are
# excerpts of each code's LOINC RELATEDNAMES2.
PLAYBOOK_RECORDS = [
    _playbook_record(
        "30657-1",
        "MR Brain WO contrast",
        "MR",
        "Head Brain",
        contrast="WO Contrast",
        rank="4568",
        region_group="Head",
        related_names="Cerebral; Cranial; Intracranial",
    ),
    _playbook_record(
        "105132-5",
        "MR perfusion Brain WO contrast",
        "MR",
        "Head Brain",
        subtype="Perfusion",
        contrast="WO Contrast",
        region_group="Head",
        related_names="Cerebral; Cranial; Intracranial",
    ),
    _playbook_record(
        "36529-6",
        "CT Sinuses WO contrast",
        "CT",
        "Head Sinuses",
        contrast="WO Contrast",
        region_group="Head",
        related_names="Cranial; Paranasal sinuses; Sinus; Skull",
    ),
    _playbook_record(
        "30588-8",
        "CT Sinuses",
        "CT",
        "Head Sinuses",
        rank="8942",
        region_group="Head",
        related_names="Cranial; Paranasal sinuses; Sinus; Skull",
    ),
    _playbook_record(
        "103859-5",
        "CT Abdomen and Pelvis W contrast PO and W contrast IV",
        "CT",
        "Pelvis",
        contrast="W Contrast",
        region_group="Pelvis",
    ),
    _playbook_record(
        "42272-5",
        "XR Chest PA and Lateral",
        "XR",
        "Chest",
        view="lateral Views",
        region_group="Chest",
        related_names="CXR; Thorax",
    ),
    _playbook_record(
        "36643-5",
        "XR Chest 2 Views",
        "XR",
        "Chest",
        view="Views 2",
        region_group="Chest",
        related_names="CXR; Thorax",
    ),
    _playbook_record(
        "24648-8",
        "XR Chest PA upright",
        "XR",
        "Chest",
        view="PA upright View",
        rank="6187",
        region_group="Chest",
        related_names="CXR; Thorax",
    ),
    _playbook_record(
        "39060-9",
        "XR Ribs 2 Views",
        "XR",
        "Chest Ribs",
        view="Views 2",
        laterality="Unspecified",
        region_group="Chest",
        related_names="CXR; Thorax",
    ),
    _playbook_record(
        "42165-1",
        "XR Ribs Views and Chest PA",
        "XR",
        "Chest Ribs",
        view="PA Views",
        laterality="Unspecified",
        region_group="Chest",
        related_names="CXR; Thorax",
    ),
    _playbook_record(
        "26258-4",
        "MR Knee - right",
        "MR",
        "Lower extremity Knee",
        laterality="Right",
        region_group="Lower extremity",
    ),
    _playbook_record(
        "26201-4",
        "MR Knee - right WO and W contrast IV",
        "MR",
        "Lower extremity Knee",
        contrast="WO & W Contrast",
        laterality="Right",
        region_group="Lower extremity",
    ),
    _playbook_record(
        "36510-6",
        "MR Knee - right WO contrast",
        "MR",
        "Lower extremity Knee",
        contrast="WO Contrast",
        laterality="Right",
        rank="8162",
        region_group="Lower extremity",
    ),
    _playbook_record(
        "81554-8",
        "PET+CT Guidance for localization of tumor of Skull base to"
        " mid-thigh-- W 18F-FDG IV",
        "PT+CT",
        "Whole Body Skull base to mid-thigh",
        contrast="W 18F-FDG",
        region_group="Whole Body",
    ),
    _playbook_record(
        "82808-7",
        "PET+CT Guidance for localization of tumor of Skull base to"
        " mid-thigh-- W 18F-FDG IV and WO contrast",
        "PT+CT",
        "Whole Body Skull base to mid-thigh",
        contrast="WO Contrast",
        region_group="Whole Body",
    ),
    _playbook_record(
        "58741-0",
        "PT Skull base to mid-thigh",
        "PT",
        "Whole Body Skull base to mid-thigh",
        contrast="W Radionuclide",
        rank="5705",
        region_group="Whole Body",
    ),
    _playbook_record(
        "11525-3",
        "US for pregnancy",
        "US",
        "Pelvis",
        region_group="Pelvis",
        related_names="Fetal; Gestation; Gravida; OB; Obstetrics; Pregnancies",
    ),
    _playbook_record(
        "24869-0",
        "US Pelvis",
        "US",
        "Pelvis",
        rank="4207",
        region_group="Pelvis",
        related_names="Pelvic",
    ),
    _playbook_record(
        "39420-5",
        "US.doppler Lower extremity vein - bilateral",
        "US",
        "Lower extremity vein",
        subtype="Doppler",
        laterality="Bilateral",
        rank="5369",
        region_group="Lower extremity",
        related_names="LE v; Ven; Venous",
    ),
    _playbook_record(
        "99607-4",
        "US.doppler Lower extremity vein - bilateral for venous mapping",
        "US",
        "Lower extremity vein",
        subtype="Doppler",
        laterality="Bilateral",
        region_group="Lower extremity",
        related_names="LE v; Ven; Venous",
    ),
    _playbook_record(
        "38130-1",
        "US Lower extremity artery - bilateral",
        "US",
        "Lower extremity artery",
        laterality="Bilateral",
        rank="8598",
        region_group="Lower extremity",
        related_names="Art; LE a",
    ),
    _playbook_record(
        "24968-0",
        "MR Lumbar spine",
        "MR",
        "Abdomen Spine.lumbar",
        rank="5470",
        region_group="Abdomen",
        related_names="Abd; L/sp; L-spine; Lumbar; Lumbo; Spinal",
    ),
    _playbook_record(
        "30679-5",
        "MR Lumbar spine WO contrast",
        "MR",
        "Abdomen Spine.lumbar",
        contrast="WO Contrast",
        rank="4879",
        region_group="Abdomen",
        related_names="Abd; L/sp; L-spine; Lumbar; Lumbo; Spinal",
    ),
    _playbook_record(
        "24980-5",
        "MR Thoracic spine",
        "MR",
        "Chest Spine.thoracic",
        rank="5846",
        region_group="Chest",
        related_names="Dorsal spine; Spinal; Th/sp; Thorax; T-spine",
    ),
    _playbook_record(
        "36067-7",
        "MR Spine",
        "MR",
        "XXX Spine",
        region_group="XXX",
        related_names="Spinal; Unspecified",
    ),
    _playbook_record(
        "24799-9",
        "XR Abdomen AP",
        "XR",
        "Abdomen",
        view="AP View",
        rank="4409",
        region_group="Abdomen",
        related_names="Abd; AP abdomen; Kidney-Ureter-Bladder; View AP KUB",
    ),
    _playbook_record(
        "24828-6",
        "XR tomography Mandible Panoramic",
        "XR",
        "Head Mandible",
        subtype="Tomography",
        view="panoramic View",
        laterality="Unspecified",
        region_group="Head",
        related_names="Cranial; Jaw; Mand; Panorex; Skull",
    ),
    _playbook_record(
        "103230-9",
        "XR Knee - bilateral 1 or 2 Views",
        "XR",
        "Lower extremity Knee",
        view="Views 1 or 2",
        laterality="Bilateral",
        region_group="Lower extremity",
        related_names="Kn; Knee-Bl; Knees; LE",
    ),
    _playbook_record(
        "26396-2",
        "XR Knee - right 2 Views",
        "XR",
        "Lower extremity Knee",
        view="Views 2",
        laterality="Right",
        rank="5921",
        region_group="Lower extremity",
        related_names="Kn; Knee-R; LE",
    ),
    _playbook_record(
        "38268-9",
        "DXA Skeletal system Views for bone density",
        "DXA",
        "Whole Body Skeletal system",
        view="Views",
        rank="3745",
        region_group="Whole Body",
        related_names="BMD; Bone Density Scan; DEXA",
    ),
    _playbook_record(
        "25002-7",
        "US Scrotum and testicle",
        "US",
        "Pelvis Testicle",
        rank="8267",
        region_group="Pelvis",
        related_names="Scrotal; Testicular; Testis",
    ),
]


class RsnaPlaybookRealWorldStudiesTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.query_engine = rsna_mapper.RsnaPlaybookQueryEngine(PLAYBOOK_RECORDS)

  @parameterized.named_parameters(
      dict(
          testcase_name="brain_prefers_record_without_unstated_subtype",
          study_fields={
              "exam_name": "MRI OF THE BRAIN WITHOUT CONTRAST",
              "modality_type": "MR",
              "region_imaged": "Brain",
              "contrast_used": "WO contrast",
          },
          expected_loinc="30657-1",
      ),
      dict(
          testcase_name="region_synonym_matches_hierarchical_region",
          study_fields={
              "exam_name": "HIGH-RESOLUTION CT (HRCT) OF PARANASAL SINUSES",
              "modality_type": "CT",
              "region_imaged": "Paranasal Sinuses",
              "contrast_used": "WO contrast",
          },
          expected_loinc="36529-6",
      ),
      dict(
          testcase_name="unspecified_laterality_does_not_select_ribs",
          study_fields={
              "exam_name": "CR OF THE CHEST TWO VIEWS",
              "modality_type": "XR",
              "region_imaged": "Chest",
              "view_type": "PA and Lateral",
              "laterality": "Unspecified",
          },
          expected_loinc="42272-5",
      ),
      dict(
          testcase_name="computed_radiography_normalizes_to_xr",
          study_fields={
              "exam_name": "CR OF THE CHEST TWO VIEWS",
              "modality_type": "CR",
              "region_imaged": "Chest",
              "view_type": "TWO VIEWS",
          },
          expected_loinc="36643-5",
      ),
      dict(
          testcase_name="pa_view_matches_pa_record",
          study_fields={
              "exam_name": "DIGITAL CHEST X-RAY (PA VIEW)",
              "modality_type": "XR",
              "region_imaged": "Chest",
              "view_type": "PA",
          },
          expected_loinc="24648-8",
      ),
      dict(
          testcase_name="unstated_contrast_prefers_record_without_contrast",
          study_fields={
              "exam_name": "MRI of the right knee joint",
              "modality_type": "MR",
              "region_imaged": "right knee joint",
              "laterality": "Right",
          },
          expected_loinc="26258-4",
      ),
      dict(
          testcase_name="pet_ct_matches_combined_modality",
          study_fields={
              "exam_name": "PET/CT OF THE SKULL BASE TO MID-THIGH",
              "modality_type": "PT",
              "modality_subtype": "PET/CT",
              "region_imaged": "SKULL BASE TO MID-THIGH",
          },
          expected_loinc="81554-8",
      ),
      dict(
          testcase_name="obstetric_matches_pregnancy",
          study_fields={
              "exam_name": "Obstetric Ultrasound",
              "modality_type": "US",
              "region_imaged": "Obstetric",
          },
          expected_loinc="11525-3",
      ),
      dict(
          testcase_name="extra_name_token_prefers_general_venous_doppler",
          study_fields={
              "exam_name": "US OF THE BILATERAL LOWER EXTREMITY VENOUS",
              "modality_type": "US",
              "modality_subtype": "Doppler",
              "region_imaged": "Bilateral Lower Extremity",
              "laterality": "Bilateral",
          },
          expected_loinc="39420-5",
      ),
      dict(
          testcase_name="pns_shorthand_matches_sinuses",
          study_fields={
              "exam_name": "CT PNS (PLAIN)",
              "modality_type": "CT",
              "region_imaged": "PNS",
              "contrast_used": "WO contrast",
          },
          expected_loinc="36529-6",
      ),
      dict(
          testcase_name="ls_spine_shorthand_matches_lumbar_spine",
          study_fields={
              "exam_name": "MRI LS SPINE",
              "modality_type": "MR",
              "region_imaged": "LS spine",
          },
          expected_loinc="24968-0",
      ),
      dict(
          testcase_name="related_name_matches_thoracic_spine",
          study_fields={
              "exam_name": "MRI DORSAL SPINE",
              "modality_type": "MR",
              "region_imaged": "Dorsal spine",
          },
          expected_loinc="24980-5",
      ),
      dict(
          testcase_name="kub_shorthand_matches_abdomen",
          study_fields={
              "exam_name": "X-RAY KUB",
              "modality_type": "XR",
              "region_imaged": "KUB",
          },
          expected_loinc="24799-9",
      ),
      dict(
          testcase_name="opg_shorthand_matches_panoramic_mandible",
          study_fields={
              "exam_name": "OPG",
              "modality_type": "XR",
              "region_imaged": "OPG",
          },
          expected_loinc="24828-6",
      ),
      dict(
          testcase_name="plural_region_matches_singular_record",
          study_fields={
              "exam_name": "X-RAY BOTH KNEES STANDING AP",
              "modality_type": "XR",
              "region_imaged": "Knees",
              "laterality": "Bilateral",
          },
          expected_loinc="103230-9",
      ),
      dict(
          testcase_name="playbook_modality_without_pattern",
          study_fields={
              "exam_name": "DEXA SCAN",
              "modality_type": "DXA",
              "region_imaged": "Whole body",
          },
          expected_loinc="38268-9",
      ),
      dict(
          testcase_name="scrotum_shorthand_matches_testicle",
          study_fields={
              "exam_name": "USG SCROTUM",
              "modality_type": "US",
              "region_imaged": "Scrotum",
          },
          expected_loinc="25002-7",
      ),
  )
  def test_map_exam(self, study_fields, expected_loinc):
    exam = resources.RadiologyExam(**study_fields)

    self.query_engine.map_exam(exam)

    self.assertEqual(exam.procedure_loinc_code, expected_loinc)

  def test_wrong_laterality_is_not_matched(self):
    exam = resources.RadiologyExam(
        exam_name="MRI of the left knee",
        modality_type="MR",
        region_imaged="Knee",
        laterality="Left",
    )

    self.query_engine.map_exam(exam)

    self.assertIsNone(exam.procedure_loinc_code)

  def test_shorthand_phrase_is_matched_before_its_words(self):
    # LOINC lists "NT" (nephrostomy tube) as a related name of kidney
    # procedures; multi-word pregnancy shorthands ("NT scan", "Anomaly scan",
    # "Nuchal translucency scan") must match pregnancy rather than US Pelvis
    # (despite its higher COMMON_TEST_RANK) or US Kidney.
    query_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "11525-3",
            "US for pregnancy",
            "US",
            "Pelvis",
            region_group="Pelvis",
        ),
        _playbook_record(
            "24869-0",
            "US Pelvis",
            "US",
            "Pelvis",
            rank="4207",
            region_group="Pelvis",
            related_names="Pelvic",
        ),
        _playbook_record(
            "75672-6",
            "US Guidance for placement of nephrostomy tube in Kidney",
            "US",
            "Abdomen Kidney",
            region_group="Abdomen",
            related_names="Kidney; NT; NT place; Renal",
        ),
    ])
    for exam_name in ("NT scan", "Anomaly scan", "Nuchal translucency scan"):
      exam = resources.RadiologyExam(exam_name=exam_name, modality_type="US")
      query_engine.map_exam(exam)
      self.assertEqual(
          exam.procedure_loinc_code, "11525-3", msg=f"exam_name={exam_name}"
      )

  def test_multiword_lower_abdomen_shorthand_matches_pelvis(self):
    query_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "24558-9",
            "US Abdomen",
            "US",
            "Abdomen",
            rank="3752",
            region_group="Abdomen",
            related_names="Abd; Abdominal",
        ),
        _playbook_record(
            "24869-0",
            "US Pelvis",
            "US",
            "Pelvis",
            rank="4207",
            region_group="Pelvis",
            related_names="Pelvic",
        ),
    ])
    exam = resources.RadiologyExam(
        exam_name="USG Lower Abdomen",
        modality_type="US",
        region_imaged="Lower Abdomen",
    )

    query_engine.map_exam(exam)

    self.assertEqual(exam.procedure_loinc_code, "24869-0")

  def test_non_region_related_names_and_xxx_placeholder_do_not_match(self):
    # Realistic noisy LOINC RELATED_NAMES: extremity dominates XR rows (2/3 =
    # 67% < 80% generic-only threshold), "XXX" is LOINC's unspecified body-area
    # placeholder, and modality/subtype/view/laterality aliases must not become
    # region synonyms. Real synonyms ("CXR", "Thorax" at 80%, "Dorsal spine"
    # sharing specific token "thoracic" at 67%) must still match.
    noisy_xr_names = (
        "X-ray; Plain Films; Single view; 1V; R; Both; Bilateral; W contrast"
    )
    query_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "37637-6",
            "XR Knee Views",
            "XR",
            "Lower extremity Knee",
            region_group="Lower extremity",
            related_names=noisy_xr_names,
        ),
        _playbook_record(
            "37638-4",
            "XR Hand Views",
            "XR",
            "Upper extremity Hand",
            region_group="Upper extremity",
            related_names=noisy_xr_names,
        ),
        _playbook_record(
            "24648-8",
            "XR Chest PA",
            "XR",
            "Chest",
            region_group="Chest",
            related_names=f"{noisy_xr_names}; CXR; Thorax",
        ),
        _playbook_record(
            "24649-6",
            "XR Chest AP",
            "XR",
            "Chest",
            region_group="Chest",
            related_names="CXR; Thorax",
        ),
        _playbook_record(
            "24650-4",
            "XR Chest Lateral",
            "XR",
            "Chest",
            region_group="Chest",
            related_names="CXR; Thorax",
        ),
        _playbook_record(
            "24651-2",
            "XR Chest 2 Views",
            "XR",
            "Chest",
            region_group="Chest",
            related_names="CXR; Thorax",
        ),
        _playbook_record(
            "24799-9",
            "XR Abdomen AP",
            "XR",
            "Abdomen",
            region_group="Abdomen",
            related_names="Thorax",
        ),
        _playbook_record(
            "28576-7",
            "MR Joint",
            "MR",
            "XXX Joint",
            region_group="XXX",
            related_names="Unspecified; Other; Misc",
        ),
        _playbook_record(
            "44229-3",
            "CT Bone",
            "CT",
            "XXX Bone",
            region_group="XXX",
            related_names="Unspecified; Other; Misc",
        ),
        _playbook_record(
            "103915-5",
            "US Vein",
            "US",
            "XXX Vein",
            region_group="XXX",
            related_names="Unspecified; Other; Misc",
        ),
        _playbook_record(
            "36085-9",
            "MRA Neck vessels",
            "MR",
            "Neck Vessels",
            subtype="Angio",
            region_group="Neck",
            related_names="MRA; MR angiography; Magnetic resonance imaging",
        ),
        _playbook_record(
            "24980-5",
            "MR Thoracic spine",
            "MR",
            "Chest Spine.thoracic",
            region_group="Chest",
            related_names="Dorsal spine",
        ),
        _playbook_record(
            "24981-3",
            "MR Thoracic spine WO contrast",
            "MR",
            "Chest Spine.thoracic",
            contrast="WO contrast",
            region_group="Chest",
            related_names="Dorsal spine",
        ),
        _playbook_record(
            "24968-0",
            "MR Lumbar spine",
            "MR",
            "Abdomen Spine.lumbar",
            region_group="Abdomen",
            related_names="Dorsal spine",
        ),
    ])

    for modality, region, exam in (
        ("XR", None, "X-Ray"),
        ("XR", None, "Plain Film"),
        ("XR", None, "XR Single View"),
        ("XR", None, "XR Both"),
        ("XR", None, "XR R"),
        ("MR", None, "MRI Unspecified"),
        ("CT", "Unspecified", "CT Other"),
        ("MR", None, "MR Angiography"),
        ("MR", None, "Magnetic Resonance Imaging"),
    ):
      loinc_num, _ = query_engine.match_procedure(
          modality_type=modality,
          modality_subtype=None,
          region_imaged=region,
          contrast_used=None,
          view_type=None,
          laterality=None,
          exam_name=exam,
      )
      self.assertIsNone(loinc_num, msg=f"{modality}/{region}/{exam}")

    # On PLAYBOOK_RECORDS, "36067-7" ("XXX Spine") is the only row listing
    # "Unspecified"; it must still not match an unspecified MRI.
    unspec_spine, _ = self.query_engine.match_procedure(
        modality_type="MR",
        modality_subtype=None,
        region_imaged=None,
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="MRI Unspecified",
    )
    self.assertIsNone(unspec_spine)

    cxr_code, _ = query_engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged=None,
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="CXR",
    )
    thorax_code, _ = query_engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Thorax",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="XR Thorax",
    )
    dorsal_code, _ = query_engine.match_procedure(
        modality_type="MR",
        modality_subtype=None,
        region_imaged="Dorsal spine",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="MRI Dorsal spine",
    )
    self.assertIn(cxr_code, {"24648-8", "24649-6", "24650-4", "24651-2"})
    self.assertIn(thorax_code, {"24648-8", "24649-6", "24650-4", "24651-2"})
    self.assertEqual(dorsal_code, "24980-5")

  def test_index_without_loinc_columns_uses_shorthand(self):
    records = [
        {
            field: value
            for field, value in record.items()
            if field
            not in (config.FIELD_RELATED_NAMES, config.FIELD_REGION_GROUP)
        }
        for record in PLAYBOOK_RECORDS
    ]
    query_engine = rsna_mapper.RsnaPlaybookQueryEngine(records)
    exam = resources.RadiologyExam(
        exam_name="CT PNS (PLAIN)",
        modality_type="CT",
        region_imaged="PNS",
        contrast_used="WO contrast",
    )

    query_engine.map_exam(exam)

    self.assertEqual(exam.procedure_loinc_code, "36529-6")

  def test_combined_modality_falls_back_to_primary_modality(self):
    query_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        record
        for record in PLAYBOOK_RECORDS
        if record[config.FIELD_MODALITY_TYPE] != "PT+CT"
    ])
    exam = resources.RadiologyExam(
        exam_name="PET/CT OF THE SKULL BASE TO MID-THIGH",
        modality_type="PT",
        modality_subtype="PET/CT",
        region_imaged="SKULL BASE TO MID-THIGH",
    )

    query_engine.map_exam(exam)

    self.assertEqual(exam.procedure_loinc_code, "58741-0")

  def test_stem_converts_plurals_and_preserves_singular_endings(self):
    self.assertEqual(rsna_mapper._stem("pregnancies"), "pregnancy")
    self.assertEqual(rsna_mapper._stem("ties"), "tie")
    self.assertEqual(rsna_mapper._stem("sinuses"), "sinus")
    self.assertEqual(rsna_mapper._stem("plexuses"), "plexus")
    self.assertEqual(rsna_mapper._stem("abscesses"), "abscess")
    self.assertEqual(rsna_mapper._stem("pelvises"), "pelvis")
    self.assertEqual(rsna_mapper._stem("thoraxes"), "thorax")
    self.assertEqual(rsna_mapper._stem("arches"), "arch")
    self.assertEqual(rsna_mapper._stem("irises"), "iris")
    self.assertEqual(rsna_mapper._stem("aches"), "ache")
    self.assertEqual(rsna_mapper._stem("uses"), "use")
    self.assertEqual(rsna_mapper._stem("ribs"), "rib")
    self.assertEqual(rsna_mapper._stem("knee"), "knee")
    self.assertEqual(rsna_mapper._stem("pns"), "pns")
    self.assertEqual(rsna_mapper._stem("ls"), "ls")
    self.assertEqual(rsna_mapper._stem("fetus"), "fetus")
    self.assertEqual(rsna_mapper._stem("pelvis"), "pelvis")
    self.assertEqual(rsna_mapper._stem("abscess"), "abscess")

    # Also verify empty-region records are skipped and -ies / -es synonyms match
    # (e.g. "Paranasal sinus" matches LOINC RELATED_NAMES "Paranasal sinuses").
    query_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record("", "", "CT", ""),
        _playbook_record(
            "11525-3",
            "US for pregnancy",
            "US",
            "Pelvis",
            region_group="Pelvis",
            related_names="Pregnancy",
        ),
        _playbook_record(
            "30588-8",
            "CT Sinuses",
            "CT",
            "Head Sinuses",
            region_group="Head",
            related_names="Paranasal sinuses",
        ),
    ])
    exam = resources.RadiologyExam(
        exam_name="US Pregnancies", modality_type="US"
    )
    query_engine.map_exam(exam)
    self.assertEqual(exam.procedure_loinc_code, "11525-3")

    sinus_code, _ = query_engine.match_procedure(
        modality_type="CT",
        modality_subtype=None,
        region_imaged="Paranasal sinus",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="CT Paranasal sinus",
    )
    self.assertEqual(sinus_code, "30588-8")

  def test_singular_preserves_existing_plural_playbook_token(self):
    query_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record("10001-1", "XR Bone", "XR", "Bone", rank="1"),
        _playbook_record("10002-2", "XR Bones", "XR", "Bones", rank="2"),
    ])
    exam = resources.RadiologyExam(
        exam_name="XR Bones",
        modality_type="XR",
        region_imaged="Bones",
    )

    query_engine.map_exam(exam)

    self.assertEqual(exam.procedure_loinc_code, "10002-2")

  def test_conflicting_modality_subtype_excludes_candidate(self):
    query_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10389-8",
            "CT Head Angio",
            "CT",
            "Head",
            subtype="Angio",
        ),
    ])
    exam = resources.RadiologyExam(
        exam_name="CT Head Doppler",
        modality_type="CT",
        modality_subtype="Doppler",
        region_imaged="Head",
    )

    query_engine.map_exam(exam)

    self.assertIsNone(exam.procedure_loinc_code)

  def test_short_synonym_ending_in_s_does_not_collide_with_prefix(self):
    # "CNS" (central nervous system, len 3) must not stem to "CN" (cranial
    # nerve).
    query_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "30657-1",
            "MR Brain",
            "MR",
            "Head Brain",
            region_group="Head",
            related_names="CNS",
        ),
        _playbook_record(
            "36108-9",
            "MR Cranial nerve",
            "MR",
            "Head Cranial nerve",
            region_group="Head",
            related_names="CN",
        ),
    ])

    cns_code, _ = query_engine.match_procedure(
        modality_type="MR",
        modality_subtype=None,
        region_imaged="CNS",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="MR CNS",
    )
    cn_code, _ = query_engine.match_procedure(
        modality_type="MR",
        modality_subtype=None,
        region_imaged="CN",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="MR CN",
    )

    self.assertEqual(cns_code, "30657-1")
    self.assertEqual(cn_code, "36108-9")

  def test_plural_regions_without_related_names_match_singular_tokens(self):
    query_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "38130-1",
            "US Lower extremity artery",
            "US",
            "Lower extremity artery",
        ),
        _playbook_record(
            "30616-7",
            "MR Brachial plexus",
            "MR",
            "Neck Plexus.brachial",
        ),
        _playbook_record(
            "24653-8",
            "XR Clavicle",
            "XR",
            "Shoulder Clavicle",
        ),
    ])

    arteries_code, _ = query_engine.match_procedure(
        modality_type="US",
        modality_subtype=None,
        region_imaged="Arteries",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="US Arteries",
    )
    plexuses_code, _ = query_engine.match_procedure(
        modality_type="MR",
        modality_subtype=None,
        region_imaged="Plexuses",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="MR Plexuses",
    )
    clavicles_code, _ = query_engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Clavicles",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="XR Clavicles",
    )

    self.assertEqual(arteries_code, "38130-1")
    self.assertEqual(plexuses_code, "30616-7")
    self.assertEqual(clavicles_code, "24653-8")

  def test_shorthand_in_exam_name_matches_when_region_is_absent(self):
    # "pns" sits in the middle of "CT PNS plain" (remaining length 2),
    # verifying phrase matching steps down by 1 to single-word shorthands.
    loinc_num, _ = self.query_engine.match_procedure(
        modality_type="CT",
        modality_subtype=None,
        region_imaged=None,
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="CT PNS plain",
    )

    self.assertEqual(loinc_num, "30588-8")

  def test_equal_score_ties_prefer_lowest_positive_common_test_rank(self):
    query_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record("10001-1", "US Pelvis", "US", "Pelvis", rank="0"),
        _playbook_record("10002-2", "US Pelvis", "US", "Pelvis", rank="5000"),
        _playbook_record("10003-3", "US Pelvis", "US", "Pelvis", rank="100"),
    ])

    loinc_num, _ = query_engine.match_procedure(
        modality_type="US",
        modality_subtype=None,
        region_imaged="Pelvis",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="US Pelvis",
    )

    self.assertEqual(loinc_num, "10003-3")

  def test_index_record_canonicalizes_and_preserves_contrast_values(self):
    # 26201-4 stores "WO & W Contrast", which must canonicalize to match
    # "W and WO contrast".
    with_and_without_code, _ = self.query_engine.match_procedure(
        modality_type="MR",
        modality_subtype=None,
        region_imaged="Knee",
        contrast_used="W and WO contrast",
        view_type=None,
        laterality="Right",
        exam_name="MR Knee - right",
    )
    self.assertEqual(with_and_without_code, "26201-4")

    # Non-canonical radiotracer contrast values are preserved via
    # normalize_text rather than dropped to empty.
    tracer_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10001-1",
            "PT Whole Body",
            "PT",
            "Whole Body",
            contrast="",
        ),
        _playbook_record(
            "10002-2",
            "PT Whole Body",
            "PT",
            "Whole Body",
            contrast="W 18F-FDG",
        ),
    ])
    tracer_code, _ = tracer_engine.match_procedure(
        modality_type="PT",
        modality_subtype=None,
        region_imaged="Whole Body",
        contrast_used="W 18F-FDG",
        view_type=None,
        laterality=None,
        exam_name="PT Whole Body",
    )
    self.assertEqual(tracer_code, "10002-2")

  def test_view_scoring_and_matching_distinguish_views(self):
    # Extra words ("upright standing") match record 10001-1 (+1.0) so view
    # scoring (+2.0 vs -2.0) must outweigh name_terms rather than relying on it.
    engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10001-1",
            "XR Chest upright standing",
            "XR",
            "Chest",
            view="PA",
            rank="100",
        ),
        _playbook_record(
            "10002-2",
            "XR Chest",
            "XR",
            "Chest",
            view="AP",
            rank="500",
        ),
        _playbook_record(
            "10003-3",
            "XR Chest",
            "XR",
            "Chest",
            view="",
            rank="200",
        ),
    ])

    ap_code, _ = engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type="AP",
        laterality=None,
        exam_name="XR Chest upright standing",
    )
    self.assertEqual(ap_code, "10002-2")

    # Unstated view prefers the record without a view over a higher-ranked one.
    unstated_code, _ = engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="XR Chest",
    )
    self.assertEqual(unstated_code, "10003-3")

    # Canonical views ("1 view") must not subset-match non-canonical ("view")
    # in either direction.
    canonical_query_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10001-1",
            "XR Chest upright standing",
            "XR",
            "Chest",
            view="View",
            rank="100",
        ),
        _playbook_record(
            "10002-2",
            "XR Chest",
            "XR",
            "Chest",
            view="1 View",
            rank="500",
        ),
    ])
    canonical_query_code, _ = canonical_query_engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type="1 View",
        laterality=None,
        exam_name="XR Chest upright standing",
    )
    self.assertEqual(canonical_query_code, "10002-2")

    canonical_record_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10001-1",
            "XR Chest upright standing",
            "XR",
            "Chest",
            view="1 View",
            rank="100",
        ),
        _playbook_record(
            "10002-2",
            "XR Chest",
            "XR",
            "Chest",
            view="View",
            rank="500",
        ),
    ])
    canonical_record_code, _ = canonical_record_engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type="View",
        laterality=None,
        exam_name="XR Chest upright standing",
    )
    self.assertEqual(canonical_record_code, "10002-2")

    # Non-canonical views match by token subset in both directions, and
    # exam_name view patterns ("1v" -> "1 view") are used when view_type is
    # absent.
    record_subset_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10001-1",
            "XR Chest upright inspiration",
            "XR",
            "Chest",
            view="Oblique",
            rank="100",
        ),
        _playbook_record(
            "10002-2",
            "XR Chest",
            "XR",
            "Chest",
            view="Lordotic",
            rank="500",
        ),
    ])
    record_subset_code, _ = record_subset_engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type="Lordotic decubitus",
        laterality=None,
        exam_name="XR Chest upright inspiration",
    )
    self.assertEqual(record_subset_code, "10002-2")

    query_subset_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10001-1",
            "XR Chest upright inspiration",
            "XR",
            "Chest",
            view="Oblique",
            rank="100",
        ),
        _playbook_record(
            "10002-2",
            "XR Chest",
            "XR",
            "Chest",
            view="Lordotic decubitus",
            rank="500",
        ),
    ])
    query_subset_code, _ = query_subset_engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type="Lordotic",
        laterality=None,
        exam_name="XR Chest upright inspiration",
    )
    self.assertEqual(query_subset_code, "10002-2")

    exam_name_view_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10001-1", "XR Chest", "XR", "Chest", view="PA", rank="100"
        ),
        _playbook_record(
            "10002-2", "XR Chest", "XR", "Chest", view="1 View", rank="500"
        ),
    ])
    exam_name_view_code, _ = exam_name_view_engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="XR Chest 1v",
    )
    self.assertEqual(exam_name_view_code, "10002-2")

  def test_unrecognized_multiword_modality_does_not_match_prefix(self):
    loinc_num, loinc_name = self.query_engine.match_procedure(
        modality_type="DXA custom",
        modality_subtype=None,
        region_imaged="Whole body",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="Bone density",
    )

    self.assertIsNone(loinc_num)
    self.assertIsNone(loinc_name)

  def test_extra_name_token_penalty_is_smaller_than_name_match_bonus(self):
    engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10001-1",
            "US Pelvis venous mapping",
            "US",
            "Pelvis",
            rank="500",
        ),
        _playbook_record(
            "10002-2",
            "US Pelvis",
            "US",
            "Pelvis",
            rank="100",
        ),
    ])

    # Unexplained extra name tokens penalize 10001-1 below 10002-2.
    plain_code, _ = engine.match_procedure(
        modality_type="US",
        modality_subtype=None,
        region_imaged="Pelvis",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="US Pelvis",
    )
    self.assertEqual(plain_code, "10002-2")

    # Matching "venous" (+0.5) outweighs one unexplained token "mapping"
    # (-0.25), so 10001-1 wins despite its higher rank number.
    venous_code, _ = engine.match_procedure(
        modality_type="US",
        modality_subtype=None,
        region_imaged="Pelvis",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="US Pelvis venous",
    )
    self.assertEqual(venous_code, "10001-1")

  def test_subtype_filter_falls_back_when_absent_and_prefers_exact_subtype(
      self,
  ):
    # Falls back to plain record when no record carries the requested subtype.
    plain_only = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record("10001-1", "XR Chest", "XR", "Chest", subtype=""),
    ])
    fallback_code, _ = plain_only.match_procedure(
        modality_type="XR",
        modality_subtype="Portable",
        region_imaged="Chest",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="XR Chest",
    )
    self.assertEqual(fallback_code, "10001-1")

    # Keeps only matching-subtype records when any exist, even if a plain
    # record scores higher on contrast and laterality.
    mixed_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10001-1",
            "CT Head - left",
            "CT",
            "Head",
            subtype="",
            contrast="WO contrast",
            laterality="Left",
            rank="100",
        ),
        _playbook_record(
            "10002-2",
            "CTA Head",
            "CT",
            "Head",
            subtype="Angio",
            contrast="W contrast",
            laterality="",
            rank="500",
        ),
    ])
    angio_code, _ = mixed_engine.match_procedure(
        modality_type="CT",
        modality_subtype="Angio",
        region_imaged="Head",
        contrast_used="WO contrast",
        view_type=None,
        laterality="Left",
        exam_name="CT Head",
    )
    self.assertEqual(angio_code, "10002-2")

    # When no subtype is requested, a subtype record (e.g. panoramic dental
    # tomography) is not hard-filtered out if it outscores plain records on
    # view and exam name.
    panoramic_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "24827-8",
            "XR Mandible",
            "XR",
            "Head Mandible",
            subtype="",
            view="",
            rank="100",
            region_group="Head",
        ),
        _playbook_record(
            "24828-6",
            "XR tomography Mandible Panoramic",
            "XR",
            "Head Mandible",
            subtype="Tomography",
            view="panoramic View",
            rank="500",
            region_group="Head",
        ),
    ])
    unstated_subtype_code, _ = panoramic_engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Mandible",
        contrast_used=None,
        view_type="panoramic",
        laterality=None,
        exam_name="XR Mandible Panoramic",
    )
    self.assertEqual(unstated_subtype_code, "24828-6")

  def test_laterality_falls_back_from_attribute_to_region_and_exam_name(self):
    engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10001-1",
            "MR Knee - left",
            "MR",
            "Knee",
            laterality="Left",
            rank="100",
        ),
        _playbook_record(
            "10002-2",
            "MR Knee - right",
            "MR",
            "Knee",
            laterality="Right",
            rank="500",
        ),
    ])

    from_attr, _ = engine.match_procedure(
        modality_type="MR",
        modality_subtype=None,
        region_imaged="Knee",
        contrast_used=None,
        view_type=None,
        laterality="rt",
        exam_name="MR Knee",
    )
    from_region, _ = engine.match_procedure(
        modality_type="MR",
        modality_subtype=None,
        region_imaged="rt knee",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="MR Knee",
    )
    from_exam, _ = engine.match_procedure(
        modality_type="MR",
        modality_subtype=None,
        region_imaged="Knee",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="MR rt Knee",
    )

    self.assertEqual(from_attr, "10002-2")
    self.assertEqual(from_region, "10002-2")
    self.assertEqual(from_exam, "10002-2")

  def test_modality_contrast_and_view_fall_back_to_canonical_patterns(self):
    # Modality falls back to exam_name when modality_type is absent.
    modality_code, _ = self.query_engine.match_procedure(
        modality_type=None,
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="XR Chest",
    )
    self.assertEqual(modality_code, "24648-8")

    # Non-canonical modality_type ("CR" -> "xr") wins even when exam_name has
    # no modality token.
    cr_code, _ = self.query_engine.match_procedure(
        modality_type="CR",
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type="TWO VIEWS",
        laterality=None,
        exam_name="Chest Two Views",
    )
    self.assertEqual(cr_code, "36643-5")

    # Contrast falls back to exam_name canonical pattern ("CECT" -> W contrast).
    contrast_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10001-1",
            "CT Chest",
            "CT",
            "Chest",
            contrast="WO contrast",
            rank="100",
        ),
        _playbook_record(
            "10002-2",
            "CT Chest",
            "CT",
            "Chest",
            contrast="W contrast",
            rank="500",
        ),
    ])
    contrast_code, _ = contrast_engine.match_procedure(
        modality_type="CT",
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="CT Chest CECT",
    )
    self.assertEqual(contrast_code, "10002-2")

    # Non-canonical contrast_used synonyms canonicalize ("with iv contrast" ->
    # "w contrast").
    contrast_synonym_code, _ = contrast_engine.match_procedure(
        modality_type="CT",
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used="with iv contrast",
        view_type=None,
        laterality=None,
        exam_name="CT Chest",
    )
    self.assertEqual(contrast_synonym_code, "10002-2")

    # Indexed record views and query view_type synonyms both canonicalize
    # ("2v" -> "pa and lateral", "three views" -> "3 views").
    view_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10001-1", "XR Chest", "XR", "Chest", view="PA", rank="100"
        ),
        _playbook_record(
            "10002-2", "XR Chest", "XR", "Chest", view="2v", rank="500"
        ),
        _playbook_record(
            "10003-3", "XR Chest", "XR", "Chest", view="3 Views", rank="500"
        ),
    ])
    view_code, _ = view_engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type="PA and Lateral",
        laterality=None,
        exam_name="XR Chest",
    )
    self.assertEqual(view_code, "10002-2")

    view_synonym_code, _ = view_engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type="three views",
        laterality=None,
        exam_name="XR Chest",
    )
    self.assertEqual(view_synonym_code, "10003-3")

  def test_attribute_tokens_prevent_extra_name_token_penalty(self):
    # Real RSNA Playbook contrast agents (e.g. "gastrografin") appear in
    # LONG_COMMON_NAME while CONTRAST_USED stores generic "W Contrast".
    engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "42684-1",
            "RF GI tract W gastrografin",
            "RF",
            "Abdomen GI tract",
            contrast="W Contrast",
            rank="100",
            region_group="Abdomen",
        ),
        _playbook_record(
            "42459-8",
            "RF GI tract",
            "RF",
            "Abdomen GI tract",
            contrast="W Contrast",
            rank="500",
            region_group="Abdomen",
        ),
    ])

    loinc_num, _ = engine.match_procedure(
        modality_type="RF",
        modality_subtype=None,
        region_imaged="GI tract",
        contrast_used="W contrast gastrografin",
        view_type=None,
        laterality=None,
        exam_name="RF GI tract",
    )

    self.assertEqual(loinc_num, "42684-1")

  def test_modality_type_priority_and_subtype_fallback(self):
    # Playbook modality_type ("DXA") takes precedence over another modality
    # mentioned incidentally in exam_name ("compare with XR").
    dxa_code, _ = self.query_engine.match_procedure(
        modality_type="DXA",
        modality_subtype=None,
        region_imaged="Whole body",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="DXA Whole body compare with XR",
    )
    self.assertEqual(dxa_code, "38268-9")

    # Compound modality_type ("CTA") or exam_name ("CTA Head") recovers
    # subtype="Angio" when modality_subtype is omitted, without falsely
    # matching the standalone English article "a".
    subtype_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record("24725-4", "CT Head", "CT", "Head", rank="100"),
        _playbook_record(
            "42293-1",
            "CTA Head vessels",
            "CT",
            "Head Vessels",
            subtype="Angio",
            rank="500",
            region_group="Head",
        ),
        _playbook_record("36621-1", "XR Hand", "XR", "Hand", rank="500"),
        _playbook_record(
            "36622-9",
            "XR Hand Angio",
            "XR",
            "Hand",
            subtype="Angio",
            rank="100",
        ),
    ])
    from_modality_type, _ = subtype_engine.match_procedure(
        modality_type="CTA",
        modality_subtype=None,
        region_imaged="Head",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="CT Head",
    )
    from_exam_name, _ = subtype_engine.match_procedure(
        modality_type="CT",
        modality_subtype=None,
        region_imaged="Head",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="CTA Head",
    )
    from_explicit_subtype, _ = subtype_engine.match_procedure(
        modality_type="CT",
        modality_subtype="Angio",
        region_imaged="Head",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="CT Head",
    )
    article_a_code, _ = subtype_engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Hand",
        contrast_used=None,
        view_type=None,
        laterality=None,
        exam_name="XR of a hand",
    )
    self.assertEqual(from_modality_type, "42293-1")
    self.assertEqual(from_exam_name, "42293-1")
    self.assertEqual(from_explicit_subtype, "42293-1")
    self.assertEqual(article_a_code, "36621-1")

  @parameterized.parameters("None", "No", "Nil", "N/A", "Unspecified")
  def test_unstated_contrast_sentinel_falls_back_to_exam_name(
      self, sentinel: str
  ):
    contrast_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "24725-4", "CT Head", "CT", "Head", contrast="", rank="7770"
        ),
        _playbook_record(
            "30799-1",
            "CT Head WO contrast",
            "CT",
            "Head",
            contrast="WO contrast",
            rank="3954",
        ),
        _playbook_record(
            "24727-0",
            "CT Head W contrast IV",
            "CT",
            "Head",
            contrast="W contrast",
            rank="9000",
        ),
    ])
    cect_code, _ = contrast_engine.match_procedure(
        modality_type="CT",
        modality_subtype=None,
        region_imaged="Head",
        contrast_used=sentinel,
        view_type=None,
        laterality=None,
        exam_name="CT Head CECT",
    )
    self.assertEqual(cect_code, "24727-0")

  def test_plain_contrast_sentinel_acts_as_unstated(self):
    contrast_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "24725-4", "CT Head", "CT", "Head", contrast="", rank="7770"
        ),
        _playbook_record(
            "30799-1",
            "CT Head WO contrast",
            "CT",
            "Head",
            contrast="WO contrast",
            rank="3954",
        ),
        _playbook_record(
            "24727-0",
            "CT Head W contrast IV",
            "CT",
            "Head",
            contrast="W contrast",
            rank="9000",
        ),
    ])
    plain_code, _ = contrast_engine.match_procedure(
        modality_type="CT",
        modality_subtype=None,
        region_imaged="Head",
        contrast_used="Plain",
        view_type=None,
        laterality=None,
        exam_name="CT Head",
    )
    self.assertEqual(plain_code, "24725-4")

  @parameterized.parameters("None", "N/A", "Not specified", "Unspecified")
  def test_unstated_view_sentinel_falls_back_to_exam_name(self, sentinel: str):
    view_engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record(
            "10001-1", "XR Chest", "XR", "Chest", view="PA", rank="100"
        ),
        _playbook_record(
            "10002-2", "XR Chest", "XR", "Chest", view="1 View", rank="500"
        ),
    ])
    view_code, _ = view_engine.match_procedure(
        modality_type="XR",
        modality_subtype=None,
        region_imaged="Chest",
        contrast_used=None,
        view_type=sentinel,
        laterality=None,
        exam_name="XR Chest 1v",
    )
    self.assertEqual(view_code, "10002-2")

  @parameterized.named_parameters(
      dict(
          testcase_name="contrast_plain",
          contrast_used="Plain",
          view_type=None,
          distractor_name="CT Head Plain",
      ),
      dict(
          testcase_name="contrast_unspecified",
          contrast_used="Unspecified",
          view_type=None,
          distractor_name="CT Head Unspecified",
      ),
      dict(
          testcase_name="view_plain",
          contrast_used=None,
          view_type="Plain",
          distractor_name="CT Head Plain",
      ),
      dict(
          testcase_name="view_unspecified",
          contrast_used=None,
          view_type="Unspecified",
          distractor_name="CT Head Unspecified",
      ),
  )
  def test_unstated_attribute_sentinels_do_not_leak_into_search_tokens(
      self,
      contrast_used: str | None,
      view_type: str | None,
      distractor_name: str,
  ):
    engine = rsna_mapper.RsnaPlaybookQueryEngine([
        _playbook_record("24725-4", "CT Head", "CT", "Head", rank="100"),
        _playbook_record("99999-1", distractor_name, "CT", "Head", rank="9000"),
    ])
    code, _ = engine.match_procedure(
        modality_type="CT",
        modality_subtype=None,
        region_imaged="Head",
        contrast_used=contrast_used,
        view_type=view_type,
        laterality=None,
        exam_name="CT Head",
    )
    self.assertEqual(code, "24725-4")


if __name__ == "__main__":
  absltest.main()
