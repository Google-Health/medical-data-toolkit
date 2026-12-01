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
"""Unit tests for build_all_kbs unified KB builder."""

import os
from unittest import mock
import zipfile

from absl import app
from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
import pandas
import yaml

from src.document_to_fhir.common import model_client
from src.document_to_fhir.core.medical_coding import build_all_kbs
from src.document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.core_analyte import builder as analyte_builder
from src.document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.property import builder as property_builder
from src.document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.system import builder as system_builder
from src.document_to_fhir.core.medical_coding.mapper import mapper_factory
from src.document_to_fhir.core.medical_coding.snomed.vaccine.axes_kb import builder as vaccine_builder

flags.FLAGS.mark_as_parsed()


def _sample_loinc_csv() -> str:
  return (
      "LOINC_NUM,COMPONENT,PROPERTY,TIME_ASPCT,SYSTEM,SCALE_TYP,METHOD_TYP,"
      "CLASSTYPE,LONG_COMMON_NAME,EXAMPLE_UCUM_UNITS,COMMON_TEST_RANK,"
      "RELATEDNAMES2,SHORTNAME,EXAMPLE_UNITS,DisplayName\n"
      '2345-7,Glucose,MCnc,Pt,Ser/Plas,Qn,,1,"Glucose [Mass/volume] in'
      ' Serum or Plasma",mg/dL,5,Blood Sugar,Glucose SerPl-mCnc,mg/dL,'
      "Glucose\n"
  )


def _sample_playbook_csv() -> str:
  return (
      "LoincNumber,LongCommonName,PartNumber,PartTypeName,PartName,"
      "PartSequenceOrder,Rid,PreferredName,RPID\n"
      "30932-8,CT Chest with contrast,LP1,Modality.Modality Type,CT,A,,,"
      "RPID1\n"
      "30932-8,CT Chest with contrast,LP2,Anatomic Location.Region Imaged,"
      "Chest,B,,,RPID1\n"
      "30932-8,CT Chest with contrast,LP3,Pharmaceutical.Substance Given,"
      "W contrast,C,,,RPID1\n"
  )


def _write_loinc_zip(
    zip_path: str, loinc_csv: str, playbook_csv: str | None = None
) -> None:
  with zipfile.ZipFile(zip_path, "w") as zf:
    zf.writestr("LoincTable/Loinc.csv", loinc_csv)
    if playbook_csv is not None:
      zf.writestr(
          "AccessoryFiles/LoincRsnaRadiologyPlaybook/"
          "LoincRsnaRadiologyPlaybook.csv",
          playbook_csv,
      )


class BuildAllKbsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    mapper_factory.clear_mapper_registry_cache()
    self.addCleanup(mapper_factory.clear_mapper_registry_cache)

  def _create_snomed_drug_dir(self, base_dir: str) -> str:
    drug_src = os.path.join(base_dir, "snomed_drug_raw")
    os.makedirs(drug_src, exist_ok=True)
    files = {
        "BrandMaster.txt": "Product Identifier\tBrand Name\n30\tAugmentin\n",
        "GenericMaster.txt": (
            "Substance Identifier\tGeneric Name\n"
            "21\tAmoxicillin (as amoxicillin sodium) 250 mg tablet\n"
        ),
        "SubstanceMaster.txt": (
            "Identifier\tSubstance Name\n"
            "20\tAmoxicillin\n"
            "21\tAmoxicillin sodium\n"
        ),
        "ProductMaster.txt": (
            "Identifier\tProduct Name\n30\tAmoxicillin 250 mg\n"
        ),
        "DrugFormMaster.txt": "Dose Form\nTablet\n",
        "RouteOfAdministrationMaster.txt": (
            "RouteOfAdministration\nOral route\n"
        ),
    }
    for name, content in files.items():
      with open(os.path.join(drug_src, name), "w", encoding="utf-8") as f:
        f.write(content)
    return drug_src

  def test_build_deterministic_domains_reuse_and_in_place_masters(self):
    tmp = self.create_tempdir().full_path
    playbook_csv = os.path.join(tmp, "LoincRsnaRadiologyPlaybook.csv")
    with open(playbook_csv, "w", encoding="utf-8") as f:
      f.write(_sample_playbook_csv())
    drug_src = self._create_snomed_drug_dir(tmp)
    out_dir = os.path.join(tmp, "out")

    result = build_all_kbs.build_all_kbs(
        build_all_kbs.KbBuildConfig(
            output_dir=out_dir,
            rsna_playbook_csv=playbook_csv,
            snomed_drug_dir=drug_src,
            verify_load=True,
        )
    )

    self.assertEqual(
        set(result.built_domains), {"radiology_loinc", "snomed_drug"}
    )
    self.assertEqual(result.reused_domains, ())
    self.assertEqual(
        set(result.verified_resources), {"RadiologyExam", "Medication"}
    )
    # SNOMED Drug masters are referenced in-place without copying.
    self.assertEqual(
        result.coding_config["snomed_drug_brand_kb_path"],
        os.path.join(drug_src, "BrandMaster.txt"),
    )
    self.assertTrue(
        os.path.isfile(
            result.coding_config["snomed_drug_substance_variations_path"]
        )
    )
    self.assertTrue(os.path.isabs(result.config_path))

    # Re-running without inputs reuses existing valid domains from YAML.
    second = build_all_kbs.build_all_kbs(
        build_all_kbs.KbBuildConfig(output_dir=out_dir, verify_load=True)
    )
    self.assertEqual(second.built_domains, ())
    self.assertEqual(
        set(second.reused_domains), {"radiology_loinc", "snomed_drug"}
    )

  def test_build_all_four_domains_and_overwrite_rebuilds_from_scratch(self):
    tmp = self.create_tempdir().full_path
    loinc_csv = os.path.join(tmp, "Loinc.csv")
    with open(loinc_csv, "w", encoding="utf-8") as f:
      f.write(_sample_loinc_csv())
    playbook_csv = os.path.join(tmp, "LoincRsnaRadiologyPlaybook.csv")
    with open(playbook_csv, "w", encoding="utf-8") as f:
      f.write(_sample_playbook_csv())
    drug_src = self._create_snomed_drug_dir(tmp)
    vax_csv = os.path.join(tmp, "vaccine_raw.csv")
    with open(vax_csv, "w", encoding="utf-8") as f:
      f.write(
          "snomed_code,preferred_display_term\n"
          "871751006,Hepatitis A virus antigen vaccine product\n"
      )
    out_dir = os.path.join(tmp, "out_all")
    seen_resume_flags: list[bool] = []

    def write_analyte(self, save_csv_path="", resume=False):
      del self
      seen_resume_flags.append(resume)
      with open(save_csv_path, "w", encoding="utf-8") as f:
        f.write(
            "core_analyte,strict_synonyms,lenient_synonyms,LOINC_NUM,"
            "COMPONENT,TIME_ASPCT,SCALE_TYP,CLASSTYPE,COMMON_TEST_RANK,"
            "SYSTEM,PROPERTY,METHOD_TYP,LONG_COMMON_NAME,EXAMPLE_UCUM_UNITS\n"
            "Glucose,['Blood Sugar'],[],2345-7,Glucose,Pt,Qn,1,5,Ser/Plas,"
            "MCnc,,Glucose in Serum or Plasma,mg/dL\n"
        )

    def write_system(self, save_csv_path=""):
      del self
      with open(save_csv_path, "w", encoding="utf-8") as f:
        f.write("canonical,synonym\nSer/Plas,serum\n")

    def write_property(self, save_csv_path="", resume=False):
      del self
      seen_resume_flags.append(resume)
      with open(save_csv_path, "w", encoding="utf-8") as f:
        f.write("property,synonym\nMCnc,mg/dL\n")

    def write_vaccine(self, save_tsv_path=""):
      del self
      with open(save_tsv_path, "w", encoding="utf-8") as f:
        f.write(
            "snomed_code\tpreferred_display_term\tparent_snomed_code\t"
            "parent_preferred_display_term\tpatient_type\t"
            "clinical_variations\tantigens\n"
            "871751006\tHepatitis A vaccine\t\t\tUNKNOWN\t"
            "Hep A | Havrix\tHepatitis A virus antigen\n"
        )

    mock_client = mock.create_autospec(model_client.LLMClient, instance=True)
    with (
        mock.patch.object(
            analyte_builder.AnalyteKBBuilder,
            "build_kb",
            autospec=True,
            side_effect=write_analyte,
        ),
        mock.patch.object(
            system_builder.SystemKBBuilder,
            "build_kb",
            autospec=True,
            side_effect=write_system,
        ),
        mock.patch.object(
            property_builder.PropertyKBBuilder,
            "build_kb",
            autospec=True,
            side_effect=write_property,
        ),
        mock.patch.object(
            vaccine_builder.VaccinesKBBuilder,
            "build_kb",
            autospec=True,
            side_effect=write_vaccine,
        ),
    ):
      cfg = build_all_kbs.KbBuildConfig(
          output_dir=out_dir,
          loinc_csv=loinc_csv,
          rsna_playbook_csv=playbook_csv,
          snomed_drug_dir=drug_src,
          snomed_vaccine_csv=vax_csv,
          max_rank=2000,
          verify_load=True,
      )
      result = build_all_kbs.build_all_kbs(cfg, client=mock_client)
      overwrite_result = build_all_kbs.build_all_kbs(
          build_all_kbs.KbBuildConfig(
              output_dir=out_dir,
              loinc_csv=loinc_csv,
              overwrite=True,
              verify_load=True,
          ),
          client=mock_client,
      )

    self.assertEqual(
        set(result.built_domains),
        {"lab_loinc", "radiology_loinc", "snomed_drug", "snomed_vaccine"},
    )
    self.assertEqual(
        set(result.verified_resources),
        {"LabTest", "RadiologyExam", "Medication", "Immunization"},
    )
    self.assertEqual(overwrite_result.built_domains, ("lab_loinc",))
    self.assertEqual(
        set(overwrite_result.reused_domains),
        {"radiology_loinc", "snomed_drug", "snomed_vaccine"},
    )
    self.assertEqual(
        set(overwrite_result.verified_resources),
        {"LabTest", "RadiologyExam", "Medication", "Immunization"},
    )
    with open(overwrite_result.config_path, "r", encoding="utf-8") as f:
      emitted = yaml.safe_load(f)
    self.assertEqual(emitted, result.coding_config)
    self.assertEqual(seen_resume_flags, [False, False, False, False])

  def test_kb_build_config_repr_hides_api_key(self):
    cfg = build_all_kbs.KbBuildConfig(
        output_dir="/tmp/out", api_key="super-secret-api-key"
    )
    self.assertNotIn("super-secret-api-key", repr(cfg))
    self.assertEqual(cfg.api_key, "super-secret-api-key")

  def test_partial_analyte_kb_fails_and_resumes_missing_rows(self):
    tmp = self.create_tempdir().full_path
    loinc_csv = os.path.join(tmp, "Loinc.csv")
    with open(loinc_csv, "w", encoding="utf-8") as f:
      f.write(
          _sample_loinc_csv()
          + '718-7,Hemoglobin,MCnc,Pt,Bld,Qn,,1,"Hemoglobin [Mass/volume] in'
          ' Blood",g/dL,6,Hgb,Hgb Bld-mCnc,g/dL,Hemoglobin\n'
      )
    out_dir = os.path.join(tmp, "out_resume")
    analyte_header = (
        "core_analyte,strict_synonyms,lenient_synonyms,LOINC_NUM,"
        "COMPONENT,TIME_ASPCT,SCALE_TYP,CLASSTYPE,COMMON_TEST_RANK,"
        "SYSTEM,PROPERTY,METHOD_TYP,LONG_COMMON_NAME,EXAMPLE_UCUM_UNITS\n"
    )
    glucose_row = (
        "Glucose,['Blood Sugar'],[],2345-7,Glucose,Pt,Qn,1,5,Ser/Plas,"
        "MCnc,,Glucose in Serum or Plasma,mg/dL\n"
    )
    hgb_row = (
        "Hemoglobin,['Hgb'],[],718-7,Hemoglobin,Pt,Qn,1,6,Bld,"
        "MCnc,,Hemoglobin in Blood,g/dL\n"
    )
    seen_resume_flags: list[bool] = []
    call_count = 0

    def write_analyte(self, save_csv_path="", resume=False):
      del self
      nonlocal call_count
      call_count += 1
      seen_resume_flags.append(resume)
      with open(save_csv_path, "w", encoding="utf-8") as f:
        if call_count == 1:
          # Simulate transient LLM error dropping 718-7 on initial run.
          f.write(analyte_header + glucose_row)
        else:
          f.write(analyte_header + glucose_row + hgb_row)

    def write_system(self, save_csv_path=""):
      del self
      with open(save_csv_path, "w", encoding="utf-8") as f:
        f.write("canonical,synonym\nSer/Plas,serum\nBld,blood\n")

    def write_property(self, save_csv_path="", resume=False):
      del self, resume
      with open(save_csv_path, "w", encoding="utf-8") as f:
        f.write("property,synonym\nMCnc,mg/dL\n")

    mock_client = mock.create_autospec(model_client.LLMClient, instance=True)
    with (
        mock.patch.object(
            analyte_builder.AnalyteKBBuilder,
            "build_kb",
            autospec=True,
            side_effect=write_analyte,
        ),
        mock.patch.object(
            system_builder.SystemKBBuilder,
            "build_kb",
            autospec=True,
            side_effect=write_system,
        ) as mock_system_build,
        mock.patch.object(
            property_builder.PropertyKBBuilder,
            "build_kb",
            autospec=True,
            side_effect=write_property,
        ) as mock_property_build,
    ):
      cfg = build_all_kbs.KbBuildConfig(
          output_dir=out_dir,
          loinc_csv=loinc_csv,
          max_rank=2000,
          verify_load=True,
      )
      with self.assertRaisesRegex(RuntimeError, r"incomplete.*718-7"):
        build_all_kbs.build_all_kbs(cfg, client=mock_client)
      self.assertFalse(
          os.path.exists(os.path.join(out_dir, "coding_config.yaml"))
      )
      mock_system_build.assert_not_called()
      mock_property_build.assert_not_called()

      # Re-running without --overwrite resumes the partial analyte CSV.
      resumed = build_all_kbs.build_all_kbs(cfg, client=mock_client)
      self.assertEqual(resumed.built_domains, ("lab_loinc",))
      self.assertEqual(resumed.verified_resources, ("LabTest",))
      self.assertEqual(seen_resume_flags, [False, True])
      self.assertEqual(mock_system_build.call_count, 1)
      self.assertEqual(mock_property_build.call_count, 1)

      # Even if system/property files already exist on disk, an incomplete
      # analyte CSV is not silently reused; it resumes missing rows only.
      analyte_path = resumed.coding_config["loinc_analaytes_index_csv_path"]
      with open(analyte_path, "w", encoding="utf-8") as f:
        f.write(analyte_header + glucose_row)
      repaired = build_all_kbs.build_all_kbs(cfg, client=mock_client)
      self.assertEqual(repaired.built_domains, ("lab_loinc",))
      self.assertEqual(seen_resume_flags, [False, True, True])
      self.assertEqual(mock_system_build.call_count, 1)
      self.assertEqual(mock_property_build.call_count, 1)

    # Once complete, re-running with loinc_csv reuses without requiring an API
    # key or LLM calls.
    reused = build_all_kbs.build_all_kbs(
        build_all_kbs.KbBuildConfig(
            output_dir=out_dir,
            loinc_csv=loinc_csv,
            max_rank=2000,
            api_key="",
            skip_llm_without_api_key=False,
            verify_load=True,
        )
    )
    self.assertEqual(reused.built_domains, ())
    self.assertEqual(reused.reused_domains, ("lab_loinc",))

  def test_extract_loinc_zip_lazy_and_skip_llm_without_api_key(self):
    tmp = self.create_tempdir().full_path
    zip_path = os.path.join(tmp, "Loinc_2.81.zip")
    _write_loinc_zip(zip_path, _sample_loinc_csv(), _sample_playbook_csv())
    out_dir = os.path.join(tmp, "out_zip")

    result = build_all_kbs.build_all_kbs(
        build_all_kbs.KbBuildConfig(
            output_dir=out_dir,
            loinc_zip=zip_path,
            skip_llm_without_api_key=True,
            verify_load=True,
        )
    )
    self.assertEqual(result.built_domains, ("radiology_loinc",))
    self.assertEqual(
        result.skipped_domains["lab_loinc"], "missing API key for LLM client"
    )
    self.assertEqual(result.verified_resources, ("RadiologyExam",))

    # Subsequent unrelated run does not resurrect extracted LOINC CSV or crash.
    drug_src = self._create_snomed_drug_dir(tmp)
    second = build_all_kbs.build_all_kbs(
        build_all_kbs.KbBuildConfig(
            output_dir=out_dir,
            snomed_drug_dir=drug_src,
            skip_llm_without_api_key=False,
            verify_load=True,
        )
    )
    self.assertEqual(second.built_domains, ("snomed_drug",))
    self.assertEqual(second.reused_domains, ("radiology_loinc",))

  def test_incomplete_existing_yaml_group_dropped_cleanly(self):
    tmp = self.create_tempdir().full_path
    out_dir = os.path.join(tmp, "out_partial")
    os.makedirs(out_dir, exist_ok=True)
    surviving = os.path.join(out_dir, "analyte.csv")
    with open(surviving, "w", encoding="utf-8") as f:
      f.write("LOINC_NUM\n2345-7\n")
    with open(
        os.path.join(out_dir, "coding_config.yaml"), "w", encoding="utf-8"
    ) as f:
      yaml.safe_dump(
          {
              "loinc_analaytes_index_csv_path": surviving,
              "loinc_system_kb_csv_path": os.path.join(out_dir, "missing.csv"),
          },
          f,
      )

    playbook_csv = os.path.join(tmp, "LoincRsnaRadiologyPlaybook.csv")
    with open(playbook_csv, "w", encoding="utf-8") as f:
      f.write(_sample_playbook_csv())

    result = build_all_kbs.build_all_kbs(
        build_all_kbs.KbBuildConfig(
            output_dir=out_dir,
            rsna_playbook_csv=playbook_csv,
            verify_load=True,
        )
    )
    self.assertEqual(
        set(result.coding_config.keys()),
        {"loinc_rsna_playbook_index_csv_path"},
    )
    self.assertEqual(result.verified_resources, ("RadiologyExam",))

  def test_missing_api_key_and_remote_path_guard(self):
    tmp = self.create_tempdir().full_path
    loinc_csv = os.path.join(tmp, "Loinc.csv")
    with open(loinc_csv, "w", encoding="utf-8") as f:
      f.write(_sample_loinc_csv())
    with self.assertRaisesRegex(ValueError, "--api_key"):
      build_all_kbs.build_all_kbs(
          build_all_kbs.KbBuildConfig(
              output_dir=os.path.join(tmp, "out"),
              loinc_csv=loinc_csv,
              client_type="GEMMA",
              api_key="",
              skip_llm_without_api_key=False,
          )
      )

    # Non-local URI paths must never invoke os.makedirs.
    with mock.patch.object(os, "makedirs", autospec=True) as mock_makedirs:
      build_all_kbs._ensure_dir_for_file("gs://bucket/kbs/coding.yaml")
    mock_makedirs.assert_not_called()

  def test_cli_main_empty_inputs_and_runtime_env_fallback(self):
    out_dir = os.path.join(self.create_tempdir().full_path, "cli_out")
    with (
        mock.patch.dict(
            os.environ,
            {
                "LOINC_CSV": "",
                "LOINC_ZIP": "",
                "RSNA_PLAYBOOK_CSV": "",
                "SNOMED_DRUG_DIR": "",
                "SNOMED_VACCINE_CSV": "",
            },
        ),
        flagsaver.flagsaver(
            output_dir=out_dir,
            loinc_csv="",
            loinc_zip="",
            rsna_playbook_csv="",
            snomed_drug_dir="",
            snomed_vaccine_csv="",
        ),
    ):
      with self.assertLogs(level="WARNING") as logs:
        build_all_kbs.main(["build_all_kbs"])
    self.assertTrue(any("No medical coding KBs" in msg for msg in logs.output))
    self.assertTrue(os.path.isfile(os.path.join(out_dir, "coding_config.yaml")))

    with flagsaver.flagsaver(output_dir=""):
      with self.assertRaisesRegex(app.UsageError, "--output_dir"):
        build_all_kbs.main(["build_all_kbs"])

  def test_require_non_empty_df(self):
    with self.assertRaisesRegex(ValueError, "missing df"):
      build_all_kbs._require_non_empty_df(None, "missing df")
    with self.assertRaisesRegex(ValueError, "empty df"):
      build_all_kbs._require_non_empty_df(pandas.DataFrame(), "empty df")
    df = pandas.DataFrame({"col": [1]})
    self.assertIs(build_all_kbs._require_non_empty_df(df, "unused"), df)

  def test_flag_or_env_fallback_order(self):
    with (
        mock.patch.dict(
            os.environ,
            {"API_KEY": "from_api_key", "GEMINI_API_KEY": "from_gemini"},
            clear=False,
        ),
        flagsaver.flagsaver(api_key="from_flag"),
    ):
      self.assertEqual(
          build_all_kbs._flag_or_env(
              build_all_kbs._API_KEY, "API_KEY", "GEMINI_API_KEY"
          ),
          "from_flag",
      )

    with (
        mock.patch.dict(
            os.environ,
            {"API_KEY": "from_api_key", "GEMINI_API_KEY": "from_gemini"},
            clear=False,
        ),
        flagsaver.flagsaver(api_key=""),
    ):
      self.assertEqual(
          build_all_kbs._flag_or_env(
              build_all_kbs._API_KEY, "API_KEY", "GEMINI_API_KEY"
          ),
          "from_api_key",
      )

    with (
        mock.patch.dict(
            os.environ,
            {"API_KEY": "", "GEMINI_API_KEY": "from_gemini"},
            clear=False,
        ),
        flagsaver.flagsaver(api_key=""),
    ):
      self.assertEqual(
          build_all_kbs._flag_or_env(
              build_all_kbs._API_KEY, "API_KEY", "GEMINI_API_KEY"
          ),
          "from_gemini",
      )

    with (
        mock.patch.dict(
            os.environ,
            {"API_KEY": "", "GEMINI_API_KEY": ""},
            clear=False,
        ),
        flagsaver.flagsaver(api_key=""),
    ):
      self.assertEqual(
          build_all_kbs._flag_or_env(
              build_all_kbs._API_KEY, "API_KEY", "GEMINI_API_KEY"
          ),
          "",
      )

  def test_forwards_batch_size_and_max_attempts_to_llm_builders(self):
    tmp = self.create_tempdir().full_path
    loinc_csv = os.path.join(tmp, "Loinc.csv")
    with open(loinc_csv, "w", encoding="utf-8") as f:
      f.write(_sample_loinc_csv())
    vax_csv = os.path.join(tmp, "vaccine_raw.csv")
    with open(vax_csv, "w", encoding="utf-8") as f:
      f.write(
          "snomed_code,preferred_display_term\n"
          "871751006,Hepatitis A virus antigen vaccine product\n"
      )
    out_dir = os.path.join(tmp, "out_tuning")
    recorded: dict[str, tuple[int, ...]] = {}

    def write_analyte(self, save_csv_path="", resume=False):
      del resume
      recorded["analyte"] = (self.batch_size, self.max_attempts)
      with open(save_csv_path, "w", encoding="utf-8") as f:
        f.write(
            "core_analyte,strict_synonyms,lenient_synonyms,LOINC_NUM,"
            "COMPONENT,TIME_ASPCT,SCALE_TYP,CLASSTYPE,COMMON_TEST_RANK,"
            "SYSTEM,PROPERTY,METHOD_TYP,LONG_COMMON_NAME,EXAMPLE_UCUM_UNITS\n"
            "Glucose,['Blood Sugar'],[],2345-7,Glucose,Pt,Qn,1,5,Ser/Plas,"
            "MCnc,,Glucose in Serum or Plasma,mg/dL\n"
        )

    def write_system(self, save_csv_path=""):
      recorded["system"] = (self.max_attempts,)
      with open(save_csv_path, "w", encoding="utf-8") as f:
        f.write("canonical,synonym\nSer/Plas,serum\n")

    def write_property(self, save_csv_path="", resume=False):
      del resume
      recorded["property"] = (self.max_attempts,)
      with open(save_csv_path, "w", encoding="utf-8") as f:
        f.write("property,synonym\nMCnc,mg/dL\n")

    def write_vaccine(self, save_tsv_path=""):
      recorded["vaccine"] = (self.max_attempts,)
      with open(save_tsv_path, "w", encoding="utf-8") as f:
        f.write(
            "snomed_code\tpreferred_display_term\tparent_snomed_code\t"
            "parent_preferred_display_term\tpatient_type\t"
            "clinical_variations\tantigens\n"
            "871751006\tHepatitis A vaccine\t\t\tUNKNOWN\t"
            "Hep A | Havrix\tHepatitis A virus antigen\n"
        )

    mock_client = mock.create_autospec(model_client.LLMClient, instance=True)
    with (
        mock.patch.object(
            analyte_builder.AnalyteKBBuilder,
            "build_kb",
            autospec=True,
            side_effect=write_analyte,
        ),
        mock.patch.object(
            system_builder.SystemKBBuilder,
            "build_kb",
            autospec=True,
            side_effect=write_system,
        ),
        mock.patch.object(
            property_builder.PropertyKBBuilder,
            "build_kb",
            autospec=True,
            side_effect=write_property,
        ),
        mock.patch.object(
            vaccine_builder.VaccinesKBBuilder,
            "build_kb",
            autospec=True,
            side_effect=write_vaccine,
        ),
        flagsaver.flagsaver(
            output_dir=out_dir,
            loinc_csv=loinc_csv,
            snomed_vaccine_csv=vax_csv,
            batch_size=12,
            max_attempts=7,
            verify_load=False,
        ),
    ):
      cfg = build_all_kbs._config_from_flags()
      build_all_kbs.build_all_kbs(cfg, client=mock_client)

    self.assertEqual(
        recorded,
        {
            "analyte": (12, 7),
            "system": (7,),
            "property": (7,),
            "vaccine": (7,),
        },
    )

  def test_invalid_batch_size_or_max_attempts_raises_value_error(self):
    with self.assertRaisesRegex(ValueError, "batch_size"):
      build_all_kbs.KbBuildConfig(output_dir="/tmp/out", batch_size=0)
    with self.assertRaisesRegex(ValueError, "max_attempts"):
      build_all_kbs.KbBuildConfig(output_dir="/tmp/out", max_attempts=0)


if __name__ == "__main__":
  absltest.main()
