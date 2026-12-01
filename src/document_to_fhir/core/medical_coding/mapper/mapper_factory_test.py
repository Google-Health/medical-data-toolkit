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
import os
import pathlib
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from src.document_to_fhir.common.schema import resources
from src.document_to_fhir.core.medical_coding.mapper import mapper_factory
from src.document_to_fhir.core.medical_coding.mapper import terminology_mapper
from src.document_to_fhir.core.medical_coding.snomed.vaccine.index import snomed_vaccine_index
from src.document_to_fhir.core.medical_coding.snomed.vaccine.query import snomed_vaccine_query_engine


class _UriPath(os.PathLike[str]):

  def __init__(self, uri: str):
    self._uri = uri

  def __fspath__(self) -> str:
    return self._uri


def _sample_mapper_config() -> dict[str, str]:
  return {
      'loinc_analaytes_index_csv_path': '/data/analyte.csv',
      'loinc_system_kb_csv_path': '/data/system.csv',
      'loinc_property_kb_csv_path': '/data/property.csv',
      'loinc_rsna_playbook_index_csv_path': '/data/rsna.csv',
      'snomed_drug_brand_kb_path': '/data/brand.txt',
      'snomed_drug_generic_kb_path': '/data/generic.txt',
      'snomed_drug_substance_kb_path': '/data/substance.txt',
      'snomed_drug_product_kb_path': '/data/product.txt',
      'snomed_drug_substance_variations_path': '/data/variations.txt',
      'snomed_drug_form_kb_path': '/data/form.txt',
      'snomed_drug_route_kb_path': '/data/route.txt',
      'snomed_vaccine_kb_path': '/data/vaccine.tsv',
  }


class MapperFactoryTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    mapper_factory.clear_mapper_registry_cache()
    self.addCleanup(mapper_factory.clear_mapper_registry_cache)

  def _patch_mapper_creators(self):
    mock_loinc = self.enter_context(
        mock.patch.object(mapper_factory, 'create_loinc_mapper', autospec=True)
    )
    mock_drug = self.enter_context(
        mock.patch.object(
            mapper_factory, 'create_snomed_drug_mapper', autospec=True
        )
    )
    mock_vaccine = self.enter_context(
        mock.patch.object(
            mapper_factory, 'create_snomed_vaccine_mapper', autospec=True
        )
    )
    return mock_loinc, mock_drug, mock_vaccine

  def test_get_medical_coding_mapper_registry_returns_isolated_copies(self):
    mock_loinc, mock_drug, mock_vaccine = self._patch_mapper_creators()
    config = _sample_mapper_config()

    first_registry = mapper_factory.get_medical_coding_mapper_registry(config)
    first_registry.pop(resources.LabTest)
    first_registry[resources.MedicalData] = mock.create_autospec(
        terminology_mapper.ITerminologyMapper, instance=True
    )

    second_registry = mapper_factory.get_medical_coding_mapper_registry(config)

    self.assertIsNot(first_registry, second_registry)
    self.assertDictEqual(
        second_registry,
        {
            resources.LabTest: mock_loinc.return_value,
            resources.RadiologyExam: mock_loinc.return_value,
            resources.Medication: mock_drug.return_value,
            resources.Immunization: mock_vaccine.return_value,
        },
    )
    mock_loinc.assert_called_once()
    mock_drug.assert_called_once()
    mock_vaccine.assert_called_once()

  def test_get_medical_coding_mapper_registry_ignores_unrelated_config_keys(
      self,
  ):
    mock_loinc, mock_drug, mock_vaccine = self._patch_mapper_creators()
    config_a = {
        **_sample_mapper_config(),
        'logging_level': 'INFO',
        'max_pdf_pages': 40,
        'supported_types': ['LABORATORY_REPORT'],
    }
    config_b = {
        **_sample_mapper_config(),
        'logging_level': 'DEBUG',
        'max_pdf_pages': 100,
        'RETURN_METADATA': True,
    }

    registry_a = mapper_factory.get_medical_coding_mapper_registry(config_a)
    registry_b = mapper_factory.get_medical_coding_mapper_registry(config_b)

    self.assertDictEqual(registry_a, registry_b)
    mock_loinc.assert_called_once_with(_sample_mapper_config())
    mock_drug.assert_called_once_with(_sample_mapper_config())
    mock_vaccine.assert_called_once_with(_sample_mapper_config())

  def test_get_medical_coding_mapper_registry_reloads_on_kb_path_change(self):
    mock_loinc, _, _ = self._patch_mapper_creators()
    config_a = _sample_mapper_config()
    config_b = {
        **_sample_mapper_config(),
        'loinc_analaytes_index_csv_path': '/data/analyte_v2.csv',
    }

    mapper_factory.get_medical_coding_mapper_registry(config_a)
    mapper_factory.get_medical_coding_mapper_registry(config_b)

    self.assertEqual(mock_loinc.call_count, 2)

  def test_get_medical_coding_mapper_registry_supports_pathlike_values(self):
    mock_loinc, mock_drug, mock_vaccine = self._patch_mapper_creators()
    str_config = _sample_mapper_config()
    path_config = {k: pathlib.PurePosixPath(v) for k, v in str_config.items()}

    registry_from_paths = mapper_factory.get_medical_coding_mapper_registry(
        path_config
    )
    registry_from_strs = mapper_factory.get_medical_coding_mapper_registry(
        str_config
    )

    self.assertDictEqual(registry_from_paths, registry_from_strs)
    mock_loinc.assert_called_once_with(str_config)
    mock_drug.assert_called_once_with(str_config)
    mock_vaccine.assert_called_once_with(str_config)

  @parameterized.named_parameters(
      dict(
          testcase_name='pure_posix_path',
          kb_path=pathlib.PurePosixPath('/data/vaccine.tsv'),
          expected_path='/data/vaccine.tsv',
      ),
      dict(
          testcase_name='uri_pathlike',
          kb_path=_UriPath('gs://bucket/vaccine.tsv'),
          expected_path='gs://bucket/vaccine.tsv',
      ),
  )
  def test_create_snomed_vaccine_mapper_supports_pathlike_value(
      self, kb_path: os.PathLike[str], expected_path: str
  ):
    mock_from_index = self.enter_context(
        mock.patch.object(
            snomed_vaccine_index.SnomedVaccineIndex,
            'from_index_file',
            autospec=True,
        )
    )
    self.enter_context(
        mock.patch.object(
            snomed_vaccine_query_engine,
            'SnomedVaccineQueryEngine',
            autospec=True,
        )
    )

    mapper_factory.create_snomed_vaccine_mapper(
        {'snomed_vaccine_kb_path': kb_path}
    )

    mock_from_index.assert_called_once_with(expected_path)

  def test_clear_mapper_registry_cache_forces_reload(self):
    mock_loinc, _, _ = self._patch_mapper_creators()
    config = _sample_mapper_config()

    mapper_factory.get_medical_coding_mapper_registry(config)
    mapper_factory.clear_mapper_registry_cache()
    mapper_factory.get_medical_coding_mapper_registry(config)

    self.assertEqual(mock_loinc.call_count, 2)

  def test_get_medical_coding_mapper_registry_rejects_non_mapping(self):
    invalid_config: Any = None
    with self.assertRaisesRegex(ValueError, 'config must be a Mapping\\.'):
      mapper_factory.get_medical_coding_mapper_registry(invalid_config)

  def test_get_medical_coding_mapper_registry_handles_unhashable_kb_value(self):
    config: dict[str, Any] = dict(_sample_mapper_config())
    config['loinc_analaytes_index_csv_path'] = ['/data/analyte.csv']

    with self.assertRaisesRegex(
        ValueError, 'loinc_analaytes_index_csv_path is required in config\\.'
    ):
      mapper_factory.get_medical_coding_mapper_registry(config)

  def test_allow_partial_registry_loads_only_configured_domains(self):
    mock_loinc, mock_drug, mock_vaccine = self._patch_mapper_creators()
    lab_only_config = {
        'loinc_analaytes_index_csv_path': '/data/analyte.csv',
        'loinc_system_kb_csv_path': '/data/system.csv',
        'loinc_property_kb_csv_path': '/data/property.csv',
    }
    registry = mapper_factory.get_medical_coding_mapper_registry(
        lab_only_config, allow_partial=True
    )
    self.assertEqual(set(registry.keys()), {resources.LabTest})
    mock_loinc.assert_called_once_with(lab_only_config, allow_partial=True)
    mock_drug.assert_not_called()
    mock_vaccine.assert_not_called()

    empty_registry = mapper_factory.get_medical_coding_mapper_registry(
        {}, allow_partial=True
    )
    self.assertEqual(empty_registry, {})

  def test_allow_partial_rejects_incomplete_lab_axis_group(self):
    with self.assertRaisesRegex(
        ValueError, 'loinc_system_kb_csv_path is required in config\\.'
    ):
      mapper_factory.create_loinc_mapper(
          {'loinc_analaytes_index_csv_path': '/data/analyte.csv'},
          allow_partial=True,
      )

  @parameterized.named_parameters(
      dict(testcase_name='int_value', bad_value=123),
      dict(testcase_name='bool_value', bad_value=True),
      dict(testcase_name='list_value', bad_value=['/data/vaccine.tsv']),
  )
  def test_allow_partial_rejects_non_path_values(self, bad_value: Any):
    with self.assertRaisesRegex(
        ValueError, 'Invalid path value for snomed_vaccine_kb_path'
    ):
      mapper_factory.get_medical_coding_mapper_registry(
          {'snomed_vaccine_kb_path': bad_value}, allow_partial=True
      )

  def test_allow_partial_ignores_none_and_empty_string_values(self):
    self.assertEqual(
        mapper_factory.get_medical_coding_mapper_registry(
            {
                'snomed_vaccine_kb_path': None,
                'loinc_rsna_playbook_index_csv_path': '',
            },
            allow_partial=True,
        ),
        {},
    )

  def test_get_medical_coding_mapper_registry_from_yaml(self):
    mock_loinc, mock_drug, mock_vaccine = self._patch_mapper_creators()
    yaml_file = self.create_tempfile(
        content='snomed_vaccine_kb_path: /data/vaccine.tsv\n'
    )
    registry = mapper_factory.get_medical_coding_mapper_registry_from_yaml(
        yaml_file.full_path
    )
    self.assertEqual(set(registry.keys()), {resources.Immunization})
    mock_loinc.assert_not_called()
    mock_drug.assert_not_called()
    mock_vaccine.assert_called_once_with(
        {'snomed_vaccine_kb_path': '/data/vaccine.tsv'}
    )

  def test_from_yaml_empty_returns_empty_and_falsy_non_mapping_raises(self):
    empty_yaml = self.create_tempfile(content='# comment only\n')
    self.assertEqual(
        mapper_factory.get_medical_coding_mapper_registry_from_yaml(
            empty_yaml.full_path
        ),
        {},
    )
    for bad_content in ('[]\n', 'false\n', '0\n', '""\n'):
      bad_yaml = self.create_tempfile(content=bad_content)
      with self.assertRaisesRegex(ValueError, 'Expected mapping'):
        mapper_factory.get_medical_coding_mapper_registry_from_yaml(
            bad_yaml.full_path
        )


if __name__ == '__main__':
  absltest.main()
