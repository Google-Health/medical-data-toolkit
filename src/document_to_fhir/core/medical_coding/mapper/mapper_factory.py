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
"""Factory for creating and caching terminology mappers and registries."""

from collections.abc import Mapping
import functools
import os
from typing import Any

import immutabledict
import yaml

from src.document_to_fhir.common import file_util
from src.document_to_fhir.common.schema import resources
from src.document_to_fhir.core.medical_coding.loinc.laboratory import query as lab_query
from src.document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.core_analyte import index as analyte_index_lib
from src.document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.property import mapper as property_mapper_lib
from src.document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.scale_type import mapper as scale_mapper_lib
from src.document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.system import mapper as systems_mapper
from src.document_to_fhir.core.medical_coding.loinc.radiology import query as rsna_query
from src.document_to_fhir.core.medical_coding.mapper import terminology_mapper
from src.document_to_fhir.core.medical_coding.mapper.terminology_mappers import loinc_terminology_mapper
from src.document_to_fhir.core.medical_coding.mapper.terminology_mappers import snomed_drug_terminology_mapper
from src.document_to_fhir.core.medical_coding.mapper.terminology_mappers import snomed_vaccine_terminology_mapper
from src.document_to_fhir.core.medical_coding.snomed.drug.index import brand_index
from src.document_to_fhir.core.medical_coding.snomed.drug.index import form_index
from src.document_to_fhir.core.medical_coding.snomed.drug.index import generic_index
from src.document_to_fhir.core.medical_coding.snomed.drug.index import product_index
from src.document_to_fhir.core.medical_coding.snomed.drug.index import route_index
from src.document_to_fhir.core.medical_coding.snomed.drug.index import substance_index
from src.document_to_fhir.core.medical_coding.snomed.drug.index import substance_variations_index
from src.document_to_fhir.core.medical_coding.snomed.drug.query import snomed_drug_query_engine
from src.document_to_fhir.core.medical_coding.snomed.vaccine.index import snomed_vaccine_index
from src.document_to_fhir.core.medical_coding.snomed.vaccine.query import snomed_vaccine_query_engine

_LOINC_LAB_KEYS: tuple[str, ...] = (
    'loinc_analaytes_index_csv_path',
    'loinc_system_kb_csv_path',
    'loinc_property_kb_csv_path',
)
_LOINC_RADIOLOGY_KEYS: tuple[str, ...] = ('loinc_rsna_playbook_index_csv_path',)
_SNOMED_DRUG_KEYS: tuple[str, ...] = (
    'snomed_drug_brand_kb_path',
    'snomed_drug_generic_kb_path',
    'snomed_drug_substance_kb_path',
    'snomed_drug_product_kb_path',
    'snomed_drug_substance_variations_path',
    'snomed_drug_form_kb_path',
    'snomed_drug_route_kb_path',
)
_SNOMED_VACCINE_KEYS: tuple[str, ...] = ('snomed_vaccine_kb_path',)

_MAPPER_CONFIG_KEYS: tuple[str, ...] = (
    _LOINC_LAB_KEYS
    + _LOINC_RADIOLOGY_KEYS
    + _SNOMED_DRUG_KEYS
    + _SNOMED_VACCINE_KEYS
)


def _has_any_key(config: Mapping[str, Any], keys: tuple[str, ...]) -> bool:
  """Returns True if any key in keys has a non-empty value in config."""
  for key in keys:
    val = config.get(key)
    if isinstance(val, os.PathLike):
      val = os.fspath(val)
    if val:
      return True
  return False


def _get_config_variable(config: Mapping[str, Any], key: str) -> Any:
  """Gets a configuration variable, raising ValueError if missing or empty.

  Args:
    config: The configuration mapping.
    key: The configuration key to retrieve.

  Returns:
    The configuration value.

  Raises:
    ValueError: If the configuration variable is missing or empty.
  """
  if not isinstance(config, Mapping):
    raise ValueError(f'{key} is required in config.')
  val = config.get(key)
  if isinstance(val, os.PathLike):
    val = os.fspath(val)
  if not val:
    raise ValueError(f'{key} is required in config.')
  return val


def create_loinc_mapper(
    config: Mapping[str, Any],
    *,
    allow_partial: bool = False,
) -> loinc_terminology_mapper.LoincTerminologyMapper:
  """Creates the LOINC terminology mapper based on configuration.

  Args:
    config: Mapping containing LOINC lab axis and/or radiology playbook paths.
    allow_partial: If `False` (default), requires both lab and radiology LOINC
      KB paths. If `True`, loads whichever complete group (lab and/or radiology)
      is present in `config`.

  Returns:
    A configured `LoincTerminologyMapper` instance.

  Raises:
    ValueError: If `config` is not a `Mapping`, contains an invalid path value,
      is missing required keys for a requested group, or has neither lab nor
      radiology keys when `allow_partial=True`.
  """
  if not allow_partial:
    require_lab = True
    require_radiology = True
  else:
    if not isinstance(config, Mapping):
      raise ValueError('config must be a Mapping.')
    require_lab = _has_any_key(config, _LOINC_LAB_KEYS)
    require_radiology = _has_any_key(config, _LOINC_RADIOLOGY_KEYS)
    if not require_lab and not require_radiology:
      raise ValueError(
          'At least one LOINC KB group (lab or radiology) is required in'
          ' config.'
      )

  lab_query_engine = None
  if require_lab:
    loinc_analaytes_index_csv_path = _get_config_variable(
        config, 'loinc_analaytes_index_csv_path'
    )
    loinc_system_kb_csv_path = _get_config_variable(
        config, 'loinc_system_kb_csv_path'
    )
    loinc_property_kb_csv_path = _get_config_variable(
        config, 'loinc_property_kb_csv_path'
    )
    analyte_index = analyte_index_lib.AnalytesIndex.from_csv(
        loinc_analaytes_index_csv_path
    )
    system_mapper = systems_mapper.SpecimenToSystemMapper.from_csv(
        loinc_system_kb_csv_path
    )
    property_mapper = property_mapper_lib.UnitToPropertyMapper.from_csv(
        loinc_property_kb_csv_path
    )
    scale_mapper = scale_mapper_lib.ScaleMapper()
    lab_query_engine = lab_query.LaboratoryLoincQueryEngine(
        analyte_index=analyte_index,
        system_mapper=system_mapper,
        scale_mapper=scale_mapper,
        property_mapper=property_mapper,
    )

  radiology_query_engine = None
  if require_radiology:
    loinc_rsna_playbook_index_csv_path = _get_config_variable(
        config, 'loinc_rsna_playbook_index_csv_path'
    )
    radiology_query_engine = rsna_query.RsnaPlaybookQueryEngine.from_csv(
        loinc_rsna_playbook_index_csv_path
    )

  return loinc_terminology_mapper.LoincTerminologyMapper(
      lab_query_engine=lab_query_engine,
      radiology_query_engine=radiology_query_engine,
  )


def create_snomed_drug_mapper(
    config: Mapping[str, Any],
) -> snomed_drug_terminology_mapper.SnomedDrugTerminologyMapper:
  """Creates the SNOMED DRUG terminology mapper based on configuration."""
  snomed_drug_brand_kb_path = _get_config_variable(
      config, 'snomed_drug_brand_kb_path'
  )
  snomed_drug_generic_kb_path = _get_config_variable(
      config, 'snomed_drug_generic_kb_path'
  )
  snomed_drug_substance_kb_path = _get_config_variable(
      config, 'snomed_drug_substance_kb_path'
  )
  snomed_drug_product_kb_path = _get_config_variable(
      config, 'snomed_drug_product_kb_path'
  )
  snomed_drug_substance_variations_path = _get_config_variable(
      config, 'snomed_drug_substance_variations_path'
  )
  snomed_drug_form_kb_path = _get_config_variable(
      config, 'snomed_drug_form_kb_path'
  )
  snomed_drug_route_kb_path = _get_config_variable(
      config, 'snomed_drug_route_kb_path'
  )

  snomed_brand_idx = brand_index.BrandIndex.from_index_file(
      snomed_drug_brand_kb_path
  )
  snomed_generic_idx = generic_index.GenericIndex.from_index_file(
      snomed_drug_generic_kb_path
  )
  snomed_substance_idx = substance_index.SubstanceIndex.from_index_file(
      snomed_drug_substance_kb_path
  )
  snomed_product_idx = product_index.ProductIndex.from_index_file(
      snomed_drug_product_kb_path
  )
  snomed_substance_variations_idx = (
      substance_variations_index.SubstanceVariationsIndex.from_index_file(
          snomed_drug_substance_variations_path
      )
  )
  snomed_form_idx = form_index.FormIndex.from_index_file(
      snomed_drug_form_kb_path
  )
  snomed_route_idx = route_index.RouteIndex.from_index_file(
      snomed_drug_route_kb_path
  )

  snomed_query_engine = snomed_drug_query_engine.SnomedDrugQueryEngine(
      brand_idx=snomed_brand_idx,
      generic_idx=snomed_generic_idx,
      substance_idx=snomed_substance_idx,
      product_idx=snomed_product_idx,
      substance_variations_idx=snomed_substance_variations_idx,
      form_idx=snomed_form_idx,
      route_idx=snomed_route_idx,
  )
  return snomed_drug_terminology_mapper.SnomedDrugTerminologyMapper(
      snomed_query_engine
  )


def create_snomed_vaccine_mapper(
    config: Mapping[str, Any],
) -> snomed_vaccine_terminology_mapper.SnomedVaccineTerminologyMapper:
  """Creates the SNOMED vaccine terminology mapper based on configuration."""
  snomed_vaccine_kb_path = _get_config_variable(
      config, 'snomed_vaccine_kb_path'
  )
  vaccine_index = (
      snomed_vaccine_index.SnomedVaccineIndex.from_index_file(
          snomed_vaccine_kb_path
      )
  )
  vaccine_query_engine = (
      snomed_vaccine_query_engine.SnomedVaccineQueryEngine(
          vaccine_index=vaccine_index
      )
  )
  return snomed_vaccine_terminology_mapper.SnomedVaccineTerminologyMapper(
      vaccine_query_engine
  )


@functools.lru_cache(maxsize=1)
def _get_cached_medical_coding_mapper_registry(
    frozen_config: immutabledict.immutabledict[str, str | bytes],
    allow_partial: bool = False,
) -> immutabledict.immutabledict[
    type[resources.MedicalData], terminology_mapper.ITerminologyMapper
]:
  """Builds and caches the immutable terminology mapper registry."""
  if not allow_partial:
    loinc_mapper = create_loinc_mapper(frozen_config)
    return immutabledict.immutabledict({
        resources.LabTest: loinc_mapper,
        resources.RadiologyExam: loinc_mapper,
        resources.Medication: create_snomed_drug_mapper(frozen_config),
        resources.Immunization: create_snomed_vaccine_mapper(frozen_config),
    })

  registry: dict[
      type[resources.MedicalData], terminology_mapper.ITerminologyMapper
  ] = {}
  has_lab = _has_any_key(frozen_config, _LOINC_LAB_KEYS)
  has_rad = _has_any_key(frozen_config, _LOINC_RADIOLOGY_KEYS)
  if has_lab and has_rad:
    loinc_mapper = create_loinc_mapper(frozen_config)
  elif has_lab or has_rad:
    loinc_mapper = create_loinc_mapper(frozen_config, allow_partial=True)
  else:
    loinc_mapper = None

  if loinc_mapper is not None:
    if has_lab:
      registry[resources.LabTest] = loinc_mapper
    if has_rad:
      registry[resources.RadiologyExam] = loinc_mapper

  if _has_any_key(frozen_config, _SNOMED_DRUG_KEYS):
    registry[resources.Medication] = create_snomed_drug_mapper(frozen_config)

  if _has_any_key(frozen_config, _SNOMED_VACCINE_KEYS):
    registry[resources.Immunization] = create_snomed_vaccine_mapper(
        frozen_config
    )

  return immutabledict.immutabledict(registry)


def clear_mapper_registry_cache() -> None:
  """Clears the cached terminology mapper registry."""
  _get_cached_medical_coding_mapper_registry.cache_clear()


def get_medical_coding_mapper_registry(
    config: Mapping[str, Any],
    *,
    allow_partial: bool = False,
) -> dict[type[resources.MedicalData], terminology_mapper.ITerminologyMapper]:
  """Creates the mapper registry mapping resource types to terminology mappers.

  Args:
    config: Mapping of KB config keys to file paths.
    allow_partial: If `False` (default), requires all four terminology domains
      (LOINC lab, LOINC radiology, SNOMED drug, and SNOMED vaccine). If `True`,
      loads only the configured domains (returning `{}` when none are set) while
      still requiring complete key groups for any started domain.

  Returns:
    A dictionary mapping `MedicalData` subclasses to initialized mappers.

  Raises:
    ValueError: If `config` is not a `Mapping`, contains a non-path value for
      any known KB config key, or is missing required keys.
  """
  if not isinstance(config, Mapping):
    raise ValueError('config must be a Mapping.')
  mapper_config: dict[str, str | bytes] = {}
  for key in _MAPPER_CONFIG_KEYS:
    value = config.get(key)
    if value is None:
      continue
    if isinstance(value, os.PathLike):
      value = os.fspath(value)
    if not isinstance(value, (str, bytes)):
      if allow_partial:
        raise ValueError(
            f'Invalid path value for {key}: expected str, bytes, or'
            f' os.PathLike, got {type(value).__name__}.'
        )
      continue
    if value:
      mapper_config[key] = value
  return dict(
      _get_cached_medical_coding_mapper_registry(
          immutabledict.immutabledict(mapper_config),
          allow_partial=allow_partial,
      )
  )


def get_medical_coding_mapper_registry_from_yaml(
    yaml_path: str | os.PathLike[str],
    *,
    allow_partial: bool = True,
) -> dict[type[resources.MedicalData], terminology_mapper.ITerminologyMapper]:
  """Loads coding KB config from YAML and builds the mapper registry.

  Args:
    yaml_path: Path to a YAML file mapping KB config keys to file paths. An
      empty or comment-only YAML file is treated as `{}`.
    allow_partial: Passed to `get_medical_coding_mapper_registry`; defaults to
      `True` so YAML configs may specify any subset of terminology domains.

  Returns:
    A dictionary mapping `MedicalData` subclasses to initialized mappers.

  Raises:
    ValueError: If the parsed YAML content is not `None` and not a `Mapping`, or
      if any configured domain has missing or invalid path values.
  """
  with file_util.open_file(os.fspath(yaml_path), 'r') as f:
    parsed = yaml.safe_load(f)
  if parsed is None:
    parsed = {}
  if not isinstance(parsed, Mapping):
    raise ValueError(
        f'Expected mapping in coding YAML config {os.fspath(yaml_path)}.'
    )
  return get_medical_coding_mapper_registry(parsed, allow_partial=allow_partial)
