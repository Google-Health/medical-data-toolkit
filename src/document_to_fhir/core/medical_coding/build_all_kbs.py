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
"""Unified offline CLI to build all medical coding knowledge bases.

Orchestrates offline knowledge base construction across all four coding domains
supported by `mapper_factory`:
  1. Laboratory LOINC Axes (`core_analyte`, `system`, `property`)
  2. Radiology LOINC Playbook (`rsna_playbook_index.csv`)
  3. SNOMED-CT Drug (`SubstanceVariations.txt` + 6 master tables in-place)
  4. SNOMED-CT Vaccine (`SnomedVaccineIndex.tsv`)

Each domain runs when its required local licensed inputs are supplied and writes
derived outputs under `--output_dir`, emitting `<output_dir>/coding_config.yaml`
verified with `mapper_factory`.
"""

from collections.abc import Callable, Sequence
import csv
import dataclasses
import os
import posixpath
import shutil
import zipfile

from absl import app
from absl import flags
from absl import logging
import immutabledict
import pandas
import yaml

from src.document_to_fhir.common import file_util
from src.document_to_fhir.common import model_client
from src.document_to_fhir.core.medical_coding.loinc.common import utils as loinc_utils
from src.document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.core_analyte import builder as analyte_builder
from src.document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.property import builder as property_builder
from src.document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.system import builder as system_builder
from src.document_to_fhir.core.medical_coding.loinc.radiology import builder as radiology_builder
from src.document_to_fhir.core.medical_coding.mapper import mapper_factory
from src.document_to_fhir.core.medical_coding.snomed.drug import utils as snomed_drug_utils
from src.document_to_fhir.core.medical_coding.snomed.drug.axes_kb.substance_variations import builder as substance_variations_builder
from src.document_to_fhir.core.medical_coding.snomed.vaccine.axes_kb import builder as vaccine_builder

DEFAULT_CONFIG_FILENAME = "coding_config.yaml"
_LOINC_TABLE_FILENAME = "Loinc.csv"
_LOINC_NUM_COLUMN = "LOINC_NUM"
_RSNA_PLAYBOOK_FILENAME = "LoincRsnaRadiologyPlaybook.csv"

_LAB_LOINC_TEMPLATES: immutabledict.immutabledict[str, str] = (
    immutabledict.immutabledict({
        "loinc_analaytes_index_csv_path": "analyte_records_top_{max_rank}.csv",
        "loinc_system_kb_csv_path": "loinc_axis_system_kb_top_{max_rank}.csv",
        "loinc_property_kb_csv_path": (
            "loinc_axis_property_kb_top_{max_rank}.csv"
        ),
    })
)
_RADIOLOGY_CONFIG_KEY = "loinc_rsna_playbook_index_csv_path"
_SNOMED_DRUG_MASTER_FILES: immutabledict.immutabledict[str, str] = (
    immutabledict.immutabledict({
        "snomed_drug_brand_kb_path": "BrandMaster.txt",
        "snomed_drug_generic_kb_path": "GenericMaster.txt",
        "snomed_drug_substance_kb_path": "SubstanceMaster.txt",
        "snomed_drug_product_kb_path": "ProductMaster.txt",
        "snomed_drug_form_kb_path": "DrugFormMaster.txt",
        "snomed_drug_route_kb_path": "RouteOfAdministrationMaster.txt",
    })
)
_SUBSTANCE_VARIATIONS_KEY = "snomed_drug_substance_variations_path"
_VACCINE_CONFIG_KEY = "snomed_vaccine_kb_path"

_DOMAIN_CONFIG_KEYS: immutabledict.immutabledict[str, tuple[str, ...]] = (
    immutabledict.immutabledict({
        "lab_loinc": tuple(_LAB_LOINC_TEMPLATES),
        "radiology_loinc": (_RADIOLOGY_CONFIG_KEY,),
        "snomed_drug": (*_SNOMED_DRUG_MASTER_FILES, _SUBSTANCE_VARIATIONS_KEY),
        "snomed_vaccine": (_VACCINE_CONFIG_KEY,),
    })
)

_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir",
    "",
    "Root output directory for derived KBs and coding_config.yaml.",
)
_LOINC_CSV = flags.DEFINE_string(
    "loinc_csv",
    "",
    "Path to official master LOINC CSV (defaults to $LOINC_CSV).",
)
_LOINC_ZIP = flags.DEFINE_string(
    "loinc_zip",
    "",
    "Path to manually downloaded official LOINC release ZIP containing"
    " Loinc.csv and optionally LoincRsnaRadiologyPlaybook.csv (defaults to"
    " $LOINC_ZIP).",
)
_RSNA_PLAYBOOK_CSV = flags.DEFINE_string(
    "rsna_playbook_csv",
    "",
    "Path to official LoincRsnaRadiologyPlaybook.csv (defaults to"
    " $RSNA_PLAYBOOK_CSV).",
)
_SNOMED_DRUG_DIR = flags.DEFINE_string(
    "snomed_drug_dir",
    "",
    "Directory containing the 6 SNOMED-CT Drug Master .txt files (defaults to"
    " $SNOMED_DRUG_DIR).",
)
_SNOMED_VACCINE_CSV = flags.DEFINE_string(
    "snomed_vaccine_csv",
    "",
    "Path to raw CSV of SNOMED vaccine codes and preferred terms (defaults to"
    " $SNOMED_VACCINE_CSV).",
)
_CLIENT_TYPE = flags.DEFINE_string(
    "client_type",
    "gemma",
    "LLM client type for Lab LOINC and SNOMED Vaccine builders"
    " (gemini, gemma, litellm).",
)
_MODEL_NAME = flags.DEFINE_string(
    "model_name",
    "gemma-4-26b-a4b-it",
    "LLM model name for Lab LOINC and SNOMED Vaccine builders.",
)
_API_KEY = flags.DEFINE_string(
    "api_key",
    "",
    "API key for LLM-backed KB builders (defaults to $API_KEY /"
    " $GEMINI_API_KEY).",
)
_MAX_RANK = flags.DEFINE_integer(
    "max_rank", 2000, "Maximum LOINC COMMON_TEST_RANK for Lab LOINC axes."
)
_WORKERS = flags.DEFINE_integer(
    "workers", 10, "Parallel worker threads for Lab LOINC LLM builders."
)
_BATCH_SIZE = flags.DEFINE_integer(
    "batch_size",
    5,
    "Number of LOINC rows per LLM request in Lab Analyte KB generation"
    " (default 5; for large 20K LOINC builds with high-output models, pass"
    " e.g. --batch_size=50).",
    lower_bound=1,
)
_MAX_ATTEMPTS = flags.DEFINE_integer(
    "max_attempts",
    4,
    "Maximum LLM retry attempts per batch/stage across all LLM-backed KB"
    " builders (unifies on 4 by default, overriding VaccinesKBBuilder's"
    " standalone default of 3; for large 20K LOINC builds, pass e.g."
    " --max_attempts=100 to avoid dropped rows under transient rate limits).",
    lower_bound=1,
)
_OVERWRITE = flags.DEFINE_bool(
    "overwrite",
    False,
    "Rebuild enabled domain KBs from scratch even if outputs already exist.",
)
_SKIP_LLM_WITHOUT_API_KEY = flags.DEFINE_bool(
    "skip_llm_without_api_key",
    False,
    "When true, skip LLM-backed domains if --api_key is unset instead of"
    " failing.",
)
_VERIFY_LOAD = flags.DEFINE_bool(
    "verify_load",
    True,
    "Verify the emitted coding_config.yaml loads cleanly via mapper_factory.",
)


@dataclasses.dataclass(frozen=True)
class KbBuildConfig:
  """Configuration for unified medical coding KB construction."""

  output_dir: str
  loinc_csv: str = ""
  loinc_zip: str = ""
  rsna_playbook_csv: str = ""
  snomed_drug_dir: str = ""
  snomed_vaccine_csv: str = ""
  client_type: str = "gemma"
  model_name: str = "gemma-4-26b-a4b-it"
  api_key: str = dataclasses.field(default="", repr=False)
  max_rank: int = 2000
  workers: int = 10
  overwrite: bool = False
  skip_llm_without_api_key: bool = False
  verify_load: bool = True
  batch_size: int = 5
  max_attempts: int = 4

  def __post_init__(self) -> None:
    if self.batch_size < 1:
      raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
    if self.max_attempts < 1:
      raise ValueError(f"max_attempts must be >= 1, got {self.max_attempts}")


@dataclasses.dataclass(frozen=True)
class KbBuildResult:
  """Summary of a unified KB build execution."""

  config_path: str
  built_domains: tuple[str, ...]
  reused_domains: tuple[str, ...]
  skipped_domains: dict[str, str]
  coding_config: dict[str, str]
  verified_resources: tuple[str, ...]


def _is_local_path(path: str) -> bool:
  if "://" in path:
    return False
  return True


def _normalize_path(path: str) -> str:
  cleaned = path.strip()
  if not cleaned:
    return ""
  if _is_local_path(cleaned):
    return os.path.abspath(os.path.expanduser(cleaned))
  return cleaned


def _ensure_dir_for_file(filepath: str) -> None:
  """Creates parent directories for local filesystem paths."""
  if _is_local_path(filepath):
    parent = os.path.dirname(filepath)
    if parent:
      os.makedirs(parent, exist_ok=True)


def _is_non_empty_file(filepath: str) -> bool:
  """Returns True when filepath exists and is non-empty on local filesystems."""
  if not file_util.file_exists(filepath):
    return False
  if _is_local_path(filepath) and os.path.isfile(filepath):
    return os.path.getsize(filepath) > 0
  return True


def _require_non_empty_df(
    df: pandas.DataFrame | None, error_message: str
) -> pandas.DataFrame:
  """Returns df when non-empty, otherwise raises ValueError."""
  if df is None or df.empty:
    raise ValueError(error_message)
  return df


def _extract_zip_member(zf: zipfile.ZipFile, member: str, dst_path: str) -> str:
  """Extracts a single member from an open ZipFile to dst_path."""
  _ensure_dir_for_file(dst_path)
  with zf.open(member) as src, file_util.open_file(dst_path, "wb") as dst:
    shutil.copyfileobj(src, dst)
  return dst_path


def extract_loinc_zip(
    zip_path: str, extract_dir: str
) -> tuple[str, str | None]:
  """Extracts Loinc.csv and optional RSNA Playbook CSV from a LOINC ZIP.

  Args:
    zip_path: Path to a manually downloaded official LOINC release ZIP archive.
    extract_dir: Directory where extracted CSV files are written.

  Returns:
    A 2-tuple `(loinc_csv_path, rsna_playbook_csv_path)` pointing to the
    extracted `Loinc.csv` and, when present in the archive, the extracted
    `LoincRsnaRadiologyPlaybook.csv` (`None` if the playbook CSV is absent).

  Raises:
    ValueError: If `zip_path` is not a valid ZIP archive or does not contain
      `Loinc.csv`.
  """
  try:
    with (
        file_util.open_file(zip_path, "rb") as zip_stream,
        zipfile.ZipFile(zip_stream) as zf,
    ):
      members = zf.namelist()
      loinc_member = next(
          (
              name
              for name in members
              if name == _LOINC_TABLE_FILENAME
              or name.endswith(f"LoincTable/{_LOINC_TABLE_FILENAME}")
          ),
          None,
      )
      if not loinc_member:
        raise ValueError(
            f"LOINC release archive {zip_path} missing {_LOINC_TABLE_FILENAME}."
        )
      loinc_out = _extract_zip_member(
          zf, loinc_member, os.path.join(extract_dir, _LOINC_TABLE_FILENAME)
      )

      playbook_member = next(
          (
              name
              for name in members
              if posixpath.basename(name) == _RSNA_PLAYBOOK_FILENAME
          ),
          None,
      )
      playbook_out: str | None = None
      if playbook_member:
        playbook_out = _extract_zip_member(
            zf,
            playbook_member,
            os.path.join(extract_dir, _RSNA_PLAYBOOK_FILENAME),
        )
  except zipfile.BadZipFile as exc:
    raise ValueError(f"{zip_path} is not a valid ZIP archive.") from exc
  return loinc_out, playbook_out


def _lab_loinc_paths(output_dir: str, max_rank: int) -> dict[str, str]:
  """Returns canonical output paths for the three Lab LOINC axes."""
  lab_dir = os.path.join(output_dir, "loinc", "laboratory")
  return {
      key: os.path.join(lab_dir, template.format(max_rank=max_rank))
      for key, template in _LAB_LOINC_TEMPLATES.items()
  }


def _missing_analyte_loinc_nums(
    analyte_path: str, df_loinc: pandas.DataFrame
) -> set[str]:
  """Returns expected LOINC_NUM values missing from an analyte KB CSV."""
  if _LOINC_NUM_COLUMN not in df_loinc.columns:
    raise ValueError(
        f"Column {_LOINC_NUM_COLUMN} not found in LOINC DataFrame."
    )
  expected = {
      str(code).strip()
      for code in df_loinc[_LOINC_NUM_COLUMN].dropna()
      if str(code).strip()
  }
  if not expected or not _is_non_empty_file(analyte_path):
    return expected
  try:
    with file_util.open_file(analyte_path, "r", encoding="utf-8-sig") as f:
      df_existing = pandas.read_csv(f, usecols=[_LOINC_NUM_COLUMN], dtype=str)
  except (
      OSError,
      ValueError,
      KeyError,
      pandas.errors.EmptyDataError,
      pandas.errors.ParserError,
  ):
    return expected
  present = {
      str(code).strip()
      for code in df_existing[_LOINC_NUM_COLUMN].dropna()
      if str(code).strip()
  }
  return expected - present


def _build_lab_loinc(
    cfg: KbBuildConfig,
    output_dir: str,
    df_loinc: pandas.DataFrame,
    llm_client: model_client.LLMClient,
) -> dict[str, str]:
  """Builds core_analyte, system, and property Lab LOINC KBs."""
  outputs = _lab_loinc_paths(output_dir, cfg.max_rank)
  for path in outputs.values():
    _ensure_dir_for_file(path)

  analyte_path = outputs["loinc_analaytes_index_csv_path"]
  missing_before = (
      set()
      if cfg.overwrite
      else _missing_analyte_loinc_nums(analyte_path, df_loinc)
  )
  if cfg.overwrite or missing_before:
    analyte_builder.AnalyteKBBuilder(
        df_loinc=df_loinc,
        client_inst=llm_client,
        workers=cfg.workers,
        batch_size=cfg.batch_size,
        max_attempts=cfg.max_attempts,
    ).build_kb(
        save_csv_path=analyte_path,
        resume=not cfg.overwrite and _is_non_empty_file(analyte_path),
    )
  missing_after = _missing_analyte_loinc_nums(analyte_path, df_loinc)
  if missing_after:
    sample = ", ".join(sorted(missing_after)[:5])
    raise RuntimeError(
        f"Analyte KB {analyte_path} is incomplete: {len(missing_after)}"
        f" LOINC code(s) missing after build (sample: {sample}). Re-run"
        " without --overwrite to resume the remaining rows."
    )

  system_path = outputs["loinc_system_kb_csv_path"]
  if cfg.overwrite or not _is_non_empty_file(system_path):
    system_builder.SystemKBBuilder(
        df_loinc=df_loinc,
        client=llm_client,
        workers=cfg.workers,
        max_attempts=cfg.max_attempts,
    ).build_kb(save_csv_path=system_path)

  property_path = outputs["loinc_property_kb_csv_path"]
  if cfg.overwrite or not _is_non_empty_file(property_path):
    property_builder.PropertyKBBuilder(
        df_loinc=df_loinc,
        client=llm_client,
        workers=cfg.workers,
        max_attempts=cfg.max_attempts,
    ).build_kb(save_csv_path=property_path, resume=False)

  return outputs


def _build_radiology_loinc(
    output_csv: str,
    playbook_csv: str,
    master_loinc_csv: str | None,
) -> dict[str, str]:
  """Builds normalized RSNA Radiology Playbook index CSV (deterministic).

  Args:
    output_csv: Destination path for the normalized playbook index CSV.
    playbook_csv: Path to the official `LoincRsnaRadiologyPlaybook.csv`.
    master_loinc_csv: Optional path to `Loinc.csv`. When `None`, builds the
      playbook index without `COMMON_TEST_RANK` or `RELATEDNAMES2` enrichment.

  Returns:
    Single-entry mapping `{"loinc_rsna_playbook_index_csv_path": output_csv}`.
  """
  _ensure_dir_for_file(output_csv)
  with file_util.open_file(playbook_csv, "r", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
  if not rows:
    raise ValueError(f"No rows found in RSNA Playbook CSV: {playbook_csv}")

  rank_map: dict[str, int] | None = None
  related_names_map: dict[str, str] | None = None
  if master_loinc_csv:
    with file_util.open_file(master_loinc_csv, "r", encoding="utf-8-sig") as f:
      rank_map, related_names_map = radiology_builder.parse_master_table(
          csv.DictReader(f)
      )

  pb_builder = radiology_builder.RsnaPlaybookBuilder()
  processed = pb_builder.process_official_playbook_table(
      rows,
      common_test_rank_map=rank_map,
      related_names_map=related_names_map,
  )
  pb_builder.save_to_csv(processed, output_csv)
  return {_RADIOLOGY_CONFIG_KEY: output_csv}


def _snomed_drug_paths(src_dir: str, output_dir: str) -> dict[str, str]:
  """Maps SNOMED Drug masters in-place plus derived SubstanceVariations.txt."""
  paths = {
      config_key: os.path.join(src_dir, filename)
      for config_key, filename in _SNOMED_DRUG_MASTER_FILES.items()
  }
  paths[_SUBSTANCE_VARIATIONS_KEY] = os.path.join(
      output_dir, "snomed", "drug", "SubstanceVariations.txt"
  )
  return paths


def _build_snomed_drug(src_dir: str, output_dir: str) -> dict[str, str]:
  """Validates SNOMED Drug master tables and builds SubstanceVariations.txt."""
  missing = [
      filename
      for filename in _SNOMED_DRUG_MASTER_FILES.values()
      if not file_util.file_exists(os.path.join(src_dir, filename))
  ]
  if missing:
    raise FileNotFoundError(
        f"SNOMED Drug directory {src_dir} missing required master files:"
        f" {', '.join(missing)}"
    )

  outputs = _snomed_drug_paths(src_dir, output_dir)
  substance_path = outputs["snomed_drug_substance_kb_path"]
  generic_path = outputs["snomed_drug_generic_kb_path"]
  substance_df = _require_non_empty_df(
      snomed_drug_utils.read_snomed_drug_kb(substance_path),
      f"Failed to load SNOMED Substance records from {substance_path}",
  )
  generic_df = _require_non_empty_df(
      snomed_drug_utils.read_snomed_drug_kb(generic_path),
      f"Failed to load SNOMED Generic records from {generic_path}",
  )

  variations_path = outputs[_SUBSTANCE_VARIATIONS_KEY]
  _ensure_dir_for_file(variations_path)
  substance_variations_builder.SubstanceVariationsKBBuilder(
      substance_df=substance_df,
      generic_df=generic_df,
  ).build_kb(save_txt_path=variations_path)
  return outputs


def _build_snomed_vaccine(
    output_tsv: str,
    vaccine_csv: str,
    llm_client: model_client.LLMClient,
    *,
    max_attempts: int = 4,
) -> dict[str, str]:
  """Builds enriched SnomedVaccineIndex.tsv using sequential 3-stage LLM KB."""
  _ensure_dir_for_file(output_tsv)
  with file_util.open_file(vaccine_csv, "r") as f:
    vaccine_df = _require_non_empty_df(
        pandas.read_csv(f),
        f"No SNOMED vaccine records found in {vaccine_csv}",
    )

  required_cols = ("snomed_code", "preferred_display_term")
  for col_name in required_cols:
    if col_name not in vaccine_df.columns:
      raise ValueError(
          f"Column '{col_name}' not found in {vaccine_csv}. Available columns:"
          f" {', '.join(str(c) for c in vaccine_df.columns)}"
      )

  column_names = vaccine_builder.VaccinesKBColumnNames(
      snomed_code_col_name="snomed_code",
      preferred_term_col_name="preferred_display_term",
      parent_snomed_code_col_name="parent_snomed_code",
      parent_preferred_display_term_col_name="parent_preferred_display_term",
      patient_type_col_name="patient_type",
      clinical_variations_col_name="clinical_variations",
      antigens_col_name="antigens",
  )
  vaccine_builder.VaccinesKBBuilder(
      df=vaccine_df,
      client=llm_client,
      input_snomed_code_col_name="snomed_code",
      input_preferred_term_col_name="preferred_display_term",
      column_names=column_names,
      n_snomed_codes=len(vaccine_df),
      temperature=0.0,
      max_attempts=max_attempts,
  ).build_kb(save_tsv_path=output_tsv)
  return {_VACCINE_CONFIG_KEY: output_tsv}


def _load_existing_coding_config(config_path: str) -> dict[str, str]:
  """Loads complete, non-empty domain groups from an existing YAML config."""
  if not file_util.file_exists(config_path):
    return {}
  with file_util.open_file(config_path, "r") as f:
    raw = yaml.safe_load(f) or {}
  if not isinstance(raw, dict):
    return {}

  valid: dict[str, str] = {}
  for domain, keys in _DOMAIN_CONFIG_KEYS.items():
    group = {
        key: raw[key]
        for key in keys
        if isinstance(raw.get(key), str)
        and raw[key]
        and _is_non_empty_file(raw[key])
    }
    if len(group) == len(keys):
      valid.update(group)
    elif group:
      logging.warning(
          "Dropping incomplete existing '%s' KB entries from %s (%d/%d files"
          " valid).",
          domain,
          config_path,
          len(group),
          len(keys),
      )
  return valid


def build_all_kbs(
    cfg: KbBuildConfig,
    *,
    client: model_client.LLMClient | None = None,
) -> KbBuildResult:
  """Builds all enabled medical coding KBs and writes coding_config.yaml.

  Args:
    cfg: Unified KB build configuration.
    client: Optional pre-constructed LLMClient for LLM-backed KB domains.

  Returns:
    KbBuildResult describing built, reused, skipped domains, and config path.

  Raises:
    ValueError: If required inputs or API credentials are invalid/missing.
    FileNotFoundError: If a specified source input path does not exist.
    RuntimeError: If a builder finishes without writing expected outputs.
  """
  output_dir = _normalize_path(cfg.output_dir)
  if not output_dir:
    raise ValueError("output_dir is required.")

  loinc_csv = _normalize_path(cfg.loinc_csv) or None
  loinc_zip = _normalize_path(cfg.loinc_zip) or None
  playbook_csv = _normalize_path(cfg.rsna_playbook_csv) or None
  snomed_drug_dir = _normalize_path(cfg.snomed_drug_dir) or None
  snomed_vaccine_csv = _normalize_path(cfg.snomed_vaccine_csv) or None

  for label, path in (
      ("LOINC CSV", loinc_csv),
      ("LOINC ZIP", loinc_zip),
      ("RSNA Playbook CSV", playbook_csv),
      ("SNOMED vaccine CSV", snomed_vaccine_csv),
  ):
    if path and not file_util.file_exists(path):
      raise FileNotFoundError(f"{label} not found: {path}")

  config_path = os.path.join(output_dir, DEFAULT_CONFIG_FILENAME)
  existing_config = _load_existing_coding_config(config_path)
  coding_config: dict[str, str] = {}
  built_domains: list[str] = []
  reused_domains: list[str] = []
  skipped_domains: dict[str, str] = {}

  llm_client = client
  extracted_zip: tuple[str, str | None] | None = None

  def get_llm_client() -> model_client.LLMClient | None:
    nonlocal llm_client
    if llm_client is not None:
      return llm_client
    client_type = cfg.client_type.strip().lower()
    if client_type in ("gemini", "gemma") and not cfg.api_key:
      if cfg.skip_llm_without_api_key:
        return None
      raise ValueError(
          "--api_key (or API_KEY / GEMINI_API_KEY) is required to build"
          f" LLM-backed KBs with client_type={client_type}. Pass"
          " --skip_llm_without_api_key to build only deterministic KBs."
      )
    llm_client = model_client.create_llm_client(
        client_type=client_type,
        model_name=cfg.model_name,
        api_key=cfg.api_key,
    )
    return llm_client

  def get_loinc_zip_sources() -> tuple[str | None, str | None]:
    nonlocal extracted_zip
    if not loinc_zip:
      return None, None
    if extracted_zip is None:
      extracted_zip = extract_loinc_zip(
          loinc_zip, os.path.join(output_dir, "loinc", "extracted")
      )
    return extracted_zip

  def run_domain(
      domain: str,
      expected_outputs: dict[str, str] | None,
      has_input: bool,
      build_fn: Callable[[], dict[str, str] | None],
      missing_input_reason: str,
      is_reusable: Callable[[], bool] | None = None,
  ) -> None:
    domain_keys = _DOMAIN_CONFIG_KEYS[domain]
    should_overwrite = cfg.overwrite and has_input
    if (
        not should_overwrite
        and expected_outputs
        and all(_is_non_empty_file(p) for p in expected_outputs.values())
        and (is_reusable is None or is_reusable())
    ):
      coding_config.update(expected_outputs)
      reused_domains.append(domain)
      return
    if not has_input and all(k in existing_config for k in domain_keys):
      coding_config.update({k: existing_config[k] for k in domain_keys})
      reused_domains.append(domain)
      return
    if not has_input:
      skipped_domains[domain] = missing_input_reason
      return

    outputs = build_fn()
    if outputs is None:
      return
    missing_outputs = [p for p in outputs.values() if not _is_non_empty_file(p)]
    if missing_outputs:
      raise RuntimeError(
          f"Domain '{domain}' builder finished without writing expected"
          f" non-empty outputs: {', '.join(missing_outputs)}"
      )
    coding_config.update(outputs)
    built_domains.append(domain)

  # 1. Laboratory LOINC Axes (LLM-backed).
  lab_outputs = _lab_loinc_paths(output_dir, cfg.max_rank)
  lab_loinc_df: pandas.DataFrame | None = None

  def get_lab_loinc_df() -> pandas.DataFrame:
    nonlocal lab_loinc_df
    if lab_loinc_df is None:
      src_csv = loinc_csv or get_loinc_zip_sources()[0]
      assert src_csv is not None
      lab_loinc_df = _require_non_empty_df(
          loinc_utils.read_loinc_kb(file_path=src_csv, max_rank=cfg.max_rank),
          f"No matching LOINC records found in {src_csv} with"
          f" max_rank={cfg.max_rank}.",
      )
    return lab_loinc_df

  def is_lab_reusable() -> bool:
    if not (loinc_csv or loinc_zip):
      return True
    return not _missing_analyte_loinc_nums(
        lab_outputs["loinc_analaytes_index_csv_path"], get_lab_loinc_df()
    )

  def build_lab() -> dict[str, str] | None:
    resolved_client = get_llm_client()
    if resolved_client is None:
      skipped_domains["lab_loinc"] = "missing API key for LLM client"
      return None
    return _build_lab_loinc(
        cfg, output_dir, get_lab_loinc_df(), resolved_client
    )

  run_domain(
      "lab_loinc",
      lab_outputs,
      bool(loinc_csv or loinc_zip),
      build_lab,
      "no LOINC CSV or ZIP supplied",
      is_reusable=is_lab_reusable,
  )

  # 2. Radiology LOINC Playbook (deterministic).
  rad_output = os.path.join(
      output_dir, "loinc", "radiology", "rsna_playbook_index.csv"
  )

  def build_radiology() -> dict[str, str] | None:
    zip_loinc, zip_playbook = get_loinc_zip_sources()
    src_playbook = playbook_csv or zip_playbook
    if not src_playbook:
      if _is_non_empty_file(rad_output):
        coding_config[_RADIOLOGY_CONFIG_KEY] = rad_output
        reused_domains.append("radiology_loinc")
        return None
      skipped_domains["radiology_loinc"] = (
          f"{_RSNA_PLAYBOOK_FILENAME} not found in LOINC ZIP"
      )
      return None
    return _build_radiology_loinc(
        rad_output, src_playbook, loinc_csv or zip_loinc
    )

  run_domain(
      "radiology_loinc",
      {_RADIOLOGY_CONFIG_KEY: rad_output},
      bool(playbook_csv or loinc_zip),
      build_radiology,
      "no RSNA Playbook CSV or LOINC ZIP supplied",
  )

  # 3. SNOMED-CT Drug (deterministic, master tables referenced in-place).
  drug_expected = (
      _snomed_drug_paths(snomed_drug_dir, output_dir)
      if snomed_drug_dir
      else None
  )
  run_domain(
      "snomed_drug",
      drug_expected,
      bool(snomed_drug_dir),
      lambda: _build_snomed_drug(snomed_drug_dir or "", output_dir),
      "no SNOMED Drug directory supplied",
  )

  # 4. SNOMED-CT Vaccine (LLM-backed).
  vax_output = os.path.join(
      output_dir, "snomed", "vaccine", "SnomedVaccineIndex.tsv"
  )

  def build_vaccine() -> dict[str, str] | None:
    resolved_client = get_llm_client()
    if resolved_client is None:
      skipped_domains["snomed_vaccine"] = "missing API key for LLM client"
      return None
    assert snomed_vaccine_csv is not None
    return _build_snomed_vaccine(
        vax_output,
        snomed_vaccine_csv,
        resolved_client,
        max_attempts=cfg.max_attempts,
    )

  run_domain(
      "snomed_vaccine",
      {_VACCINE_CONFIG_KEY: vax_output},
      bool(snomed_vaccine_csv),
      build_vaccine,
      "no SNOMED Vaccine CSV supplied",
  )

  _ensure_dir_for_file(config_path)
  with file_util.open_file(config_path, "w") as f:
    yaml.safe_dump(coding_config, f, sort_keys=True, default_flow_style=False)

  verified_resources: tuple[str, ...] = ()
  if cfg.verify_load and coding_config:
    mapper_factory.clear_mapper_registry_cache()
    registry = mapper_factory.get_medical_coding_mapper_registry_from_yaml(
        config_path, allow_partial=True
    )
    verified_resources = tuple(
        sorted(resource_cls.__name__ for resource_cls in registry)
    )

  logging.info(
      "KB build finished | built=%s | reused=%s | skipped=%s | config=%s",
      built_domains,
      reused_domains,
      list(skipped_domains.keys()),
      config_path,
  )
  return KbBuildResult(
      config_path=config_path,
      built_domains=tuple(built_domains),
      reused_domains=tuple(reused_domains),
      skipped_domains=skipped_domains,
      coding_config=coding_config,
      verified_resources=verified_resources,
  )


def _flag_or_env(flag_holder: flags.FlagHolder[str], *env_vars: str) -> str:
  """Returns the flag value if set, else the first non-empty env var."""
  if flag_holder.value:
    return flag_holder.value
  for env_var in env_vars:
    if value := os.environ.get(env_var):
      return value
  return ""


def _config_from_flags() -> KbBuildConfig:
  return KbBuildConfig(
      output_dir=_OUTPUT_DIR.value,
      loinc_csv=_flag_or_env(_LOINC_CSV, "LOINC_CSV"),
      loinc_zip=_flag_or_env(_LOINC_ZIP, "LOINC_ZIP"),
      rsna_playbook_csv=_flag_or_env(_RSNA_PLAYBOOK_CSV, "RSNA_PLAYBOOK_CSV"),
      snomed_drug_dir=_flag_or_env(_SNOMED_DRUG_DIR, "SNOMED_DRUG_DIR"),
      snomed_vaccine_csv=_flag_or_env(
          _SNOMED_VACCINE_CSV, "SNOMED_VACCINE_CSV"
      ),
      client_type=_CLIENT_TYPE.value,
      model_name=_MODEL_NAME.value,
      api_key=_flag_or_env(_API_KEY, "API_KEY", "GEMINI_API_KEY"),
      max_rank=_MAX_RANK.value,
      workers=_WORKERS.value,
      overwrite=_OVERWRITE.value,
      skip_llm_without_api_key=_SKIP_LLM_WITHOUT_API_KEY.value,
      verify_load=_VERIFY_LOAD.value,
      batch_size=_BATCH_SIZE.value,
      max_attempts=_MAX_ATTEMPTS.value,
  )


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError("Unexpected positional arguments.")
  if not _OUTPUT_DIR.value:
    raise app.UsageError("--output_dir is required.")
  result = build_all_kbs(_config_from_flags())
  if not result.coding_config:
    logging.warning(
        "No medical coding KBs were built or reused (%s). Empty config"
        " written to %s.",
        result.skipped_domains,
        result.config_path,
    )


if __name__ == "__main__":
  app.run(main)
