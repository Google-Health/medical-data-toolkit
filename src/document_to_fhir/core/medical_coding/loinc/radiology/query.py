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
"""Runtime engine for resolving radiology studies to RSNA LOINC codes.

Every RSNA Playbook record with the study's modality and an overlapping
anatomic region is a candidate. Candidates are scored on how well each
attribute (subtype, region, contrast, view, laterality) and the exam name agree
with the study, where an attribute absent from the study prefers records that
also lack it. Ties prefer commonly ordered codes (lower COMMON_TEST_RANK), then
the shortest name. No code is returned when no record shares the modality and
region, rather than guessing.

The region vocabulary comes from the index rather than from code: LOINC related
names supply region synonyms (e.g. "Dorsal spine", "Cranial"), RSNA
`REGION_GROUP` parts identify broad body areas, and
`mappings.REGIONAL_SHORTHAND` adds clinical shorthand that LOINC does not cover.
"""

import collections
import collections.abc
import csv
import dataclasses
import itertools
import logging
import math
import re
import types

from src.document_to_fhir.common.schema import medical_documents
from src.document_to_fhir.common.schema import resources
from src.document_to_fhir.core.medical_coding.loinc.common import utils
from src.document_to_fhir.core.medical_coding.loinc.radiology import config
from src.document_to_fhir.core.medical_coding.loinc.radiology import mappings

# Share of the records carrying a LOINC related name that must contain a region
# token for the name to become a synonym of that token. Synonyms that agree only
# on broad RSNA REGION_GROUP tokens require a higher threshold so high-frequency
# non-anatomic terms (e.g. "X-ray", "Single view") do not attach to "extremity".
_RELATED_NAME_AGREEMENT = 0.6
_REGION_GROUP_AGREEMENT = 0.8
# LOINC uses "XXX" in REGION_IMAGED as a placeholder for unspecified body areas.
_NON_REGION_TOKENS = frozenset({"xxx"})
_STOPWORDS = frozenset({
    "a",
    "an",
    "and",
    "area",
    "exam",
    "examination",
    "for",
    "imaging",
    "in",
    "joint",
    "of",
    "on",
    "region",
    "scan",
    "study",
    "the",
    "to",
})
_LATERALITY_WORDS = frozenset({
    "bilat",
    "bilateral",
    "both",
    "left",
    "lt",
    "right",
    "rt",
    "unilateral",
    "unspecified",
})
# Name words that restate a modality, route or view count and so never
# distinguish one record from another.
_NEUTRAL_NAME_TOKENS = frozenset(
    {"cta", "iv", "mra", "mrv", "pet", "po", "view", "views", "w", "wo"}
)
# Iodinated/gadolinium contrast states; any other record contrast value is a
# radiotracer (e.g. "W 18F-FDG") inherent to the procedure.
_CONTRAST_STATES = frozenset({"w contrast", "wo contrast", "w and wo contrast"})
# Sentinel values meaning an attribute (contrast or view) was not stated, so
# they should fall back to exam_name rather than acting as a literal value.
_UNSTATED_ATTRIBUTE_VALUES = frozenset({
    "n a",
    "na",
    "nil",
    "no",
    "none",
    "not applicable",
    "not specified",
    "not stated",
    "plain",
    "unknown",
    "unspecified",
})

# Subtype patterns safe to match against free-text fields (excludes bare "a"
# from MODALITY_SUBTYPE_PATTERNS, which would match the English article).
_TEXT_SUBTYPE_PATTERNS: collections.abc.Mapping[str, str] = (
    types.MappingProxyType({
        pattern.replace("|a|", "|"): value
        for pattern, value in mappings.MODALITY_SUBTYPE_PATTERNS.items()
    })
)
_NON_REGION_RELATED_NAME_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern)
    for pattern in itertools.chain(
        mappings.MODALITY_PATTERNS,
        mappings.VIEW_PATTERNS,
        mappings.LATERALITY_PATTERNS,
        mappings.CONTRAST_PATTERNS,
    )
)

_COMPILED_PATTERN_CACHE: dict[int, tuple[tuple[re.Pattern[str], str], ...]] = {}


def normalize_text(text: str | None) -> str:
  """Normalizes string for searching and comparison."""
  if not text:
    return ""
  return (
      re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9\s]", " ", text)).strip().lower()
  )


def _compiled_patterns(
    pattern_dict: collections.abc.Mapping[str, str],
) -> tuple[tuple[re.Pattern[str], str], ...]:
  """Returns cached pre-compiled (pattern, normalized value) pairs."""
  dict_id = id(pattern_dict)
  if dict_id not in _COMPILED_PATTERN_CACHE:
    _COMPILED_PATTERN_CACHE[dict_id] = tuple(
        (re.compile(pattern), normalized_val)
        for pattern, normalized_val in pattern_dict.items()
    )
  return _COMPILED_PATTERN_CACHE[dict_id]


def normalize_attribute(
    text: str | None,
    pattern_dict: collections.abc.Mapping[str, str],
) -> str:
  """Normalizes free-text attributes using cached pre-compiled regex patterns."""
  if not text or not text.strip():
    return ""
  search_text = text.lower()
  for compiled_pattern, normalized_value in _compiled_patterns(pattern_dict):
    if compiled_pattern.search(search_text):
      return normalized_value
  return text.strip()


def _canonical(
    text: str | None, pattern_dict: collections.abc.Mapping[str, str]
) -> str:
  """Returns the normalized first pattern match, or "" if none matches."""
  if not text:
    return ""
  search_text = text.lower()
  for compiled_pattern, normalized_value in _compiled_patterns(pattern_dict):
    if compiled_pattern.search(search_text):
      return normalize_text(normalized_value)
  return ""


def _explicit_attribute(text: str | None) -> str:
  """Returns normalized `text`, or "" if None or an unstated sentinel."""
  normalized = normalize_text(text)
  return "" if normalized in _UNSTATED_ATTRIBUTE_VALUES else normalized


def _tokens(text: str | None) -> frozenset[str]:
  """Returns normalized content tokens of `text`."""
  return frozenset(normalize_text(text).split()) - _STOPWORDS


def _stem(word: str) -> str:
  """Strips a plural suffix (e.g. "sinuses" -> "sinus", "ribs" -> "rib").

  Singular nouns ending in -ss, -us or -is (e.g. "fetus", "pelvis") are kept.

  Args:
    word: A normalized word.

  Returns:
    The stemmed word.
  """
  if len(word) > 4 and word.endswith("ies"):
    return word[:-3] + "y"
  if len(word) > 5 and word.endswith(
      ("sses", "uses", "ises", "xes", "shes", "ches")
  ):
    return word[:-2]
  if len(word) > 3 and word.endswith("s") and not word.endswith(
      ("ss", "us", "is")
  ):
    return word[:-1]
  return word


def _stem_phrase(text: str) -> str:
  """Stems every word of normalized `text`."""
  return " ".join(_stem(word) for word in text.split())


def _is_non_region_related_name(raw_name: str) -> bool:
  """Returns whether a LOINC RELATED_NAMES entry names a non-region attribute."""
  normalized = normalize_text(raw_name)
  if normalized == "cxr":
    return False
  if normalized in _LATERALITY_WORDS:
    return True
  lowered = raw_name.strip().lower()
  if any(
      pattern.fullmatch(lowered)
      for pattern in _NON_REGION_RELATED_NAME_PATTERNS
  ):
    return True
  return bool(_canonical(lowered, _TEXT_SUBTYPE_PATTERNS))


@dataclasses.dataclass(frozen=True)
class _RegionVocabulary:
  """Region vocabulary learned from the RSNA Playbook index.

  Attributes:
    region_imaged_tokens: Every region token from RSNA `REGION_IMAGED` in the
      index (excluding placeholder `"xxx"`).
    region_group_tokens: Tokens of RSNA `REGION_GROUP` parts that the playbook
      refines with an imaging focus ("head" in "Head Brain"). An unmatched
      region-group token on a record is not penalized.
    region_synonyms: Stemmed phrase -> region tokens. Learned from LOINC
      `RELATED_NAMES` shared by `_RELATED_NAME_AGREEMENT` (or
      `_REGION_GROUP_AGREEMENT` when only broad region-group tokens agree) of
      their records, plus `mappings.REGIONAL_SHORTHAND`.
    max_phrase_len: Longest synonym phrase, in words.
  """

  region_imaged_tokens: frozenset[str]
  region_group_tokens: frozenset[str]
  region_synonyms: collections.abc.Mapping[str, frozenset[str]]
  max_phrase_len: int

  @classmethod
  def from_records(
      cls, records: collections.abc.Sequence[dict[str, str]]
  ) -> "_RegionVocabulary":
    """Learns the vocabulary from RSNA Playbook index records."""
    region_imaged_tokens, region_group_tokens, known_terms = set(), set(), set()
    regions_by_name = collections.defaultdict(list)
    for record in records:
      region = (
          _tokens(record.get(config.FIELD_REGION_IMAGED)) - _NON_REGION_TOKENS
      )
      group = (
          _tokens(record.get(config.FIELD_REGION_GROUP)) - _NON_REGION_TOKENS
      )
      region_imaged_tokens |= region
      known_terms |= region | _tokens(record.get(config.FIELD_LONG_COMMON_NAME))
      if group and region - group:
        region_group_tokens |= group
      if not region:
        continue
      related_names = (record.get(config.FIELD_RELATED_NAMES) or "").split(";")
      stemmed_names = {
          _stem_phrase(normalize_text(n))
          for n in related_names
          if not _is_non_region_related_name(n)
      }
      for name in stemmed_names:
        if name:
          regions_by_name[name].append(region)

    region_synonyms = {}
    for name, regions in regions_by_name.items():
      counts = collections.Counter()
      for region in regions:
        counts.update(region)
      shared = frozenset(
          token
          for token, count in counts.items()
          if count >= _RELATED_NAME_AGREEMENT * len(regions)
      )
      if shared <= region_group_tokens:
        shared = frozenset(
            token
            for token, count in counts.items()
            if count >= _REGION_GROUP_AGREEMENT * len(regions)
        )
      if shared:
        region_synonyms[name] = shared
    for phrase, terms in mappings.REGIONAL_SHORTHAND.items():
      present = frozenset(normalize_text(terms).split()) & known_terms
      if present:
        region_synonyms[_stem_phrase(normalize_text(phrase))] = present
    return cls(
        region_imaged_tokens=frozenset(region_imaged_tokens),
        region_group_tokens=frozenset(region_group_tokens),
        region_synonyms=region_synonyms,
        max_phrase_len=max(
            (len(p.split()) for p in region_synonyms), default=0
        ),
    )

  def singular(self, token: str) -> str:
    """Maps a plural token to its index form ("knees" -> "knee")."""
    if token in self.region_imaged_tokens:
      return token
    for suffix, replacement in (("ies", "y"), ("es", ""), ("s", "")):
      if token.endswith(suffix):
        candidate = token[: -len(suffix)] + replacement
        if candidate in self.region_imaged_tokens:
          return candidate
    return token

  def region_tokens(self, text: str | None) -> frozenset[str]:
    """Returns content tokens of `text` in their index form."""
    return frozenset(self.singular(token) for token in _tokens(text))

  def expand_matches(
      self, text: str | None
  ) -> list[tuple[frozenset[str], frozenset[str]]]:
    """Returns `(matched_words, region_tokens)` pairs for synonym phrases.

    Phrases are matched longest first, so "nt scan" is not also read as "nt".

    Args:
      text: Free text such as a region or an exam name.

    Returns:
      Matched phrase spans paired with their RSNA region tokens.
    """
    words = _stem_phrase(normalize_text(text)).split()
    matches: list[tuple[frozenset[str], frozenset[str]]] = []
    i = 0
    while i < len(words):
      for n in range(min(self.max_phrase_len, len(words) - i), 0, -1):
        terms = self.region_synonyms.get(" ".join(words[i : i + n]))
        if terms:
          matches.append((frozenset(words[i : i + n]), terms))
          i += n
          break
      else:
        i += 1
    return matches

  def expand(self, text: str | None) -> frozenset[str]:
    """Returns region tokens of the synonym phrases in `text`."""
    return frozenset().union(*(terms for _, terms in self.expand_matches(text)))


_CANONICAL_VIEWS = frozenset(
    normalize_text(view) for view in mappings.VIEW_PATTERNS.values()
)


def _views_match(query_view: str, record_view: str) -> bool:
  """Checks whether a query view matches a record view."""
  if query_view == record_view:
    return True
  if query_view in _CANONICAL_VIEWS or record_view in _CANONICAL_VIEWS:
    return False
  query_tokens = set(query_view.split())
  record_tokens = set(record_view.split())
  return query_tokens <= record_tokens or record_tokens <= query_tokens


@dataclasses.dataclass(frozen=True)
class _NormalizedRsnaQuery:
  """Normalized RSNA Playbook attributes of a radiology study."""

  modality_type: str
  modality_subtype: str
  region_imaged_tokens: frozenset[str]
  expanded_region_tokens: frozenset[str]
  # Each token from region_imaged paired with its matched phrase synonyms.
  region_imaged_token_synonyms: tuple[tuple[str, frozenset[str]], ...]
  contrast_used: str
  view_type: str
  laterality: str
  # Exam name and view words (plus multi-word shorthand terms) with synonyms.
  exam_name_terms: tuple[tuple[str, frozenset[str]], ...]
  # Every token the study accounts for, used to spot unexplained name parts.
  query_tokens: frozenset[str]


@dataclasses.dataclass(frozen=True)
class _IndexedRecord:
  """RSNA Playbook record with pre-normalized attributes."""

  loinc_num: str
  long_common_name: str
  modality_subtype: str
  region_imaged_tokens: frozenset[str]
  contrast_used: str
  view_types: frozenset[str]
  laterality: str
  search_tokens: frozenset[str]
  # Long Common Name words not explained by the record's own attributes
  # (e.g. "mapping" in "... vein - bilateral for venous mapping").
  extra_name_tokens: frozenset[str]
  common_test_rank: int


class RsnaPlaybookQueryEngine:
  """Maps radiology studies to RSNA Playbook procedure LOINC codes."""

  def __init__(self, records: list[dict[str, str]]):
    self._vocabulary = _RegionVocabulary.from_records(records)
    # (modality_type, region_imaged_token) -> records, so that only records
    # sharing a region token with the study are scored.
    self._records_by_region: dict[tuple[str, str], list[_IndexedRecord]] = (
        collections.defaultdict(list)
    )
    for record in records:
      modality = normalize_text(record.get(config.FIELD_MODALITY_TYPE))
      indexed_record = _index_record(record)
      for token in indexed_record.region_imaged_tokens:
        self._records_by_region[(modality, token)].append(indexed_record)
    self._modalities = frozenset(
        modality for modality, _ in self._records_by_region
    )
    if records and not any(r.get(config.FIELD_RELATED_NAMES) for r in records):
      logging.warning(
          "RSNA Playbook index has no %s; rebuild it with builder_main to use"
          " LOINC related names as region synonyms.",
          config.FIELD_RELATED_NAMES,
      )

  @classmethod
  def from_csv(cls, filepath: str) -> "RsnaPlaybookQueryEngine":
    if not utils.file_exists(filepath):
      raise FileNotFoundError(f"RSNA Playbook CSV file not found: {filepath}")
    with utils.open_file(filepath, "r", encoding="utf-8") as f:
      reader = csv.DictReader(f)
      records = list(reader)
    return cls(records)

  def map_exam(self, exam: resources.RadiologyExam) -> None:
    """Maps procedure LOINC code on a RadiologyExam in-place."""
    if not exam.procedure_loinc_code:
      loinc_number, loinc_name = self.match_procedure(
          modality_type=exam.modality_type,
          modality_subtype=exam.modality_subtype,
          region_imaged=exam.region_imaged,
          contrast_used=exam.contrast_used,
          view_type=exam.view_type,
          laterality=exam.laterality,
          exam_name=exam.exam_name,
      )
      if loinc_number:
        exam.procedure_loinc_code = loinc_number
        exam.procedure_loinc_common_name = loinc_name

  def map_report(self, report: medical_documents.RadiologyReport) -> None:
    """Maps procedure LOINC codes on all exams in a RadiologyReport."""
    if report.exams:
      for exam in report.exams:
        self.map_exam(exam)

  def match_procedure(
      self,
      modality_type: str | None,
      modality_subtype: str | None,
      region_imaged: str | None,
      contrast_used: str | None,
      view_type: str | None,
      laterality: str | None,
      exam_name: str | None,
  ) -> tuple[str | None, str | None]:
    """Returns the best-scoring (LOINC number, Long Common Name), if any."""
    query = _normalize_query(
        vocabulary=self._vocabulary,
        modalities=self._modalities,
        modality_type=modality_type,
        modality_subtype=modality_subtype,
        region_imaged=region_imaged,
        contrast_used=contrast_used,
        view_type=view_type,
        laterality=laterality,
        exam_name=exam_name,
    )
    if not query.modality_type:
      return None, None
    # A combined modality (e.g. PET/CT or "PT+CT", normalized to "pt ct")
    # tries combined records first, then falls back to primary modality ("pt").
    for modality in dict.fromkeys(
        (query.modality_type, query.modality_type.split()[0])
    ):
      best = self._best_record(query, modality)
      if best is not None:
        return best.loinc_num, best.long_common_name
    return None, None

  def _best_record(
      self, query: _NormalizedRsnaQuery, modality: str
  ) -> _IndexedRecord | None:
    """Returns the highest-scoring record of `modality`, if any."""
    candidates: dict[int, _IndexedRecord] = {}
    for token in query.expanded_region_tokens:
      for record in self._records_by_region.get((modality, token), ()):
        candidates[id(record)] = record
    scored = []
    for record in candidates.values():
      score = _score(query, record, self._vocabulary.region_group_tokens)
      if score is not None:
        scored.append((score, record))
    if not scored:
      return None
    # A stated subtype (e.g. Angio) is a different procedure: keep only
    # records with that subtype whenever any exist.
    if query.modality_subtype and any(
        r.modality_subtype == query.modality_subtype for _, r in scored
    ):
      scored = [
          (s, r)
          for s, r in scored
          if r.modality_subtype == query.modality_subtype
      ]
    _, best = min(
        scored,
        key=lambda item: (
            # NOMUTANTS(UOI): Constant offset on min() sort key preserves order.
            -item[0],
            item[1].common_test_rank
            if item[1].common_test_rank > 0
            else math.inf,
            len(item[1].long_common_name),
            item[1].loinc_num,
        ),
    )
    return best


def _index_record(record: dict[str, str]) -> _IndexedRecord:
  """Pre-normalizes the attributes of an RSNA Playbook index record."""
  long_common_name = record.get(config.FIELD_LONG_COMMON_NAME, "")
  raw_contrast = record.get(config.FIELD_CONTRAST_USED)
  raw_view = record.get(config.FIELD_VIEW_TYPE)
  views = {
      _canonical(raw_view, mappings.VIEW_PATTERNS) or normalize_text(raw_view),
      _canonical(long_common_name, mappings.VIEW_PATTERNS),
  }
  rank = record.get(config.FIELD_COMMON_TEST_RANK, "")
  return _IndexedRecord(
      loinc_num=record.get(config.FIELD_LOINC_NUM, ""),
      long_common_name=long_common_name,
      modality_subtype=normalize_text(
          record.get(config.FIELD_MODALITY_SUBTYPE)
      ),
      region_imaged_tokens=(
          _tokens(record.get(config.FIELD_REGION_IMAGED)) - _NON_REGION_TOKENS
      ),
      contrast_used=(
          _canonical(raw_contrast, mappings.CONTRAST_PATTERNS)
          or normalize_text(raw_contrast)
      ),
      view_types=frozenset(views - {""}),
      laterality=_canonical(
          record.get(config.FIELD_LATERALITY), mappings.LATERALITY_PATTERNS
      ),
      search_tokens=_tokens(
          f"{long_common_name} {record.get(config.FIELD_SEARCH_TEXT, '')}"
      ),
      extra_name_tokens=(
          _tokens(long_common_name)
          - _tokens(
              " ".join(
                  record.get(field) or ""
                  for field in (
                      config.FIELD_MODALITY_TYPE,
                      config.FIELD_MODALITY_SUBTYPE,
                      config.FIELD_REGION_IMAGED,
                      config.FIELD_CONTRAST_USED,
                      config.FIELD_VIEW_TYPE,
                      config.FIELD_LATERALITY,
                  )
              )
          )
          - _NEUTRAL_NAME_TOKENS
      ),
      common_test_rank=int(rank) if rank.isdigit() else 0,
  )


def _normalize_query(
    vocabulary: _RegionVocabulary,
    modalities: frozenset[str],
    modality_type: str | None,
    modality_subtype: str | None,
    region_imaged: str | None,
    contrast_used: str | None,
    view_type: str | None,
    laterality: str | None,
    exam_name: str | None,
) -> _NormalizedRsnaQuery:
  """Normalizes study attributes, falling back to the exam name when absent."""
  # A combined modality (e.g. PET/CT) stated anywhere wins over its parts.
  combined = " ".join(
      text for text in (modality_type, modality_subtype, exam_name) if text
  )
  normalized_modality = _canonical(combined, mappings.MODALITY_PATTERNS)
  if " " not in normalized_modality:
    raw_modality = normalize_text(modality_type)
    normalized_modality = (
        _canonical(modality_type, mappings.MODALITY_PATTERNS)
        or (raw_modality if raw_modality in modalities else "")
        or _canonical(exam_name, mappings.MODALITY_PATTERNS)
    )
  normalized_subtype = (
      _canonical(modality_subtype, mappings.MODALITY_SUBTYPE_PATTERNS)
      or _canonical(modality_type, _TEXT_SUBTYPE_PATTERNS)
      or _canonical(exam_name, _TEXT_SUBTYPE_PATTERNS)
  )

  region_imaged_tokens = (
      vocabulary.region_tokens(region_imaged) - _LATERALITY_WORDS
  )
  exam_tokens = vocabulary.region_tokens(exam_name) - _LATERALITY_WORDS
  region_matches = vocabulary.expand_matches(region_imaged)
  exam_matches = vocabulary.expand_matches(exam_name)
  region_synonyms = frozenset().union(*(terms for _, terms in region_matches))
  exam_synonyms = frozenset().union(*(terms for _, terms in exam_matches))

  region_word_synonyms: dict[str, set[str]] = collections.defaultdict(set)
  for words, terms in region_matches:
    for word in words:
      region_word_synonyms[word] |= terms
  region_imaged_token_synonyms = tuple(
      (token, frozenset(region_word_synonyms.get(_stem(token), ())))
      for token in sorted(region_imaged_tokens)
  )

  explicit_contrast = _explicit_attribute(contrast_used)
  explicit_view = _explicit_attribute(view_type)

  # Keep individual tokens distinct (e.g. "Pelvis and Hip"), skip single-word
  # expansion for words already consumed by a multi-word phrase (e.g. "NT scan"
  # must not expand "NT" -> "kidney"), and add new multi-word synonym terms.
  base_name_tokens = exam_tokens | _tokens(explicit_view)
  multi_word_exam_matches = [
      (words, terms) for words, terms in exam_matches if len(words) > 1
  ]
  covered_exam_words = frozenset().union(
      *(words for words, _ in multi_word_exam_matches)
  )
  multi_word_exam_terms = frozenset().union(
      *(terms for _, terms in multi_word_exam_matches)
  )
  exam_name_terms = tuple(
      [
          (
              token,
              frozenset()
              if _stem(token) in covered_exam_words
              else vocabulary.expand(token),
          )
          for token in sorted(base_name_tokens)
      ]
      + [
          (term, frozenset())
          for term in sorted(multi_word_exam_terms - base_name_tokens)
      ]
  )

  # The exam name stands in for the region only when no region was extracted.
  if region_imaged_tokens:
    expanded_region_tokens = region_imaged_tokens | region_synonyms
  else:
    expanded_region_tokens = exam_tokens | exam_synonyms
  return _NormalizedRsnaQuery(
      modality_type=normalized_modality,
      modality_subtype=normalized_subtype,
      region_imaged_tokens=region_imaged_tokens,
      expanded_region_tokens=expanded_region_tokens,
      region_imaged_token_synonyms=region_imaged_token_synonyms,
      contrast_used=(
          _canonical(contrast_used, mappings.CONTRAST_PATTERNS)
          or explicit_contrast
          or _canonical(exam_name, mappings.CONTRAST_PATTERNS)
      ),
      view_type=(
          _canonical(view_type, mappings.VIEW_PATTERNS)
          or explicit_view
          or _canonical(exam_name, mappings.VIEW_PATTERNS)
      ),
      laterality=(
          _canonical(laterality, mappings.LATERALITY_PATTERNS)
          or _canonical(region_imaged, mappings.LATERALITY_PATTERNS)
          or _canonical(exam_name, mappings.LATERALITY_PATTERNS)
      ),
      exam_name_terms=exam_name_terms,
      query_tokens=expanded_region_tokens
      | exam_tokens
      | exam_synonyms
      | _tokens(
          " ".join(
              text or ""
              for text in (
                  modality_type,
                  modality_subtype,
                  explicit_contrast,
                  explicit_view,
                  laterality,
              )
          )
      ),
  )


def _score(
    query: _NormalizedRsnaQuery,
    record: _IndexedRecord,
    region_group_tokens: frozenset[str],
) -> float | None:
  """Scores how well `record` matches `query`; None if it cannot match."""
  score = 0.0

  # Region: must overlap; specific focus words outweigh broad region groups.
  if query.expanded_region_tokens:
    matched = record.region_imaged_tokens & query.expanded_region_tokens
    if not matched:
      return None
    unmatched_record = (
        record.region_imaged_tokens
        - query.expanded_region_tokens
        - region_group_tokens
    )
    unmatched_query = [
        token
        for token, synonyms in query.region_imaged_token_synonyms
        if token not in record.region_imaged_tokens
        and not synonyms & record.region_imaged_tokens
    ]
    score += 2.0 * len(matched - region_group_tokens)
    score += 1.0 * len(matched & region_group_tokens)
    score -= 1.5 * len(unmatched_record)
    score -= 1.0 * len(unmatched_query)

  # Subtype: a stated subtype (e.g. Angio) defines a different procedure.
  if query.modality_subtype:
    if record.modality_subtype == query.modality_subtype:
      score += 2.0
    elif not record.modality_subtype:
      score -= 3.0
    else:
      return None
  elif record.modality_subtype:
    score -= 2.0

  # Contrast: an unstated contrast prefers records without contrast; a
  # radiotracer is inherent to the procedure and stays neutral.
  if query.contrast_used:
    if record.contrast_used == query.contrast_used:
      score += 2.0
    elif not record.contrast_used:
      score -= 0.5
    else:
      score -= 2.0
  elif not record.contrast_used:
    score += 1.0
  elif record.contrast_used in _CONTRAST_STATES:
    score -= 1.0

  # View: projections or view counts.
  if query.view_type:
    if any(_views_match(query.view_type, view) for view in record.view_types):
      score += 2.0
    elif not record.view_types:
      score -= 0.5
    else:
      score -= 2.0
  elif record.view_types:
    score -= 0.5
  else:
    score += 0.5

  # Laterality: the wrong side is a different procedure.
  if query.laterality:
    if record.laterality == query.laterality:
      score += 2.0
    elif not record.laterality:
      score -= 0.5
    else:
      return None
  elif record.laterality:
    score -= 1.0

  # Exam name: shared descriptive words (e.g. "venous", "pregnancy", "PA"),
  # each counted once and less when only a broad region group is shared;
  # unexplained name words suggest a narrower procedure.
  for token, synonyms in query.exam_name_terms:
    shared = ({token} | synonyms) & record.search_tokens
    if shared - region_group_tokens:
      score += 0.5
    elif shared:
      score += 0.25
  # NOMUTANTS(UOI): Constant score offset across all candidates preserves order.
  score -= 0.25 * len(record.extra_name_tokens - query.query_tokens)
  return score
