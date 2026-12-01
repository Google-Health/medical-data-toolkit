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
"""Pydantic models for representing medical document resources.

These models define the structure for various entities found in medical
documents, such as patients, practitioners, lab tests, and organizations.
"""

import datetime
import enum
import logging
import re
import typing
from typing import Annotated, Any, Generic, Optional, TypeVar, Union

import pydantic
from pydantic import json_schema


def normalize_unit(unit_str: str) -> str:
  """Normalizes informal/non-standard unit strings to standard SI/UCUM representations."""
  if not unit_str:
    return unit_str

  unit = unit_str.strip().lower()

  # Common unit mappings in prescriptions
  # Using (?<=\d|\b) instead of \b at start to handle squashed units like "50mg"
  mappings = [
      (r'(?<=\d)(gm(s)?|gram(s)?)\b|\b(gm(s)?|gram(s)?)\b', 'g'),
      (r'(?<=\d)(milligram(s)?)\b|\b(milligram(s)?)\b', 'mg'),
      (r'(?<=\d)(milliliter(s)?|ml(s)?)\b|\b(milliliter(s)?|ml(s)?)\b', 'ml'),
      (r'(?<=\d)(mcg|microgram(s)?)\b|\b(mcg|microgram(s)?)\b', 'mcg'),
      (r'(?<=\d)(tab(s)?|tablet(s)?)\b|\b(tab(s)?|tablet(s)?)\b', 'tablet'),
      (r'(?<=\d)(cap(s)?|capsule(s)?)\b|\b(cap(s)?|capsule(s)?)\b', 'capsule'),
      (r'(?<=\d)inj(ection(s)?)?\b|\binj(ection(s)?)?\b', 'injection'),
      (r'(?<=\d)(i\.?u\.?|units?)(?!\w)|\b(i\.?u\.?|units?)(?!\w)', 'iu'),
      (r'(?<=\d)(percent(age)?|pct)\b|\b(percent(age)?|pct)\b', '%'),
      (r'(?<=\d)(w\/v)\b|\b(w\/v)\b', 'w/v'),
      (r'(?<=\d)(v\/v)\b|\b(v\/v)\b', 'v/v'),
  ]

  for pattern, replacement in mappings:
    unit = re.sub(pattern, replacement, unit, flags=re.IGNORECASE)

  return unit


class MedicalData(pydantic.BaseModel):
  """Base class for all medical data models.

  This class provides custom JSON schema generation to remove 'default' values,
  which is necessary for compatibility with the google-generativeai library.
  It also handles relaxed datetime validation for optional fields.
  """

  @pydantic.model_validator(mode='before')
  @classmethod
  def clear_invalid_optional_datetimes(cls, data: Any) -> Any:
    """Clears invalid datetime strings for optional fields."""
    if not isinstance(data, dict):
      return data

    for field_name, field_info in cls.model_fields.items():
      annotation = field_info.annotation
      # Check if field's annotation is Optional[datetime.datetime] or
      # Optional[datetime.date]
      if typing.get_origin(annotation) is Union:
        args = typing.get_args(annotation)
        # Optional[T] is Union[T, NoneType]
        if type(None) in args:
          target_type = next(
              (a for a in args if not isinstance(a, type(None))), None
          )
          # Handle Annotated[datetime.datetime, ...] or
          # Annotated[datetime.date, ...]
          if typing.get_origin(target_type) is Annotated:
            target_type = typing.get_args(target_type)[0]
          if target_type in (datetime.datetime, datetime.date):
            value = data.get(field_name)
            if value and isinstance(value, str):
              try:
                if target_type is datetime.datetime:
                  # Use pydantic's internal parsing if possible, or just a
                  # basic check. For simplicity, we just try to let pydantic
                  # validate it in a sub-try.
                  datetime.datetime.fromisoformat(value.replace('Z', '+00:00'))
                else:
                  try:
                    datetime.date.fromisoformat(value)
                  except ValueError:
                    parsed_dt = datetime.datetime.fromisoformat(
                        value.replace('Z', '+00:00')
                    )
                    data[field_name] = parsed_dt.date().isoformat()
              except (ValueError, TypeError):
                logging.warning(
                    'Clearing invalid %s for optional field %s: %s',
                    target_type.__name__,
                    field_name,
                    value,
                )
                data[field_name] = None
    return data

  @classmethod
  def __get_pydantic_json_schema__(
      cls, core_schema_obj: Any, handler: json_schema.GetJsonSchemaHandler
  ) -> json_schema.JsonSchemaValue:
    """Customizes Pydantic's JSON schema generation for MedicalData models.

    This method intercepts the schema generation process to remove the 'default'
    field from the resulting JSON schema. This is necessary because the
    google-generativeai library, when converting a JSON schema to its internal
    Protobuf representation for structured output (JSON mode), does not
    support the 'default' keyword. If 'default': None is present in the schema
    for optional fields, it causes a ValueError during the conversion process
    in the library.

    Args:
      core_schema_obj: The core schema being processed. This is an instance of
        pydantic_core.core_schema.CoreSchema, but we use Any due to import
        restrictions.
      handler: The handler for resolving references and generating the schema.
    """
    # The handler instance is callable to continue default schema generation.
    json_schema_obj = handler(core_schema_obj)

    # The handler instance also has the resolve_ref_schema method.
    json_schema_obj = handler.resolve_ref_schema(json_schema_obj)

    def remove_defaults_from_schema(schema_obj: Any) -> None:
      """Recursively traverses the schema and removes 'default' keys."""
      if isinstance(schema_obj, dict):
        schema_obj.pop('default', None)
        for value in schema_obj.values():
          remove_defaults_from_schema(value)
      elif isinstance(schema_obj, list):
        for item in schema_obj:
          remove_defaults_from_schema(item)

    # Remove 'default' keys from the generated schema before returning it.
    remove_defaults_from_schema(json_schema_obj)
    return json_schema_obj


class PatientIdentifiers(MedicalData):
  """Represents identifiers for a patient."""

  mr: Optional[str] = pydantic.Field(
      default=None, description='Medical Record Number.'
  )


class Patient(MedicalData):
  """Represents a patient."""

  name: str = pydantic.Field(description='Name of the patient.')
  identifiers: Optional[PatientIdentifiers] = pydantic.Field(
      default=None, description='Identifiers of the patient.'
  )
  dob: Optional[datetime.date] = pydantic.Field(
      default=None, description='Date of birth of the patient.'
  )
  gender: Optional[str] = pydantic.Field(
      default=None, description='Gender of the patient.'
  )


class ReferenceRangeAppliesTo(str, enum.Enum):
  MALE = 'Male'
  FEMALE = 'Female'
  PREGNANCY_CONFIRMED = 'Pregnancy confirmed'


class AgeRange(MedicalData):
  low: Optional[float] = pydantic.Field(
      default=None, description='Lower limit of age (in years).'
  )
  high: Optional[float] = pydantic.Field(
      default=None, description='Upper limit of age (in years).'
  )


class ReferenceRange(MedicalData):
  """Represents a reference range for a lab test."""

  low: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Lower limit if numeric. Applicable for standard non-conditional'
          ' cases (e.g., "4.0" from "4.0-6.5", "5.0" from ">5") and for'
          ' Gender/Age conditional cases only (e.g., "4.5" from "Male'
          ' 4.5-6.0", "5.0" from "Adults >17 years 5-6"). Do NOT extract from'
          ' clinical interpretation/risk-level cues (e.g., "Pre-diabetic:'
          ' 5.7-6.4").'
      ),
  )
  high: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Upper limit if numeric. Applicable for standard non-conditional'
          ' cases (e.g., "6.5" from "4.0-6.5", "6.0" from "<=6") and for'
          ' Gender/Age conditional cases only (e.g., "6.0" from "Male'
          ' 4.5-6.0", "6.0" from "Adults >17 years 5-6"). Do NOT extract from'
          ' clinical interpretation/risk-level cues (e.g., "Pre-diabetic:'
          ' 5.7-6.4").'
      ),
  )
  text: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Contains all the reference range text, cues, and non-parseable'
          ' info. If multiple risk-level ranges (e.g., Non-diabetic,'
          ' Pre-diabetic, Diabetic) are present, even if they appear in'
          ' different parts of the report, e.g., one in the main table and'
          ' others in comments, they MUST be clubbed. Concatenate all texts'
          ' (standard range text and cues) separated by semicolon ";"'
          ' (e.g., "4 - 6.5; Non-diabetic: <= 5.6; Pre-diabetic: 5.7-6.4;'
          '  Diabetic: >= 6.5").'
      ),
  )


class LabTest(MedicalData):
  """Individual tests within a lab report."""

  core_analyte: str = pydantic.Field(
      description=(
          'The Core Analyte is the unique physiological entity or clinical'
          ' concept measured, entirely independent of specimen, method, or'
          ' timing. Follow the detailed description.'
      ),
  )
  name: str = pydantic.Field(description='The formal name of the lab test.')
  result: str = pydantic.Field(
      description='The actual value or description recorded for the test.'
  )
  unit: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'The unit of measurement (e.g., "mg/dL"). Use empty string if none.'
      ),
  )
  specimen: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'The biological material tested (e.g., "Blood", "Serum", "Plasma",'
          ' "Red Blood Cells", "Urine"). Look in the test name itself (e.g.,'
          ' "in Red Blood Cells", "in Serum"), in parentheses next to or below'
          ' the test name, in a dedicated column, implied by the panel, or'
          ' stated once for a group of tests in a section header (e.g., "URINE'
          ' TESTS:" implies "Urine") or a "Specimen Information" note. If a'
          ' general specimen is stated for a section or panel, apply it to'
          ' tests within that section unless an individual test specifies its'
          ' own more specific specimen (e.g., within the test name), in which'
          ' case the test-specific specimen takes precedence. Use empty string'
          ' if none.'
      ),
  )
  method: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'The analytical method used for the lab test (e.g., "Automated'
          ' count", "LC-MS/MS", "Spectrophotometry"). Look in the test name'
          ' itself (e.g., "by Automated count"), in parentheses near the test'
          ' name, on a separate line, in a dedicated column, or described for'
          ' an entire section or panel in a header, footer, "Methodology", or'
          ' "Notes" section. If a general method is stated for a section or'
          ' panel, apply it to tests within that section unless an individual'
          ' test specifies its own more specific method, in which case the'
          ' specific method takes precedence. Use empty string if none.'
      ),
  )
  panel_name: Optional[str] = pydantic.Field(
      default=None, description='Name of the lab panel.'
  )
  # This is temporary for now to capture the LOINC code of the lab panel.
  panel_loinc_code: Annotated[Optional[str], json_schema.SkipJsonSchema()] = (
      pydantic.Field(
          default=None,
          description='LOINC code of the lab panel if panel is present.',
      )
  )
  reference_range: Optional[list[ReferenceRange]] = pydantic.Field(
      default=None,
      description=(
          'List of reference ranges or clinical interpretation cues. Handles'
          ' standard intervals (4-6.5), thresholds (<5.7, >=6.5), and textual'
          ' categories (Prediabetes 5.7-6.4).'
      ),
  )
  loinc_code: Annotated[Optional[str], json_schema.SkipJsonSchema()] = (
      pydantic.Field(default=None, description='LOINC code of the lab test.')
  )
  loinc_common_name: Annotated[Optional[str], json_schema.SkipJsonSchema()] = (
      pydantic.Field(
          default=None, description='LOINC common name of the lab test.'
      )
  )

  @pydantic.field_validator('unit', mode='before')
  @classmethod
  def normalize_unit_whitespace(cls, raw_unit: Any) -> Any:
    """Strips the unit and collapses internal whitespace runs to one space.

    Extracted units can carry stray whitespace (e.g. "mg/dL " or a unit wrapped
    across lines). The unit is emitted as a FHIR `code`, which rejects leading,
    trailing, and repeated whitespace, so an unnormalized unit makes the whole
    bundle fail JSON serialization.

    Args:
      raw_unit: The raw unit.

    Returns:
      The normalized unit, which is an empty string if the unit has no
      non-whitespace characters. Non-string values are returned unchanged.
    """
    if not isinstance(raw_unit, str):
      return raw_unit
    return ' '.join(raw_unit.split())


# One entry per reported exam, not per DICOM study. In FHIR R4 each exam maps
# to an Observation; in R5 to a Procedure plus a report Composition section.
class RadiologyExam(MedicalData):
  """One radiology exam within a report (one examined region or procedure)."""

  modality_type: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Imaging modality type only (e.g., CT, MR, XR, US, MG, NM, PT, RF).'
          ' For compound procedures like CTA, extract the base modality "CT"'
          ' here and the technique "Angio" in modality_subtype.'
      ),
  )
  modality_subtype: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Imaging modality subtype or specific technique (e.g., Angio,'
          ' Doppler, Tomosynthesis, SPECT, Portable). For example, for CTA or'
          ' MRA, extract "Angio" here.'
      ),
  )
  region_imaged: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Anatomic region and specific imaging focus if present (e.g., Head,'
          ' Chest, Spine, Cervical Spine, Thoracic Spine, Lumbar Spine, Ribs,'
          ' Knee, Abdomen and Pelvis, Wrist). Anatomy only: put laterality in'
          ' `laterality`.'
      ),
  )
  contrast_used: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Contrast administration and timing (e.g., "W contrast", "WO'
          ' contrast", "W and WO contrast", "with IV contrast").'
      ),
  )
  view_type: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Radiographic view projection or view count/aggregation (e.g., "PA",'
          ' "AP", "Lateral", "PA and Lateral", "Single view", "2 Views",'
          ' "3 Views").'
      ),
  )
  laterality: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Laterality of the examined body part (Left, Right or Bilateral).'
          ' Null if not stated.'
      ),
  )
  procedure_loinc_code: Annotated[
      Optional[str], json_schema.SkipJsonSchema()
  ] = pydantic.Field(
      default=None,
      description='LOINC code for the specific imaging procedure/exam.',
  )
  procedure_loinc_common_name: Annotated[
      Optional[str], json_schema.SkipJsonSchema()
  ] = pydantic.Field(
      default=None,
      description='LOINC Long Common Name for the imaging procedure/exam.',
  )
  exam_name: str = pydantic.Field(
      description=(
          'Name of the examination (e.g., "CT Head and Neck WO contrast").'
      )
  )
  findings: Optional[str] = pydantic.Field(
      default=None, description='Detailed findings of the radiology exam.'
  )
  conclusion: Optional[str] = pydantic.Field(
      default=None, description='Summary or clinical impression of the exam.'
  )
  conclusion_code: Annotated[Optional[str], json_schema.SkipJsonSchema()] = (
      pydantic.Field(
          default=None,
          description='Coded conclusion (e.g. SNOMED code for the diagnosis).',
      )
  )


class BasePractitionerIdentifiers(MedicalData):
  """Base represents identifiers for a practitioner."""


PractitionerIdentifiersT = TypeVar(
    'PractitionerIdentifiersT', bound=BasePractitionerIdentifiers
)


class Practitioner(MedicalData, Generic[PractitionerIdentifiersT]):
  """Represents a healthcare practitioner."""

  name: str = pydantic.Field(description='Name of the practitioner.')
  identifiers: Optional[PractitionerIdentifiersT] = pydantic.Field(
      default=None, description='Identifiers of the practitioner.'
  )
  qualification: Optional[str] = pydantic.Field(
      default=None, description='Qualification of the practitioner.'
  )


class BaseOrganizationIdentifiers(MedicalData):
  """Base represents identifiers for an organization."""


OrganizationIdentifiersT = TypeVar(
    'OrganizationIdentifiersT', bound=BaseOrganizationIdentifiers
)


class Address(MedicalData):
  """Represents a physical address."""

  street: Optional[str] = pydantic.Field(
      default=None, description='Street address.'
  )
  city: Optional[str] = pydantic.Field(
      default=None, description='City of the address.'
  )
  state: Optional[str] = pydantic.Field(
      default=None, description='State or province of the address.'
  )
  postal_code: Optional[str] = pydantic.Field(
      default=None, description='Postal or ZIP code of the address.'
  )
  country: Optional[str] = pydantic.Field(
      default=None, description='Country of the address.'
  )


class Contact(MedicalData):
  """Represents contact information."""

  phone: Optional[str] = pydantic.Field(
      default=None, description='Phone number.'
  )
  email: Optional[str] = pydantic.Field(
      default=None, description='Email address.'
  )
  fax: Optional[str] = pydantic.Field(default=None, description='Fax number.')
  website: Optional[str] = pydantic.Field(
      default=None, description='Website URL.'
  )


class Organization(MedicalData, Generic[OrganizationIdentifiersT]):
  """Represents an organization, such as a hospital or lab."""

  name: str = pydantic.Field(description='Name of the organization.')
  identifiers: Optional[OrganizationIdentifiersT] = pydantic.Field(
      default=None, description='Identifiers of the organization.'
  )
  address: Optional[Address] = pydantic.Field(
      default=None, description='Address of the organization.'
  )
  contact: Optional[Contact] = pydantic.Field(
      default=None, description='Contact information of the organization.'
  )


class PatientType(str, enum.Enum):
  """Represents the age bracket of the patient."""
  ADULT = 'ADULT'
  PAEDIATRIC = 'PAEDIATRIC'
  UNKNOWN = 'UNKNOWN'


class Immunization(MedicalData):
  """Represents an individual immunization."""

  # Setting dosage to Optional[str] causes it to be omitted even when the value
  # is present in the prompt. Hence, it is kept as a mandatory field and a
  # validator is used to set it to "unknown" if not specified. Keeping
  # 'dosage' as the first field is very useful because it directs the model to
  # decouple the dosage from the vaccine name when they are present together in
  # the record, e.g. 'Hep A1' where '1' indicates the dosage.
  dosage_reason: str = pydantic.Field(
      description=(
          'Reason for setting the dosage field as 1, 2, booster etc. Usually'
          ' the dosage would be provided as a suffix to the vaccine name like'
          ' "Hep A-1" or "DTaP booster".'
      ),
  )
  dosage: str = pydantic.Field(
      description=(
          'Type of dosage e.g. 1, 2, booster etc. Use numbers or'
          ' "booster". For e.g. if the input is "Hep A1", then the dosage would'
          ' be "1" (first dose), for "MMR-2" (second dose), the dosage would be'
          ' "2" and so on. Set to "unknown" if not specified.'
      ),
  )
  vaccine_name: str = pydantic.Field(
      description=(
          'Standardized name of the vaccine WITHOUT dosage specified. In the'
          ' event that there is a choice of vaccine variations, pick the first'
          ' one. For example, Hep A1 should be extracted as Hep A, NOT Hep A1;'
          ' the "dosage" field should have "1" to represent that it is the'
          ' first dose.'
      )
  )
  date: Optional[datetime.datetime] = pydantic.Field(
      default=None,
      description=(
          'Date and time of vaccine administration in 24 hour format,'
          " considering AM/PM, often labeled as 'Date Given', 'Given On',"
          " 'Administered On', 'Date of Administration', or 'Vaccination Date'."
          " Do not confuse with 'Due Date', 'Next Due Date', or vaccine"
          " expiration date."
      ),
  )
  patient_type: PatientType = pydantic.Field(
      default=PatientType.UNKNOWN,
      description=(
          'Type of patient based on age when the vaccine was administered. If'
          ' the patient age is 18 or above, classify as ADULT. If the patient'
          ' age is less than 18, classify as PAEDIATRIC. If the age is not'
          ' available, classify as UNKNOWN.'
      ),
  )
  lot_number: Optional[str] = pydantic.Field(
      default=None,
      description='Lot number of the vaccine.',
  )
  manufacturer: Optional[str] = pydantic.Field(
      default=None,
      description='Manufacturer of the vaccine.',
  )
  vaccine_code: Annotated[Optional[str], json_schema.SkipJsonSchema()] = (
      pydantic.Field(default=None, description='SNOMED-CT Code of the vaccine.')
  )
  vaccine_code_name: Annotated[Optional[str], json_schema.SkipJsonSchema()] = (
      pydantic.Field(
          default=None,
          description='Name of the vaccine in the SNOMED-CT code system.',
      )
  )

  @pydantic.model_validator(mode='before')
  @classmethod
  def set_default_dosage(cls, data: Any) -> Any:
    if isinstance(data, dict):
      if not data.get('dosage'):
        data = dict(data)
        data['dosage'] = 'unknown'
      if not data.get('dosage_reason'):
        data = dict(data)
        data['dosage_reason'] = ''
    return data


class Dosage(MedicalData):
  """Represents dosage instructions for a medication."""

  instruction: Optional[str] = pydantic.Field(
      default=None,
      description='Timing or condition for dosage (e.g., "in the morning").'
      ' Include the frequency of the medication verbatim if present'
      ' (e.g., "every 12 hours", "every day", "1-0-0" etc.).',
  )
  dose_value: Optional[float] = pydantic.Field(
      default=None, description='Prescribed dose value.'
  )
  dose_unit: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Unit for dose amount (e.g., "TAB", "mL", "capsule", "mg", "drop",'
          ' "sachet", "vial", "applicatorful" etc.).'
      ),
  )
  frequency: Optional[int] = pydantic.Field(
      default=None,
      description=(
          'The number of times the medication should be taken per period. This'
          ' may sometimes be expressed as a numerical 3-digit pattern e.g.,'
          ' 0-1-0, which represents the number of times the medication should'
          ' be taken in the first half of the day, second half of the day and'
          ' night respectively. Extract this field to correctly reflect the'
          ' total number of times the medication should be taken in the'
          ' extracted period.'
      ),
  )
  frequency_period: Optional[float] = pydantic.Field(
      default=None,
      description=(
          'The period over which the medication should be taken `frequency`'
          ' times. This is NOT the total duration over which the medication is'
          ' prescribed.'
      ),
  )
  frequency_period_unit: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'The unit for `frequency_period` (e.g., "day", "week", "month").'
      ),
  )
  as_needed: Optional[bool] = pydantic.Field(
      default=None,
      description=(
          'Boolean flag indicating if the medication should be taken on an "as'
          ' needed" basis, inferred from dosage instructions.'
      ),
  )
  as_needed_for: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'The reason for taking the medication, to be used only when'
          ' as_needed is true (e.g., "for pain", "for nausea").'
      ),
  )

  # When dose_value is not specified, we assume dose_value prescribed is 1.
  # This todo is not open sourced as this falls in the copybara remove block.
  # TODO: Clinical review if this is safe to assume.
  @pydantic.field_validator('dose_value', mode='before')
  @classmethod
  def replace_none_with_default(cls, v):
    if v is None:
      return 1
    return v


# TODO: Add name_type enum field with values ["GENERIC", "BRAND", "SALT_FORM",
# "OTHER"]. for clinical coding purposes.
# TODO: Update medicine_form instruction to exclude route information.
# TODO: Separate fields for strength_value and strength_unit will be better for
# clinical coding.
class Medication(MedicalData):
  """Represents a prescribed or administered medication."""

  name: Annotated[str, json_schema.SkipJsonSchema()] = pydantic.Field(
      default=None, description='Full name of the medication.'
  )
  medicine_form: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Form as a complete word without abbreviations (e.g., "tablet",'
          ' "capsule", "syrup", "drop" etc.).'
      ),
  )
  brand_name: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Brand name ONLY. Exclude strength (e.g. 500mg), form (e.g. tablet,'
          ' syrup etc.), and active substances.'
      ),
  )
  active_substances: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Active ingredients extracted VERBATIM without strengths or form. DO'
          ' NOT add unwritten salt names or modify the names in any way. Join'
          ' multiple items strictly using'
          ' " + ".'
      ),
  )
  strength: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'Strength (e.g. "500mcg", "500mg + 125mg", "1g", "5ml" etc.). Join'
          ' multiples with " + ".'
      ),
  )
  medication_code: Annotated[Optional[str], json_schema.SkipJsonSchema()] = (
      pydantic.Field(default=None, description='SNOMED code of the medication.')
  )
  medication_code_name: Annotated[
      Optional[str], json_schema.SkipJsonSchema()
  ] = pydantic.Field(
      default=None, description='Name of the medication as per SNOMED.'
  )
  dosage_instructions: Optional[Dosage] = pydantic.Field(
      default=None, description='Dosage instructions for the medication.'
  )
  route: Optional[str] = pydantic.Field(
      default=None,
      description='Route of administration (e.g., "oral", "intravenous").',
  )
  start_date: Optional[datetime.date] = pydantic.Field(
      default=None,
      description=(
          'Start date of the medication course, often labeled as'
          " 'Start Date' or 'From'. If not explicitly specified,"
          ' use the prescription date.'
      ),
  )
  quantity_value: Optional[float] = pydantic.Field(
      default=None,
      description=(
          'The total numeric value of the quantity of medication'
          ' prescribed or dispensed, considering the entire duration of the'
          ' course. For e.g. if a tablet is prescribed 3 times a day for 4'
          ' days, the quantity value would be 3 x 4 = 12.'
      ),
  )
  quantity_unit: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'The unit of measurement for the quantity (e.g., "TAB", "mL",'
          ' "capsule", "mg", "drop", "sachet", "vial", "applicatorful" etc.).'
      ),
  )

  @pydantic.field_validator('brand_name', mode='before')
  @classmethod
  def sanitize_brand_name(cls, v: Optional[str]) -> Optional[str]:
    """Strips pharmaceutical form terms and leftover unit noise from brand names."""
    if not v:
      return v

    # Common Indian prescription form keywords & abbreviations
    form_keywords = (
        r'\b('
        r'tab|tabs|tablet|tablets|'
        r'cap|caps|capsule|capsules|'
        r'syp|syrup|syr|'
        r'inj|injection|'
        r'oint|ointment|crm|cream|gel|'
        r'drop|drops|drp|'
        r'soln|solution|susp|suspension|'
        r'respule|respules|rotacap|rotacaps|inhaler'
        r')\b'
    )

    # 1. Remove form words (case-insensitive)
    v = re.sub(form_keywords, '', v, flags=re.IGNORECASE)

    # 2. Clean up extra punctuation, trailing hyphens, and whitespace
    v = re.sub(r'[\,\.\/\-]+', ' ', v)
    v = ' '.join(v.split())

    return v

  @pydantic.field_validator('active_substances', mode='before')
  @classmethod
  def sanitize_active_substances(cls, v: Optional[str]) -> Optional[str]:
    if not v:
      return v
    v = re.sub(r'[\|\/]', ' + ', v)
    v = re.sub(
        r'\b\d+(\.\d+)?\s*(mg|g|ml|mcg|i\.?u\.?)\b', '', v, flags=re.IGNORECASE
    )
    return ' + '.join([part.strip() for part in v.split('+') if part.strip()])

  @pydantic.field_validator('strength', mode='before')
  @classmethod
  def sanitize_strength(cls, v: Optional[str]) -> Optional[str]:
    if not v:
      return v
    return normalize_unit(v)

  def model_post_init(self, context: Any) -> None:
    """Constructs full name using base_name, strength, and medicine_form."""
    if self.name:
      return
    parts = []
    if self.brand_name:
      parts.append(self.brand_name)
    if self.active_substances:
      if parts:
        parts.append(f'({self.active_substances})')
      else:
        parts.append(self.active_substances)
    if self.strength:
      parts.append(self.strength)
    if self.medicine_form:
      parts.append(self.medicine_form)
    self.name = ' '.join(parts)
