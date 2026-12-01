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
"""Terminology mapper interface and recursive enrichment helpers."""

import abc
from collections.abc import Mapping

import pydantic

from src.document_to_fhir.common.schema import resources


class ITerminologyMapper(abc.ABC):
  """Interface for mapping clinical entities to standard medical codes."""

  @abc.abstractmethod
  def map_inplace(self, model_instance: resources.MedicalData):
    """Takes a MedicalData like LabTest and updates its medical coding."""


def enrich_terminology_recursive(
    model: pydantic.BaseModel | None,
    mapper_registry: (
        Mapping[type[resources.MedicalData], ITerminologyMapper] | None
    ),
) -> None:
  """Walks a Pydantic or MedicalData tree to apply terminology mapping in-place.

  Args:
    model: The Pydantic or MedicalData model to enrich. If None, this is a
      no-op.
    mapper_registry: Mapping from MedicalData subclasses to terminology mappers.
      If None or empty, this is a no-op.
  """
  if model is None or not mapper_registry:
    return
  if isinstance(model, resources.MedicalData):
    mapper = mapper_registry.get(type(model))
    if mapper:
      mapper.map_inplace(model)

  for _, value in model:
    if isinstance(value, list):
      for item in value:
        if isinstance(item, pydantic.BaseModel):
          enrich_terminology_recursive(item, mapper_registry)
    elif isinstance(value, pydantic.BaseModel):
      enrich_terminology_recursive(value, mapper_registry)
