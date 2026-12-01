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
from unittest import mock

from absl.testing import absltest
import pydantic

from src.document_to_fhir.common.schema import resources
from src.document_to_fhir.core.medical_coding.mapper import terminology_mapper


class _ChildMedicalData(resources.MedicalData):
  name: str = ""


class _UnmappedMedicalData(resources.MedicalData):
  label: str = ""


class _ContainerModel(pydantic.BaseModel):
  single_child: _ChildMedicalData | None = None
  children: list[_ChildMedicalData] = pydantic.Field(default_factory=list)
  unmapped: _UnmappedMedicalData | None = None


class _RootMedicalData(resources.MedicalData):
  nested: _ContainerModel | None = None


class TerminologyMapperTest(absltest.TestCase):

  def test_enrich_terminology_recursive_maps_root_nested_and_list_items(self):
    root_mapper = mock.create_autospec(
        terminology_mapper.ITerminologyMapper, instance=True
    )
    child_mapper = mock.create_autospec(
        terminology_mapper.ITerminologyMapper, instance=True
    )
    single_child = _ChildMedicalData(name="single")
    list_child_1 = _ChildMedicalData(name="item1")
    list_child_2 = _ChildMedicalData(name="item2")
    root = _RootMedicalData(
        nested=_ContainerModel(
            single_child=single_child,
            children=[list_child_1, list_child_2],
            unmapped=_UnmappedMedicalData(label="skip"),
        )
    )
    registry: dict[
        type[resources.MedicalData], terminology_mapper.ITerminologyMapper
    ] = {
        _RootMedicalData: root_mapper,
        _ChildMedicalData: child_mapper,
    }

    terminology_mapper.enrich_terminology_recursive(root, registry)

    root_mapper.map_inplace.assert_called_once_with(root)
    self.assertEqual(
        child_mapper.map_inplace.call_args_list,
        [
            mock.call(single_child),
            mock.call(list_child_1),
            mock.call(list_child_2),
        ],
    )

  def test_enrich_terminology_recursive_noop_when_model_is_none(self):
    mapper = mock.create_autospec(
        terminology_mapper.ITerminologyMapper, instance=True
    )

    terminology_mapper.enrich_terminology_recursive(
        None, {_ChildMedicalData: mapper}
    )

    mapper.map_inplace.assert_not_called()

  def test_enrich_terminology_recursive_noop_when_registry_none_or_empty(self):
    child = _ChildMedicalData(name="single")

    terminology_mapper.enrich_terminology_recursive(child, None)
    terminology_mapper.enrich_terminology_recursive(child, {})


if __name__ == "__main__":
  absltest.main()
