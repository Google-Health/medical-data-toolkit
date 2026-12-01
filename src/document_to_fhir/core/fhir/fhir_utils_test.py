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
import json

from absl.testing import absltest
from absl.testing import parameterized

from google.fhir.r4.proto.core import codes_pb2
from google.fhir.r4.proto.core.resources import bundle_and_contained_resource_pb2 as fhir_pb2
from src.document_to_fhir.core.fhir import fhir_utils


class FhirUtilsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="none_returns_none",
          fhir_bundle=None,
          expected=None,
      ),
      dict(
          testcase_name="json_string_passthrough",
          fhir_bundle='{"resourceType": "Bundle"}',
          expected='{"resourceType": "Bundle"}',
      ),
      dict(
          testcase_name="dict_serialized_to_json",
          fhir_bundle={"resourceType": "Bundle", "type": "document"},
          expected='{"resourceType": "Bundle", "type": "document"}',
      ),
  )
  def test_serialize_fhir_bundle_to_json_string_non_proto(
      self, fhir_bundle, expected
  ):
    self.assertEqual(
        fhir_utils.serialize_fhir_bundle_to_json_string(fhir_bundle),
        expected,
    )

  def test_serialize_fhir_bundle_to_json_string_proto(self):
    bundle = fhir_pb2.Bundle()
    bundle.type.value = codes_pb2.BundleTypeCode.DOCUMENT

    serialized = fhir_utils.serialize_fhir_bundle_to_json_string(bundle)

    self.assertIsNotNone(serialized)
    assert serialized is not None
    parsed = json.loads(serialized)
    self.assertEqual(parsed["resourceType"], "Bundle")
    self.assertEqual(parsed["type"], "document")


if __name__ == "__main__":
  absltest.main()
