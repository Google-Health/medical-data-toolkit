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

from absl import flags
from absl.testing import absltest

from src.document_to_fhir.common import file_util


flags.FLAGS.mark_as_parsed()


class FileUtilTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_dir = self.create_tempdir()
    # 5 dummy pages represented as byte strings
    self.sample_images = [
        b"page_1_data",
        b"page_2_data",
        b"page_3_data",
        b"page_4_data",
        b"page_5_data",
    ]

  def test_fetch_images_by_page_ranges(self):

    # Custom page range.
    result = file_util.fetch_images_by_page_range(
        self.sample_images, start_page=2, end_page=4
    )
    self.assertLen(result, 3)
    self.assertEqual(
        result,
        [b"page_2_data", b"page_3_data", b"page_4_data"],
    )

    # Empty image list.
    with self.assertRaises(ValueError):
      file_util.fetch_images_by_page_range(
          [], start_page=1, end_page=0
      )

    # Slicing start_page == end_page returns exactly one page.
    result = file_util.fetch_images_by_page_range(
        self.sample_images, start_page=3, end_page=3
    )
    self.assertLen(result, 1)
    self.assertEqual(result, [b"page_3_data"])

    # 1-indexed start_page < 1 must raise ValueError.
    with self.assertRaises(ValueError):
      file_util.fetch_images_by_page_range(
          self.sample_images, start_page=0, end_page=3
      )

    # end_page beyond total_pages must raise ValueError.
    with self.assertRaises(ValueError):
      file_util.fetch_images_by_page_range(
          self.sample_images, start_page=1, end_page=10
      )

    # start_page > end_page should return an error.
    with self.assertRaises(ValueError):
      file_util.fetch_images_by_page_range(
          self.sample_images, start_page=4, end_page=2
      )

    # start_page beyond the total number of pages should return an error.
    with self.assertRaises(ValueError):
      file_util.fetch_images_by_page_range(
          self.sample_images, start_page=10, end_page=0
      )

  def test_open_file_and_file_exists(self):
    test_path = os.path.join(self.temp_dir.full_path, "sample.txt")
    self.assertFalse(file_util.file_exists(test_path))

    with file_util.open_file(test_path, "w") as f:
      f.write("hello world\n")

    self.assertTrue(file_util.file_exists(test_path))
    with file_util.open_file(test_path, "r") as f:
      content = f.read()
    self.assertEqual(content, "hello world\n")

  def test_read_text_file_and_read_prompt(self):
    prompt_path = os.path.join(self.temp_dir.full_path, "prompt.txt")
    with file_util.open_file(prompt_path, "w") as f:
      f.write("  prompt instructions \n")

    self.assertEqual(
        file_util.read_text_file(prompt_path), "prompt instructions"
    )
    self.assertEqual(file_util.read_prompt(prompt_path), "prompt instructions")

  def test_file_exists_empty_string(self):
    self.assertFalse(file_util.file_exists(""))

  def test_file_exists_none(self):
    self.assertFalse(file_util.file_exists(None))


if __name__ == "__main__":
  absltest.main()
