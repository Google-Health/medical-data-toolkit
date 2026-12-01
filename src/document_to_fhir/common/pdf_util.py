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
"""Utility functions for PDF processing and image conversion."""

import concurrent.futures
import io
import threading

from PIL import Image
import pypdfium2 as pdfium

# Module-level lock for PDFium rendering, as it's not thread-safe.
PDFIUM_RENDERER_LOCK = threading.Lock()

# The default DPI of PDFium is 72.
PDFIUM_DEFAULT_DPI = 72

# Maximum number of workers for parallel PDF conversion.
# Limited to a constant to avoid resource exhaustion in multi-core/shared
# environments.
_MAX_PDF_CONVERSION_WORKERS = 8


def extract_pil_images_from_pdf(
    file_content: bytes,
    target_pdf_to_image_dpi: int,
    *,
    max_pages: int | None = None,
) -> list[Image.Image]:
  """Extracts each page of a PDF and renders it to a PIL Image.

  Args:
    file_content: Raw byte content of the PDF file.
    target_pdf_to_image_dpi: The target DPI for rendering PDF pages.
    max_pages: Optional maximum allowed page count. Raises ValueError before
      rendering any pages if the PDF exceeds this count.

  Returns:
    A list of PIL Image objects, one for each page.

  Raises:
    ValueError: If max_pages is non-positive or the PDF exceeds max_pages.
  """
  if max_pages is not None and max_pages <= 0:
    raise ValueError("max_pages must be a positive integer.")

  pil_images = []
  with PDFIUM_RENDERER_LOCK:
    pdf_file = pdfium.PdfDocument(file_content)
    try:
      if max_pages is not None and len(pdf_file) > max_pages:
        raise ValueError(
            f"PDF has {len(pdf_file)} pages, exceeding max_pages={max_pages}."
        )
      for page in pdf_file:
        try:
          pil_images.append(
              page.render(
                  scale=target_pdf_to_image_dpi / PDFIUM_DEFAULT_DPI
              ).to_pil()
          )
        finally:
          page.close()
    finally:
      pdf_file.close()
  return pil_images


def _convert_to_png_bytes(pil_image: Image.Image) -> bytes:
  img_byte_arr = io.BytesIO()
  pil_image.save(img_byte_arr, format="PNG", compress_level=1, optimize=False)
  return img_byte_arr.getvalue()


def convert_pdf_pages_to_png_images(
    file_content: bytes,
    target_pdf_to_image_dpi: int,
    max_workers: int | None = None,
    *,
    max_pages: int | None = None,
) -> list[bytes]:
  """Converts each page of a PDF to a binary PNG image.

  Args:
    file_content: Raw byte content of the PDF file.
    target_pdf_to_image_dpi: The target DPI for rendering PDF pages to images.
    max_workers: Optional maximum number of workers for parallel PDF conversion.
      Defaults to `_MAX_PDF_CONVERSION_WORKERS` when `None`; `1` converts pages
      sequentially without creating a thread pool.
    max_pages: Optional maximum allowed page count before rendering.

  Returns:
    A list of byte arrays, each representing a PNG image of a page.

  Raises:
    ValueError: If `max_workers` or `max_pages` is non-positive, or if the PDF
      exceeds `max_pages`.
  """
  if max_workers is not None and max_workers < 1:
    raise ValueError("max_workers must be a positive integer.")

  # 1. Get the list of PIL images
  pil_images = extract_pil_images_from_pdf(
      file_content, target_pdf_to_image_dpi, max_pages=max_pages
  )

  if not pil_images:
    return []

  if max_workers is None:
    max_workers = _MAX_PDF_CONVERSION_WORKERS

  num_workers = min(max_workers, len(pil_images))
  if num_workers == 1:
    return [_convert_to_png_bytes(img) for img in pil_images]

  with concurrent.futures.ThreadPoolExecutor(
      max_workers=num_workers
  ) as executor:
    # map preserves the order of pages
    png_images = list(executor.map(_convert_to_png_bytes, pil_images))

  return png_images
