from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pymupdf  # PyMuPDF


@dataclass
class RenderedPage:
    """Represents a single rendered page from a PDF or image document."""

    page_index: int  # 1-based page number
    image_bgr: np.ndarray
    width_px: int
    height_px: int
    width_pt: float
    height_pt: float
    source_type: str  # "pdf" or "image"
    dpi: int


class PDFProcessor:
    """Processes uploaded PDFs using PyMuPDF (fitz) and normalizes image documents."""

    def __init__(self, default_dpi: int = 200, max_pages: int = 20):
        self.default_dpi = default_dpi
        self.max_pages = max_pages

    def process_document(
        self, file_bytes: bytes, filename: str, dpi: int | None = None
    ) -> List[RenderedPage]:
        """Render a PDF (via PyMuPDF) or image file into BGR numpy arrays."""
        ext = Path(filename).suffix.lower()
        target_dpi = dpi or self.default_dpi

        if ext == ".pdf":
            return self._render_pdf(file_bytes, target_dpi)
        return self._load_image(file_bytes, filename, target_dpi)

    def _render_pdf(self, file_bytes: bytes, dpi: int) -> List[RenderedPage]:
        pages: List[RenderedPage] = []
        scale = dpi / 72.0
        matrix = pymupdf.Matrix(scale, scale)

        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            if doc.page_count == 0:
                raise ValueError("Uploaded PDF contains 0 pages.")

            page_limit = min(doc.page_count, self.max_pages)
            for idx in range(page_limit):
                page = doc.load_page(idx)
                rect = page.rect
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )
                if pix.n == 4:
                    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGBA2BGR)
                elif pix.n == 1:
                    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2BGR)
                else:
                    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

                pages.append(
                    RenderedPage(
                        page_index=idx + 1,
                        image_bgr=img_bgr,
                        width_px=pix.width,
                        height_px=pix.height,
                        width_pt=float(rect.width),
                        height_pt=float(rect.height),
                        source_type="pdf",
                        dpi=dpi,
                    )
                )

        return pages

    def _load_image(
        self, file_bytes: bytes, filename: str, dpi: int
    ) -> List[RenderedPage]:
        # Decode preserving alpha so transparent PNGs composite onto white instead of black
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        raw = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        img_bgr = self._normalize_channels_to_bgr(raw)

        if img_bgr is None:
            ext = Path(filename).suffix.lstrip(".").lower() or "png"
            with pymupdf.open(stream=file_bytes, filetype=ext) as img_doc:
                page = img_doc.load_page(0)
                pix = page.get_pixmap(alpha=False)
                img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        if img_bgr is None:
            raise ValueError(f"Could not decode image file '{filename}'.")

        h, w = img_bgr.shape[:2]
        return [
            RenderedPage(
                page_index=1,
                image_bgr=img_bgr,
                width_px=w,
                height_px=h,
                width_pt=float(w * 72.0 / dpi),
                height_pt=float(h * 72.0 / dpi),
                source_type="image",
                dpi=dpi,
            )
        ]

    @staticmethod
    def _normalize_channels_to_bgr(img: np.ndarray | None) -> np.ndarray | None:
        if img is None:
            return None
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            bgr = img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
            return np.clip(bgr, 0, 255).astype(np.uint8)
        return img

