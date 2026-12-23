from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np

from app.config import SIAMESE_INPUT_SIZE


@dataclass
class PreprocessedSignature:
    """Outputs of the OpenCV signature extraction & preprocessing pipeline."""

    raw_crop_bgr: np.ndarray
    grayscale_clean: np.ndarray
    binary_ink: np.ndarray  # White background, black ink (visual inspection)
    siamese_canvas: np.ndarray  # Normalized 224x224 RGB image (white bg, dark ink)
    metrics: Dict[str, float | int]


class OpenCVSignaturePreprocessor:
    """Extracts, crops, denoises, binarizes, and normalizes signature regions with OpenCV."""

    def __init__(self, target_size: int = SIAMESE_INPUT_SIZE, margin_px: int = 16):
        self.target_size = target_size
        self.margin_px = margin_px

    def preprocess_from_page(
        self, page_bgr: np.ndarray, bbox: Tuple[int, int, int, int]
    ) -> PreprocessedSignature:
        """Crop a detected signature from a document page and run the full OpenCV pipeline."""
        raw_crop = self._crop_with_padding(page_bgr, bbox)
        return self.preprocess_crop(raw_crop)

    def preprocess_crop(self, raw_crop_bgr: np.ndarray) -> PreprocessedSignature:
        """Run OpenCV grayscale normalization, binarization, tight cropping, and canvas alignment."""
        if raw_crop_bgr is None or raw_crop_bgr.size == 0:
            raise ValueError("Empty signature crop provided to OpenCV preprocessor.")

        if len(raw_crop_bgr.shape) == 2:
            raw_crop_bgr = cv2.cvtColor(raw_crop_bgr, cv2.COLOR_GRAY2BGR)

        gray = cv2.cvtColor(raw_crop_bgr, cv2.COLOR_BGR2GRAY)

        # Illumination normalization via morphological background estimation
        bg_kernel_size = max(21, (min(gray.shape[:2]) // 5) | 1)
        bg_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (bg_kernel_size, bg_kernel_size)
        )
        background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, bg_kernel)
        background = np.maximum(background, 1)
        normalized = cv2.divide(gray, background, scale=255)

        # Mild Gaussian blur to suppress scanner grain before thresholding
        denoised = cv2.GaussianBlur(normalized, (3, 3), 0)

        # Otsu thresholding (inverted: ink=255, background=0)
        otsu_val, binary_inv = cv2.threshold(
            denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # Guard against blank/nearly-uniform crops where Otsu can pick a noisy threshold
        if np.std(denoised) < 6.0:
            _, binary_inv = cv2.threshold(denoised, 235, 255, cv2.THRESH_BINARY_INV)

        # Remove isolated speckles via connected components (scales gently with crop size)
        min_speckle = max(4, (gray.shape[0] * gray.shape[1]) // 8000)
        clean_inv, component_count = self._remove_speckles(binary_inv, min_area=min_speckle)

        # Suppress solid screenshot/border bars touching the outer edges (>80% solid dark across edge)
        clean_inv = self._strip_solid_border_bars(clean_inv)

        # Tightly crop around the actual ink strokes
        tx1, ty1, tx2, ty2 = self._tight_ink_bbox(clean_inv)
        tight_inv = clean_inv[ty1:ty2, tx1:tx2]
        tight_gray = denoised[ty1:ty2, tx1:tx2]

        # Normalize foreground ink darkness so faint gray/blue scans match crisp black pen strokes
        ink_pixels = tight_gray[tight_inv > 0]
        if ink_pixels.size > 0:
            p_low = float(np.percentile(ink_pixels, 5))
            denom = max(10.0, float(otsu_val) - p_low)
            rescaled = np.clip((tight_gray.astype(np.float32) - p_low) * (180.0 / denom), 0, 210)
        else:
            rescaled = tight_gray.astype(np.float32)

        # Preserve natural anti-aliased ink edges on pure white background
        soft_mask = cv2.dilate(
            tight_inv, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
        )
        clean_ink_gray = np.where(soft_mask > 0, rescaled, 255.0).astype(np.uint8)

        # Build centered aspect-ratio-preserving canvas for Siamese Neural Network
        canvas_gray = self._fit_to_square_canvas(
            clean_ink_gray, target_size=self.target_size, margin_px=self.margin_px
        )
        siamese_canvas = cv2.cvtColor(canvas_gray, cv2.COLOR_GRAY2BGR)

        # Binary inspection image (black ink on pure white)
        binary_ink = 255 - tight_inv

        metrics = self._compute_metrics(tight_inv, component_count, float(otsu_val))

        return PreprocessedSignature(
            raw_crop_bgr=raw_crop_bgr,
            grayscale_clean=clean_ink_gray,
            binary_ink=binary_ink,
            siamese_canvas=siamese_canvas,
            metrics=metrics,
        )

    @staticmethod
    def _crop_with_padding(
        page_bgr: np.ndarray, bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        h, w = page_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        pad_x = int(np.clip(bw * 0.02, 2, 8))
        pad_y = int(np.clip(bh * 0.03, 2, 8))
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        return page_bgr[cy1:cy2, cx1:cx2].copy()

    @staticmethod
    def _remove_speckles(
        binary_inv: np.ndarray, min_area: int = 4
    ) -> Tuple[np.ndarray, int]:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_inv, connectivity=8
        )
        if num_labels <= 1:
            return binary_inv, 0

        cleaned = np.zeros_like(binary_inv)
        kept = 0
        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area >= min_area:
                cleaned[labels == label_id] = 255
                kept += 1

        # If everything was filtered out, keep the original mask
        if kept == 0:
            return binary_inv, max(0, num_labels - 1)
        return cleaned, kept

    @staticmethod
    def _strip_solid_border_bars(binary_inv: np.ndarray) -> np.ndarray:
        """Clear solid dark UI/screenshot bars flush against crop borders."""
        out = binary_inv.copy()
        h, w = out.shape[:2]
        band = max(4, min(28, min(h, w) // 5))
        # Top / bottom solid bars
        for y in range(band):
            if np.mean(out[y, :] > 0) > 0.78:
                out[y, :] = 0
            if np.mean(out[h - 1 - y, :] > 0) > 0.78:
                out[h - 1 - y, :] = 0
        # Left / right solid bars
        for x in range(band):
            if np.mean(out[:, x] > 0) > 0.78:
                out[:, x] = 0
            if np.mean(out[:, w - 1 - x] > 0) > 0.78:
                out[:, w - 1 - x] = 0
        return out

    @staticmethod
    def _tight_ink_bbox(binary_inv: np.ndarray) -> Tuple[int, int, int, int]:
        h, w = binary_inv.shape[:2]
        pts = cv2.findNonZero(binary_inv)
        if pts is None:
            return 0, 0, w, h
        x, y, bw, bh = cv2.boundingRect(pts)
        pad = 4
        return (
            max(0, x - pad),
            max(0, y - pad),
            min(w, x + bw + pad),
            min(h, y + bh + pad),
        )

    @staticmethod
    def _fit_to_square_canvas(
        img_gray: np.ndarray, target_size: int = 224, margin_px: int = 16
    ) -> np.ndarray:
        canvas = np.full((target_size, target_size), 255, dtype=np.uint8)
        h, w = img_gray.shape[:2]
        avail = max(16, target_size - 2 * margin_px)
        scale = min(avail / max(1, w), avail / max(1, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(img_gray, (new_w, new_h), interpolation=interp)

        y_off = (target_size - new_h) // 2
        x_off = (target_size - new_w) // 2
        canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
        return canvas

    @staticmethod
    def _compute_metrics(
        tight_inv: np.ndarray, component_count: int, otsu_threshold: float
    ) -> Dict[str, float | int]:
        h, w = tight_inv.shape[:2]
        total_pixels = max(1, h * w)
        ink_pixels = int(np.count_nonzero(tight_inv))
        ink_density = round((ink_pixels / total_pixels) * 100.0, 2)
        aspect_ratio = round(w / max(1, h), 2)

        # Estimate stroke width via Euclidean distance transform
        if ink_pixels > 0:
            dist = cv2.distanceTransform(tight_inv, cv2.DIST_L2, 3)
            fg_dist = dist[tight_inv > 0]
            avg_stroke_px = round(float(np.mean(fg_dist) * 2.0), 2)
        else:
            avg_stroke_px = 0.0

        return {
            "crop_width": int(w),
            "crop_height": int(h),
            "aspect_ratio": aspect_ratio,
            "ink_density_pct": ink_density,
            "connected_components": int(component_count),
            "avg_stroke_width_px": avg_stroke_px,
            "otsu_threshold": round(otsu_threshold, 1),
        }

