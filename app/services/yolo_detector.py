from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import List, Tuple

import cv2
from huggingface_hub import hf_hub_download
import numpy as np
from ultralytics import YOLO

from app.config import (
    DEFAULT_YOLO_CONF,
    DEFAULT_YOLO_IOU,
    MODELS_DIR,
    YOLO_FILENAME,
    YOLO_MODEL_PATH,
    YOLO_REPO_ID,
)


@dataclass
class SignatureDetection:
    """Bounding box and metadata for a signature detected by YOLO."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    label: str
    detection_method: str  # "yolo" or "opencv_fallback"


class YOLOSignatureDetector:
    """Automatically detects signatures within rendered document pages using YOLO."""

    def __init__(self, model_path: Path = YOLO_MODEL_PATH):
        self.model_path = model_path
        self._model: YOLO | None = None

    def ensure_loaded(self) -> YOLO:
        if self._model is not None:
            return self._model

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        if not self.model_path.exists():
            downloaded = hf_hub_download(
                repo_id=YOLO_REPO_ID, filename=YOLO_FILENAME
            )
            shutil.copy(downloaded, self.model_path)

        self._model = YOLO(str(self.model_path))
        return self._model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def detect(
        self,
        image_bgr: np.ndarray,
        conf: float = DEFAULT_YOLO_CONF,
        iou: float = DEFAULT_YOLO_IOU,
        allow_fallback: bool = False,
    ) -> Tuple[List[SignatureDetection], np.ndarray]:
        """Run multi-scale YOLO inference on a page image and return NMS-merged detections."""
        model = self.ensure_loaded()
        h, w = image_bgr.shape[:2]

        # Multi-scale inference improves recall across varied document DPIs & signature sizes
        imgsz_list = [640, 1024] if max(h, w) >= 900 else [640]
        raw_boxes: List[List[float]] = []
        raw_scores: List[float] = []
        raw_labels: List[str] = []

        for imgsz in imgsz_list:
            results = model.predict(
                source=image_bgr,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                verbose=False,
            )
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                names = results[0].names or model.names
                for box in boxes:
                    coords = box.xyxy[0].cpu().numpy().tolist()
                    x1 = max(0, int(round(coords[0])))
                    y1 = max(0, int(round(coords[1])))
                    x2 = min(w, int(round(coords[2])))
                    y2 = min(h, int(round(coords[3])))
                    if x2 - x1 < 8 or y2 - y1 < 8:
                        continue
                    score = float(box.conf[0].cpu().item())
                    cls_id = int(box.cls[0].cpu().item())
                    label = str(names.get(cls_id, "signature"))
                    raw_boxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
                    raw_scores.append(score)
                    raw_labels.append(label)

        detections: List[SignatureDetection] = []
        if raw_boxes:
            indices = cv2.dnn.NMSBoxes(
                raw_boxes, raw_scores, score_threshold=conf, nms_threshold=iou
            )
            flat_indices = (
                indices.flatten().tolist() if hasattr(indices, "flatten") else list(indices)
            )
            for idx in flat_indices:
                x, y, bw, bh = raw_boxes[idx]
                score = raw_scores[idx]
                aspect = bw / max(1.0, bh)
                # Reject square/vertical non-signature logos/icons unless YOLO is very confident
                if aspect < 1.15 and score < 0.65:
                    continue
                detections.append(
                    SignatureDetection(
                        bbox=(int(x), int(y), int(x + bw), int(y + bh)),
                        confidence=score,
                        label=raw_labels[idx],
                        detection_method="yolo",
                    )
                )

        # Sort top-to-bottom, left-to-right for deterministic indexing
        detections.sort(key=lambda d: (d.bbox[1], d.bbox[0]))

        if not detections and allow_fallback:
            fallback = self._fallback_ink_region(image_bgr)
            if fallback is not None:
                detections.append(fallback)

        annotated = self._draw_annotations(image_bgr, detections)
        return detections, annotated

    def _fallback_ink_region(
        self, image_bgr: np.ndarray
    ) -> SignatureDetection | None:
        """Fallback ONLY for tightly cropped signature snippets (never full-page documents)."""
        h, w = image_bgr.shape[:2]
        if max(h, w) > 950:
            return None
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        points = cv2.findNonZero(thresh)
        if points is None:
            return None
        x, y, bw, bh = cv2.boundingRect(points)
        area_ratio = (bw * bh) / max(1, w * h)
        if area_ratio < 0.05:
            return None
        pad = 12
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + bw + pad)
        y2 = min(h, y + bh + pad)
        return SignatureDetection(
            bbox=(x1, y1, x2, y2),
            confidence=0.0,
            label="signature (fallback)",
            detection_method="opencv_fallback",
        )

    @staticmethod
    def _draw_annotations(
        image_bgr: np.ndarray, detections: List[SignatureDetection]
    ) -> np.ndarray:
        canvas = image_bgr.copy()
        for idx, det in enumerate(detections, start=1):
            x1, y1, x2, y2 = det.bbox
            is_yolo = det.detection_method == "yolo"
            color = (16, 185, 129) if is_yolo else (245, 158, 11)  # emerald / amber in BGR
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)

            text = (
                f"#{idx} {det.label} {det.confidence * 100:.1f}%"
                if is_yolo
                else f"#{idx} fallback crop"
            )
            (tw, th), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
            )
            label_y1 = max(0, y1 - th - baseline - 10)
            label_y2 = max(th + baseline + 10, y1)
            cv2.rectangle(
                canvas, (x1, label_y1), (x1 + tw + 12, label_y2), color, -1
            )
            cv2.putText(
                canvas,
                text,
                (x1 + 6, label_y2 - baseline - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return canvas

