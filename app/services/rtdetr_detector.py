from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

from app.config import (
    DEFAULT_DETECTOR_CONF,
    DEFAULT_DETECTOR_IOU,
    MODELS_DIR,
    RTDETR_BASE_MODEL,
    RTDETR_MODEL_DIR,
)


@dataclass
class SignatureDetection:
    """Bounding box and metadata for a signature detected by RT-DETR."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    label: str
    detection_method: str  # "rtdetr" or "opencv_fallback"


class RTDETRSignatureDetector:
    """Automatically detects signatures within document pages using Apache-2.0 RT-DETR."""

    def __init__(self, model_dir: Path = RTDETR_MODEL_DIR):
        self.model_dir = model_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model: RTDetrForObjectDetection | None = None
        self._processor: RTDetrImageProcessor | None = None
        self.weights_trained: bool = False

    def ensure_loaded(self) -> Tuple[RTDetrForObjectDetection, RTDetrImageProcessor]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        if self.model_dir.exists() and (self.model_dir / "config.json").exists():
            processor = RTDetrImageProcessor.from_pretrained(str(self.model_dir))
            model = RTDetrForObjectDetection.from_pretrained(str(self.model_dir))
            self.weights_trained = True
        else:
            processor = RTDetrImageProcessor.from_pretrained(
                RTDETR_BASE_MODEL, size={"height": 480, "width": 480}
            )
            model = RTDetrForObjectDetection.from_pretrained(
                RTDETR_BASE_MODEL,
                num_labels=1,
                id2label={0: "signature"},
                label2id={"signature": 0},
                ignore_mismatched_sizes=True,
            )
            self.weights_trained = False

        model.to(self.device)
        model.eval()
        self._model = model
        self._processor = processor
        return self._model, self._processor

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @torch.inference_mode()
    def detect(
        self,
        image_bgr: np.ndarray,
        conf: float = DEFAULT_DETECTOR_CONF,
        iou: float = DEFAULT_DETECTOR_IOU,
        allow_fallback: bool = False,
        source_type: str = "pdf",
    ) -> Tuple[List[SignatureDetection], np.ndarray]:
        """Run Apache-2.0 RT-DETR inference on a page image and return NMS-filtered detections."""
        model, processor = self.ensure_loaded()
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        inputs = processor(images=pil_img, return_tensors="pt").to(self.device)
        outputs = model(**inputs)

        detections = self._postprocess_outputs(
            outputs, processor, model, h, w, conf=conf, iou=iou
        )

        # On standalone uploaded images, retry post-processing at lower conf before falling back
        if not detections and source_type == "image" and conf > 0.20:
            detections = self._postprocess_outputs(
                outputs, processor, model, h, w, conf=0.20, iou=iou
            )

        detections.sort(key=lambda d: (d.bbox[1], d.bbox[0]))

        if not detections and allow_fallback:
            fallback = self._fallback_ink_region(image_bgr, source_type=source_type)
            if fallback is not None:
                detections.append(fallback)

        annotated = self._draw_annotations(image_bgr, detections)
        return detections, annotated

    def _postprocess_outputs(
        self,
        outputs,
        processor: RTDetrImageProcessor,
        model: RTDetrForObjectDetection,
        h: int,
        w: int,
        conf: float,
        iou: float,
    ) -> List[SignatureDetection]:
        results = processor.post_process_object_detection(
            outputs,
            target_sizes=torch.tensor([(h, w)], device=self.device),
            threshold=conf,
        )[0]

        raw_boxes: List[List[float]] = []
        raw_scores: List[float] = []
        raw_labels: List[str] = []

        for score_t, label_t, box_t in zip(
            results["scores"], results["labels"], results["boxes"]
        ):
            coords = box_t.cpu().tolist()
            x1 = max(0, int(round(coords[0])))
            y1 = max(0, int(round(coords[1])))
            x2 = min(w, int(round(coords[2])))
            y2 = min(h, int(round(coords[3])))
            bw = x2 - x1
            bh = y2 - y1
            if bw < 12 or bh < 10:
                continue

            score = float(score_t.cpu().item())
            cls_id = int(label_t.cpu().item())
            label = str(model.config.id2label.get(cls_id, "signature"))
            raw_boxes.append([float(x1), float(y1), float(bw), float(bh)])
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
                detections.append(
                    SignatureDetection(
                        bbox=(int(x), int(y), int(x + bw), int(y + bh)),
                        confidence=raw_scores[idx],
                        label=raw_labels[idx],
                        detection_method="rtdetr",
                    )
                )

        return self._suppress_contained_boxes(detections, ios_threshold=0.75)

    @staticmethod
    def _suppress_contained_boxes(
        detections: List[SignatureDetection], ios_threshold: float = 0.75
    ) -> List[SignatureDetection]:
        """Drop lower-confidence boxes that overlap >=75% of a higher-confidence box's area."""
        if len(detections) <= 1:
            return detections
        ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
        kept: List[SignatureDetection] = []
        for cand in ordered:
            cx1, cy1, cx2, cy2 = cand.bbox
            c_area = max(1, (cx2 - cx1) * (cy2 - cy1))
            drop = False
            for k in kept:
                kx1, ky1, kx2, ky2 = k.bbox
                k_area = max(1, (kx2 - kx1) * (ky2 - ky1))
                ix1, iy1 = max(cx1, kx1), max(cy1, ky1)
                ix2, iy2 = min(cx2, kx2), min(cy2, ky2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    if inter / min(c_area, k_area) >= ios_threshold:
                        drop = True
                        break
            if not drop:
                kept.append(cand)
        return kept

    def _fallback_ink_region(
        self, image_bgr: np.ndarray, source_type: str = "pdf"
    ) -> SignatureDetection | None:
        """Fallback for standalone signature photos/snippets when RT-DETR finds 0 boxes."""
        h, w = image_bgr.shape[:2]
        if source_type != "image" and max(h, w) > 950:
            return None
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        bg_k = max(21, (min(h, w) // 8) | 1)
        bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k)))
        norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
        _, thresh = cv2.threshold(
            norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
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
            is_rtdetr = det.detection_method == "rtdetr"
            color = (16, 185, 129) if is_rtdetr else (245, 158, 11)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)

            text = (
                f"#{idx} {det.label} {det.confidence * 100:.1f}%"
                if is_rtdetr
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

