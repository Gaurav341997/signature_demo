import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch

from app.config import (
    DEFAULT_DETECTOR_CONF,
    DEFAULT_MATCH_THRESHOLD,
    DEFAULT_PDF_DPI,
    DEFAULT_REVIEW_THRESHOLD,
)
from app.services.opencv_preprocessor import OpenCVSignaturePreprocessor
from app.services.pdf_processor import PDFProcessor
from app.services.rtdetr_detector import RTDETRSignatureDetector
from app.services.siamese_network import SiameseSignatureMatcher


def encode_image_data_url(
    img: np.ndarray, ext: str = ".png", max_dim: int | None = None
) -> str:
    """Encode a BGR or grayscale numpy image as a base64 data URL for stateless UI display."""
    out = img
    if max_dim is not None:
        h, w = out.shape[:2]
        scale = max_dim / max(h, w)
        if scale < 1.0:
            out = cv2.resize(
                out,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
    params = [cv2.IMWRITE_JPEG_QUALITY, 88] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, out, params)
    if not ok:
        raise ValueError("Failed to encode image.")
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


@dataclass
class ExtractedSignatureRecord:
    sig_id: str
    doc_index: int
    doc_name: str
    page_index: int
    sig_index_in_doc: int
    bbox: Tuple[int, int, int, int]
    detector_confidence: float
    detection_method: str
    raw_crop_url: str
    binary_ink_url: str
    siamese_canvas_url: str
    metrics: Dict[str, float | int]
    embedding: torch.Tensor

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "sig_id": self.sig_id,
            "doc_index": self.doc_index,
            "doc_name": self.doc_name,
            "page_index": self.page_index,
            "sig_index_in_doc": self.sig_index_in_doc,
            "bbox": list(self.bbox),
            "detector_confidence": round(self.detector_confidence * 100.0, 2),
            "detection_method": self.detection_method,
            "raw_crop_url": self.raw_crop_url,
            "binary_ink_url": self.binary_ink_url,
            "siamese_canvas_url": self.siamese_canvas_url,
            "metrics": self.metrics,
        }


def _cluster_signatures(
    records: List[ExtractedSignatureRecord],
    matrix_scores: List[List[float]],
    match_threshold: float,
) -> List[Dict[str, Any]]:
    """Group detected signatures into inferred signer clusters via connected components."""
    n = len(records)
    if n == 0:
        return []
    visited = [False] * n
    groups: List[Dict[str, Any]] = []
    group_num = 0

    for i in range(n):
        if visited[i]:
            continue
        group_num += 1
        stack = [i]
        visited[i] = True
        members: List[int] = []
        while stack:
            curr = stack.pop()
            members.append(curr)
            for nxt in range(n):
                if not visited[nxt] and matrix_scores[curr][nxt] >= match_threshold:
                    visited[nxt] = True
                    stack.append(nxt)
        members.sort()
        groups.append(
            {
                "group_label": f"Signer Group {chr(64 + group_num) if group_num <= 26 else group_num}",
                "count": len(members),
                "signature_ids": [records[m].sig_id for m in members],
            }
        )
    return groups


class SignatureMatchingPipeline:
    """Stateless end-to-end signature extraction & Siamese matching pipeline (Apache-2.0 / MIT / BSD)."""

    def __init__(self):
        self.pdf_processor = PDFProcessor(default_dpi=DEFAULT_PDF_DPI)
        self.rtdetr_detector = RTDETRSignatureDetector()
        self.opencv_preprocessor = OpenCVSignaturePreprocessor()
        self.siamese_matcher = SiameseSignatureMatcher()

    def warmup(self) -> None:
        self.rtdetr_detector.ensure_loaded()
        self.siamese_matcher.ensure_loaded()

    def status(self) -> Dict[str, Any]:
        return {
            "database_required": False,
            "stateless_mode": True,
            "license_profile": "Apache-2.0 / BSD / MIT (Bank-Safe)",
            "detector_architecture": "RT-DETR (PekingU/rtdetr_r18vd)",
            "pymupdf_ready": True,
            "opencv_ready": True,
            "rtdetr_model_loaded": self.rtdetr_detector.is_loaded,
            "rtdetr_weights_present": self.rtdetr_detector.model_dir.exists(),
            "siamese_model_loaded": self.siamese_matcher.is_loaded,
            "siamese_weights_trained": self.siamese_matcher.model_path.exists(),
            "device": str(self.siamese_matcher.device),
        }

    def analyze_documents(
        self,
        files: List[Tuple[str, bytes]],
        dpi: int = DEFAULT_PDF_DPI,
        detector_conf: float = DEFAULT_DETECTOR_CONF,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
        review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
        comparison_mode: str = "all_pairs",
        allow_fallback: bool = True,
    ) -> Dict[str, Any]:
        """Process 1+ uploaded docs -> PyMuPDF -> RT-DETR -> OpenCV -> PyTorch Siamese."""
        if len(files) < 1:
            raise ValueError("Please upload at least 1 document.")
        if comparison_mode == "cross_doc_only" and len(files) < 2:
            raise ValueError(
                "Cross-document-only mode requires at least 2 documents. "
                "Use 'all_pairs' to compare multiple signatures inside a single document."
            )

        self.warmup()

        documents_summary: List[Dict[str, Any]] = []
        extracted_records: List[ExtractedSignatureRecord] = []

        for doc_idx, (filename, file_bytes) in enumerate(files):
            pages = self.pdf_processor.process_document(
                file_bytes=file_bytes, filename=filename, dpi=dpi
            )
            doc_pages_out: List[Dict[str, Any]] = []
            sig_counter_in_doc = 0

            for page in pages:
                detections, annotated_bgr = self.rtdetr_detector.detect(
                    page.image_bgr,
                    conf=detector_conf,
                    allow_fallback=allow_fallback,
                    source_type=page.source_type,
                )
                page_sigs = []

                for det in detections:
                    pre = self.opencv_preprocessor.preprocess_from_page(
                        page.image_bgr, det.bbox
                    )
                    # Reject solid filled photos/stamps/square icons or blank regions
                    ink_pct = float(pre.metrics.get("ink_density_pct", 0.0))
                    aspect = float(pre.metrics.get("aspect_ratio", 1.0))
                    if det.detection_method == "rtdetr":
                        if ink_pct > 42.0 or ink_pct < 0.8:
                            continue
                        if 0.85 <= aspect <= 1.18 and ink_pct > 20.0 and det.confidence < 0.75:
                            continue

                    sig_counter_in_doc += 1
                    sig_id = f"doc{doc_idx + 1}_p{page.page_index}_s{sig_counter_in_doc}"
                    embedding = self.siamese_matcher.encode(pre.siamese_canvas)

                    rec = ExtractedSignatureRecord(
                        sig_id=sig_id,
                        doc_index=doc_idx,
                        doc_name=filename,
                        page_index=page.page_index,
                        sig_index_in_doc=sig_counter_in_doc,
                        bbox=det.bbox,
                        detector_confidence=det.confidence,
                        detection_method=det.detection_method,
                        raw_crop_url=encode_image_data_url(pre.raw_crop_bgr, ".png", max_dim=360),
                        binary_ink_url=encode_image_data_url(pre.binary_ink, ".png", max_dim=360),
                        siamese_canvas_url=encode_image_data_url(pre.siamese_canvas, ".png"),
                        metrics=pre.metrics,
                        embedding=embedding,
                    )
                    extracted_records.append(rec)
                    page_sigs.append(rec.sig_id)

                doc_pages_out.append(
                    {
                        "page_index": page.page_index,
                        "width_px": page.width_px,
                        "height_px": page.height_px,
                        "detections_count": len(detections),
                        "signature_ids": page_sigs,
                        "annotated_preview_url": encode_image_data_url(
                            annotated_bgr, ".jpg", max_dim=1100
                        ),
                    }
                )

            documents_summary.append(
                {
                    "doc_index": doc_idx,
                    "doc_name": filename,
                    "extension": Path(filename).suffix.lower(),
                    "page_count": len(pages),
                    "signatures_found": sig_counter_in_doc,
                    "pages": doc_pages_out,
                }
            )

        # Pairwise comparison across AND within documents (stateless, zero DB)
        comparisons: List[Dict[str, Any]] = []
        n_sigs = len(extracted_records)

        for i in range(n_sigs):
            for j in range(i + 1, n_sigs):
                rec_a = extracted_records[i]
                rec_b = extracted_records[j]
                same_document = rec_a.doc_index == rec_b.doc_index

                if comparison_mode == "cross_doc_only" and same_document:
                    continue
                if comparison_mode == "reference_first":
                    if len(files) >= 2 and rec_a.doc_index != 0:
                        continue
                    if len(files) == 1 and i != 0:
                        continue

                res = self.siamese_matcher.compare_embeddings(
                    rec_a.embedding,
                    rec_b.embedding,
                    match_threshold=match_threshold,
                    review_threshold=review_threshold,
                )
                comparisons.append(
                    {
                        "pair_id": f"{rec_a.sig_id}__vs__{rec_b.sig_id}",
                        "sig_a_id": rec_a.sig_id,
                        "sig_b_id": rec_b.sig_id,
                        "doc_a_index": rec_a.doc_index,
                        "doc_a_name": rec_a.doc_name,
                        "page_a": rec_a.page_index,
                        "doc_b_index": rec_b.doc_index,
                        "doc_b_name": rec_b.doc_name,
                        "page_b": rec_b.page_index,
                        "same_document": same_document,
                        "match_score": res.match_score,
                        "cosine_similarity": res.cosine_similarity,
                        "euclidean_distance": res.euclidean_distance,
                        "verdict": res.verdict,
                    }
                )

        # Full NxN similarity matrix
        matrix_labels = [
            f"D{r.doc_index + 1}-P{r.page_index}#{r.sig_index_in_doc}"
            for r in extracted_records
        ]
        matrix_scores: List[List[float]] = []
        for i in range(n_sigs):
            row: List[float] = []
            for j in range(n_sigs):
                if i == j:
                    row.append(100.0)
                else:
                    res = self.siamese_matcher.compare_embeddings(
                        extracted_records[i].embedding,
                        extracted_records[j].embedding,
                        match_threshold=match_threshold,
                        review_threshold=review_threshold,
                    )
                    row.append(res.match_score)
            matrix_scores.append(row)

        signer_groups = _cluster_signatures(
            extracted_records, matrix_scores, match_threshold
        )

        best_pair = max(comparisons, key=lambda c: c["match_score"]) if comparisons else None
        match_count = sum(1 for c in comparisons if c["verdict"] == "MATCH")
        review_count = sum(1 for c in comparisons if c["verdict"] == "REVIEW")

        return {
            "config": {
                "dpi": dpi,
                "detector_conf": detector_conf,
                "detector_architecture": "RT-DETR (Apache-2.0)",
                "match_threshold": match_threshold,
                "review_threshold": review_threshold,
                "comparison_mode": comparison_mode,
                "database_used": False,
                "siamese_weights_trained": self.siamese_matcher.weights_trained,
            },
            "summary": {
                "total_documents": len(files),
                "total_signatures_detected": n_sigs,
                "total_pairs_evaluated": len(comparisons),
                "matches_found": match_count,
                "reviews_needed": review_count,
                "estimated_unique_signers": len(signer_groups),
                "highest_score": best_pair["match_score"] if best_pair else None,
                "best_pair": best_pair,
            },
            "signer_groups": signer_groups,
            "documents": documents_summary,
            "signatures": [r.to_public_dict() for r in extracted_records],
            "comparisons": sorted(
                comparisons, key=lambda c: c["match_score"], reverse=True
            ),
            "similarity_matrix": {
                "labels": matrix_labels,
                "scores": matrix_scores,
            },
        }
