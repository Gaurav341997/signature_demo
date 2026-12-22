"""Generate realistic signed PDF demo documents for testing PyMuPDF + YOLO + OpenCV + Siamese."""

from pathlib import Path
import sys
from typing import List, Tuple

import cv2
import numpy as np
import pymupdf  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import DEMO_DIR


def _catmull_rom(pts: np.ndarray, samples: int = 16) -> np.ndarray:
    if len(pts) < 4:
        return pts
    padded = np.vstack([pts[0], pts, pts[-1]])
    out = []
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        for t in np.linspace(0, 1, samples, endpoint=False):
            t2, t3 = t * t, t * t * t
            pt = 0.5 * (
                2 * p1
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
            )
            out.append(pt)
    out.append(pts[-1])
    return np.array(out, dtype=np.float32)


def _render_signature_png(
    strokes: List[List[Tuple[float, float]]],
    ink_bgr: Tuple[int, int, int],
    jitter_seed: int,
    width: int = 520,
    height: int = 180,
    thickness: int = 4,
    underline: bool = True,
) -> bytes:
    rng = np.random.default_rng(jitter_seed)
    canvas = np.full((height, width, 4), (255, 255, 255, 0), dtype=np.uint8)

    for stroke in strokes:
        arr = np.array(stroke, dtype=np.float32)
        arr += rng.normal(0, 0.008, size=arr.shape)
        px = 25 + arr[:, 0] * (width - 50)
        py = 18 + arr[:, 1] * (height - 36)
        dense = _catmull_rom(np.stack([px, py], axis=1), samples=14)
        for i in range(len(dense) - 1):
            p1 = (int(round(dense[i, 0])), int(round(dense[i, 1])))
            p2 = (int(round(dense[i + 1, 0])), int(round(dense[i + 1, 1])))
            cv2.line(
                canvas,
                p1,
                p2,
                (ink_bgr[0], ink_bgr[1], ink_bgr[2], 255),
                thickness,
                cv2.LINE_AA,
            )

    if underline:
        y_u = int(height * 0.84)
        cv2.line(
            canvas,
            (int(width * 0.08), y_u),
            (int(width * 0.90), y_u - 4),
            (ink_bgr[0], ink_bgr[1], ink_bgr[2], 255),
            max(2, thickness - 1),
            cv2.LINE_AA,
        )

    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("Failed to encode demo signature image.")
    return buf.tobytes()


ALICE_STROKES = [
    [(0.04, 0.82), (0.11, 0.14), (0.18, 0.82), (0.12, 0.50), (0.22, 0.44), (0.29, 0.72), (0.33, 0.30), (0.38, 0.74)],
    [(0.43, 0.62), (0.48, 0.32), (0.54, 0.68), (0.60, 0.18), (0.63, 0.80), (0.70, 0.48), (0.78, 0.64), (0.88, 0.42)],
]

BOB_STROKES = [
    [(0.08, 0.18), (0.14, 0.86), (0.18, 0.14), (0.34, 0.30), (0.18, 0.48), (0.36, 0.72), (0.14, 0.86)],
    [(0.42, 0.72), (0.48, 0.28), (0.56, 0.76), (0.50, 0.50), (0.64, 0.30), (0.72, 0.74), (0.66, 0.24), (0.82, 0.58), (0.90, 0.36)],
    [(0.44, 0.20), (0.62, 0.16), (0.84, 0.24)],
]


def _create_pdf_document(
    out_path: Path,
    title: str,
    subtitle: str,
    body_lines: List[str],
    signer_name: str,
    signer_role: str,
    date_str: str,
    sig_png: bytes,
    sig_rect: pymupdf.Rect,
) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)  # A4 in points

    # Header bar
    page.draw_rect(pymupdf.Rect(42, 42, 553, 98), color=(0.15, 0.24, 0.42), fill=(0.95, 0.97, 1.0), width=1.2)
    page.insert_text((58, 68), title, fontsize=16, fontname="helv", color=(0.10, 0.16, 0.30))
    page.insert_text((58, 86), subtitle, fontsize=10, fontname="helv", color=(0.35, 0.42, 0.54))

    # Body text
    y = 140
    for line in body_lines:
        page.insert_text((54, y), line, fontsize=11, fontname="helv", color=(0.18, 0.20, 0.25))
        y += 22

    # Signature box area with clean whitespace around signature
    box_top = sig_rect.y0 - 32
    page.draw_rect(
        pymupdf.Rect(54, box_top, 540, sig_rect.y1 + 58),
        color=(0.82, 0.85, 0.90),
        width=0.7,
    )
    page.insert_text((68, box_top + 18), "Authorized Signature:", fontsize=10, fontname="helv", color=(0.35, 0.40, 0.48))

    # Subtle baseline below the signature
    base_y = sig_rect.y1 + 4
    page.draw_line(pymupdf.Point(85, base_y), pymupdf.Point(360, base_y), color=(0.75, 0.78, 0.84), width=0.5)
    page.insert_image(sig_rect, stream=sig_png, overlay=True)

    page.insert_text((68, sig_rect.y1 + 24), f"Name: {signer_name}   |   Role: {signer_role}", fontsize=10, fontname="helv", color=(0.18, 0.20, 0.25))
    page.insert_text((68, sig_rect.y1 + 40), f"Signed Date: {date_str}", fontsize=9.5, fontname="helv", color=(0.40, 0.45, 0.52))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    doc.close()


def ensure_demo_docs() -> List[Path]:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            DEMO_DIR / "demo_contract_alice_1.pdf",
            "SERVICE AGREEMENT - DOCUMENT A",
            "Reference Contract ID: MSA-2026-0841",
            [
                "1. Scope of Services: The Service Provider agrees to deliver software engineering",
                "   and document verification milestones as detailed in Schedule A.",
                "2. Confidentiality: Both parties shall maintain strict confidentiality of all",
                "   proprietary materials exchanged during the term of this agreement.",
                "3. Authorization: Execution below confirms acceptance of all terms.",
            ],
            "Alice Mercer",
            "VP of Operations",
            "2026-12-18",
            _render_signature_png(ALICE_STROKES, (145, 48, 22), jitter_seed=101, thickness=4, underline=True),
            pymupdf.Rect(96, 540, 336, 622),
        ),
        (
            DEMO_DIR / "demo_authorization_alice_2.pdf",
            "PAYMENT AUTHORIZATION - DOCUMENT B",
            "Voucher Reference: PAY-2026-3910",
            [
                "Please release the milestone disbursement pursuant to Master Agreement MSA-2026-0841.",
                "Account verification has been completed in accordance with internal treasury policy.",
                "Amount Approved: USD 42,500.00",
                "Clearing Method: Electronic Wire Transfer",
                "Signatory Verification: Compare against submitted contract document.",
            ],
            "Alice Mercer",
            "VP of Operations",
            "2026-12-21",
            _render_signature_png(ALICE_STROKES, (28, 30, 38), jitter_seed=205, thickness=4, underline=True),
            pymupdf.Rect(104, 595, 344, 677),
        ),
        (
            DEMO_DIR / "demo_endorsement_bob_3.pdf",
            "VENDOR ENDORSEMENT FORM - DOCUMENT C",
            "Vendor Registration ID: VND-2026-774",
            [
                "The undersigned certifies that all compliance disclosures attached hereto are",
                "accurate and complete as of the execution date listed below.",
                "Entity: Northbridge Logistics Ltd.",
                "Jurisdiction: Delaware, USA",
                "Authorized Representative Sign-off Required Below:",
            ],
            "Robert Vance",
            "Managing Director",
            "2026-12-21",
            _render_signature_png(BOB_STROKES, (160, 55, 25), jitter_seed=309, width=400, height=200, thickness=5, underline=False),
            pymupdf.Rect(102, 555, 292, 645),
        ),
    ]

    paths: List[Path] = []
    for args in specs:
        out_path = args[0]
        _create_pdf_document(*args)
        paths.append(out_path)

    multi_path = DEMO_DIR / "demo_multi_sig_3_sigs.pdf"
    _create_multi_sig_pdf(multi_path)
    return paths


def _create_multi_sig_pdf(out_path: Path) -> None:
    """Create a single PDF page containing 3 signatures: 2 by Alice and 1 by Bob."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    page.draw_rect(
        pymupdf.Rect(42, 40, 553, 96),
        color=(0.15, 0.24, 0.42),
        fill=(0.95, 0.97, 1.0),
        width=1.2,
    )
    page.insert_text(
        (58, 66),
        "MULTI-PARTY SIGN-OFF SHEET (3 SIGNATURES)",
        fontsize=15,
        fontname="helv",
        color=(0.10, 0.16, 0.30),
    )
    page.insert_text(
        (58, 84),
        "Single-Document Intra-Comparison Demo: 2 Matching (Alice) + 1 Different (Bob)",
        fontsize=9.5,
        fontname="helv",
        color=(0.35, 0.42, 0.54),
    )

    slots = [
        (
            "Signatory #1 — Initial Approval",
            "Alice Mercer (VP Operations)",
            pymupdf.Rect(92, 165, 332, 245),
            _render_signature_png(ALICE_STROKES, (145, 48, 22), jitter_seed=401, thickness=4, underline=True),
        ),
        (
            "Signatory #2 — Final Countersignature",
            "Alice Mercer (VP Operations)",
            pymupdf.Rect(92, 395, 332, 475),
            _render_signature_png(ALICE_STROKES, (28, 30, 38), jitter_seed=505, thickness=4, underline=True),
        ),
        (
            "Signatory #3 — External Witness",
            "Robert Vance (Managing Director)",
            pymupdf.Rect(92, 625, 282, 715),
            _render_signature_png(BOB_STROKES, (160, 55, 25), jitter_seed=609, width=400, height=200, thickness=5, underline=False),
        ),
    ]

    for title, signer, rect, png_bytes in slots:
        box_top = rect.y0 - 30
        page.draw_rect(
            pymupdf.Rect(54, box_top, 540, rect.y1 + 36),
            color=(0.82, 0.85, 0.90),
            width=0.7,
        )
        page.insert_text((68, box_top + 18), title, fontsize=10, fontname="helv", color=(0.30, 0.36, 0.45))
        base_y = rect.y1 + 4
        page.draw_line(pymupdf.Point(85, base_y), pymupdf.Point(360, base_y), color=(0.75, 0.78, 0.84), width=0.5)
        page.insert_image(rect, stream=png_bytes, overlay=True)
        page.insert_text((68, rect.y1 + 22), f"Signed by: {signer}", fontsize=9.5, fontname="helv", color=(0.25, 0.28, 0.34))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    doc.close()


def get_multi_sig_demo_path() -> Path:
    ensure_demo_docs()
    return DEMO_DIR / "demo_multi_sig_3_sigs.pdf"


if __name__ == "__main__":
    created = ensure_demo_docs()
    for p in created:
        print("Generated:", p)

