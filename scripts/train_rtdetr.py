"""Fine-tune Apache-2.0 RT-DETR (PekingU/rtdetr_r18vd) for handwritten signature detection.

Generates diverse document pages (contracts, invoices, multi-signature forms, shaded scans,
and cropped signature screenshots) with typed text, tables, signature lines, and geometric
logo/stamp distractors, then fine-tunes RTDetrForObjectDetection and saves the Apache-2.0
checkpoint to models/rtdetr_signature/.
"""

from pathlib import Path
import random
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import RTDETR_BASE_MODEL, RTDETR_MODEL_DIR
from scripts.train_siamese import (
    ScriptNamePrototype,
    SignerPrototype,
    _available_script_fonts,
    _render_non_signature_logo,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _trim_white_margin(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = gray < 235
    pts = cv2.findNonZero(mask.astype(np.uint8))
    if pts is None:
        return bgr
    x, y, w, h = cv2.boundingRect(pts)
    pad = 6
    return bgr[
        max(0, y - pad) : min(bgr.shape[0], y + h + pad),
        max(0, x - pad) : min(bgr.shape[1], x + w + pad),
    ]


def generate_synthetic_document(
    rng: np.random.Generator, font_paths: List[Path], canvas_w: int = 760, canvas_h: int = 980
) -> Tuple[Image.Image, List[List[float]]]:
    """Generate a synthetic document page or cropped snippet with COCO [x, y, w, h] signature boxes."""
    is_snippet = bool(rng.random() < 0.25)
    if is_snippet:
        cw = int(rng.integers(480, 760))
        ch = int(rng.integers(280, 520))
    else:
        cw, ch = canvas_w, canvas_h

    bg_val = int(rng.integers(228, 255))
    page = np.full((ch, cw, 3), bg_val, dtype=np.uint8)

    if not is_snippet:
        # Header banner
        if rng.random() < 0.7:
            cv2.rectangle(page, (35, 35), (cw - 35, 95), (235, 240, 248), -1)
            cv2.rectangle(page, (35, 35), (cw - 35, 95), (90, 105, 130), 1)
            cv2.putText(page, "AGREEMENT & AUTHORIZATION RECORD", (52, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (35, 45, 65), 2, cv2.LINE_AA)

        # Fake printed text paragraphs
        n_lines = int(rng.integers(6, 15))
        y_txt = 135
        for _ in range(n_lines):
            line_w = int(rng.integers(int(cw * 0.45), int(cw * 0.86)))
            cv2.putText(
                page,
                "Whereas the undersigned party hereby executes and affirms all provisions herein.",
                (48, y_txt),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (55, 60, 70),
                1,
                cv2.LINE_AA,
            )
            cv2.line(page, (48, y_txt + 6), (48 + line_w // 4, y_txt + 6), (210, 214, 220), 1)
            y_txt += int(rng.integers(24, 34))
            if y_txt > ch - 260:
                break

        # Optional non-signature distractor logo/stamp (NOT annotated as signature)
        if rng.random() < 0.45:
            logo = _render_non_signature_logo(rng)
            lh, lw = logo.shape[:2]
            scale = float(rng.uniform(0.45, 0.75))
            nw, nh = max(40, int(lw * scale)), max(40, int(lh * scale))
            logo_rs = cv2.resize(logo, (nw, nh), interpolation=cv2.INTER_AREA)
            lx = int(rng.integers(45, max(46, cw - nw - 45)))
            ly = int(rng.integers(40, max(41, ch // 3)))
            page[ly : ly + nh, lx : lx + nw] = logo_rs

    # Place 1 to 3 signatures
    num_sigs = int(rng.integers(1, 3 if is_snippet else 4))
    coco_boxes: List[List[float]] = []

    slot_h = (ch - 80) // num_sigs if is_snippet else max(160, (ch - 360) // max(1, num_sigs))
    start_y = 35 if is_snippet else max(280, ch - num_sigs * slot_h - 40)

    for s_i in range(num_sigs):
        use_font = bool(font_paths) and (rng.random() < 0.50)
        proto = ScriptNamePrototype(rng, font_paths) if use_font else SignerPrototype(rng)
        sig_raw = _trim_white_margin(proto.render(rng, forge_perturb=0.0))

        sh, sw = sig_raw.shape[:2]
        target_w = int(rng.uniform(170, min(320, cw - 90)))
        scale = target_w / max(1, sw)
        nw = max(60, int(round(sw * scale)))
        nh = max(30, int(round(sh * scale)))
        if nh > slot_h - 36:
            scale2 = (slot_h - 36) / max(1, nh)
            nw = max(50, int(round(nw * scale2)))
            nh = max(25, int(round(nh * scale2)))

        sig_rs = cv2.resize(sig_raw, (nw, nh), interpolation=cv2.INTER_AREA)
        row_y0 = start_y + s_i * slot_h
        max_x = max(25, cw - nw - 25)
        px = int(rng.integers(24, max_x + 1))
        max_y = max(row_y0 + 10, min(ch - nh - 25, row_y0 + slot_h - nh - 12))
        py = int(rng.integers(row_y0 + 5, max_y + 1))

        # Optional box & baseline behind signature
        if not is_snippet and rng.random() < 0.65:
            cv2.rectangle(page, (max(10, px - 18), max(10, py - 24)), (min(cw - 10, px + nw + 40), min(ch - 10, py + nh + 28)), (195, 200, 210), 1)
            cv2.putText(page, "Signature:", (max(14, px - 10), max(20, py - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (85, 92, 105), 1, cv2.LINE_AA)
        if rng.random() < 0.55:
            cv2.line(page, (px, py + nh + 2), (px + nw + 15, py + nh + 2), (130, 135, 145), 1)

        # Blend signature ink cleanly onto page
        roi = page[py : py + nh, px : px + nw]
        page[py : py + nh, px : px + nw] = np.minimum(roi, sig_rs)

        coco_boxes.append([float(px), float(py), float(nw), float(nh)])

    # Mild scanner noise
    noise = rng.normal(0, float(rng.uniform(1.0, 3.5)), size=page.shape)
    page = np.clip(page.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(page, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb), coco_boxes


class SyntheticSignatureDetectionDataset(Dataset):
    def __init__(self, num_docs: int, seed: int):
        rng = np.random.default_rng(seed)
        font_paths = _available_script_fonts()
        self.samples: List[Tuple[Image.Image, Dict]] = []
        for idx in range(num_docs):
            img, boxes = generate_synthetic_document(rng, font_paths)
            anns = [
                {
                    "bbox": b,
                    "category_id": 0,
                    "area": float(b[2] * b[3]),
                    "iscrowd": 0,
                }
                for b in boxes
            ]
            self.samples.append((img, {"image_id": idx, "annotations": anns}))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Image.Image, Dict]:
        return self.samples[idx]


def train_rtdetr(epochs: int = 5, batch_size: int = 4) -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Fine-tuning Apache-2.0 RT-DETR ({RTDETR_BASE_MODEL}) on {device}...", flush=True)

    processor = RTDetrImageProcessor.from_pretrained(
        RTDETR_BASE_MODEL, size={"height": 480, "width": 480}
    )
    model = RTDetrForObjectDetection.from_pretrained(
        RTDETR_BASE_MODEL,
        num_labels=1,
        id2label={0: "signature"},
        label2id={"signature": 0},
        ignore_mismatched_sizes=True,
    ).to(device)

    # Freeze ResNet-18 backbone for fast CPU convergence; train encoder, decoder, and heads
    for p in model.model.backbone.parameters():
        p.requires_grad = False

    train_ds = SyntheticSignatureDetectionDataset(num_docs=48, seed=42)
    val_ds = SyntheticSignatureDetectionDataset(num_docs=16, seed=999)
    print(f"Generated {len(train_ds)} train docs, {len(val_ds)} val docs", flush=True)

    def collate_fn(batch):
        images = [item[0] for item in batch]
        targets = [item[1] for item in batch]
        return processor(images=images, annotations=targets, return_tensors="pt")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=3.5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    RTDETR_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        model.model.backbone.eval()
        train_loss = 0.0
        for b_idx, batch in enumerate(train_loader, start=1):
            pixel_values = batch["pixel_values"].to(device)
            labels = [{k: v.to(device) for k, v in t.items()} for t in batch["labels"]]
            optimizer.zero_grad()
            out = model(pixel_values=pixel_values, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            step_loss = float(out.loss.detach().item())
            train_loss += step_loss * pixel_values.size(0)
            if b_idx % 4 == 0 or b_idx == len(train_loader):
                print(f"  Epoch {epoch}/{epochs} batch {b_idx}/{len(train_loader)} loss={step_loss:.3f}", flush=True)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.inference_mode():
            for batch in val_loader:
                pixel_values = batch["pixel_values"].to(device)
                labels = [{k: v.to(device) for k, v in t.items()} for t in batch["labels"]]
                out = model(pixel_values=pixel_values, labels=labels)
                val_loss += float(out.loss.detach().item()) * pixel_values.size(0)

        avg_tr = train_loss / len(train_ds)
        avg_va = val_loss / len(val_ds)
        print(f"Epoch {epoch:02d}/{epochs} | train_loss={avg_tr:.3f} | val_loss={avg_va:.3f}", flush=True)

        if avg_va <= best_val_loss:
            best_val_loss = avg_va
            model.save_pretrained(RTDETR_MODEL_DIR)
            processor.save_pretrained(RTDETR_MODEL_DIR)

    print(f"Saved Apache-2.0 RT-DETR weights to {RTDETR_MODEL_DIR} (best val_loss={best_val_loss:.3f})", flush=True)


if __name__ == "__main__":
    train_rtdetr()

