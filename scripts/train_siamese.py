"""Train and calibrate the PyTorch SiameseSignatureNet on realistic handwritten & cursive signatures.

Combines:
1. Cursive/handwriting-font signatures (with underlines, flourishes, slant, elastic jitter,
   and clean-white vs. noisy-gray scanned paper domain variations)
2. Freehand Catmull-Rom spline signatures
3. Non-signature geometric logos/icons/seals as hard negative pairs
Precomputes frozen ResNet-18 spatial features once, then trains the spatial adapter,
dual-pool projection head, and similarity calibration parameters.
"""

from pathlib import Path
import random
import sys
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import MODELS_DIR, SIAMESE_MODEL_PATH
from app.services.opencv_preprocessor import OpenCVSignaturePreprocessor
from app.services.siamese_network import SiameseSignatureMatcher, SiameseSignatureNet

WINDOWS_FONTS_DIR = Path("C:/Windows/Fonts")
SCRIPT_FONT_NAMES = [
    "BRUSHSCI.TTF",
    "FRSCRIPT.TTF",
    "SCRIPTBL.TTF",
    "Inkfree.ttf",
    "segoesc.ttf",
    "segoescb.ttf",
    "segoepr.ttf",
    "segoeprb.ttf",
    "Gabriola.ttf",
]

SYLLABLES = [
    "al", "an", "ar", "av", "ba", "ch", "da", "de", "el", "en", "er",
    "ga", "gu", "ha", "in", "ja", "ka", "ke", "ku", "la", "li", "ma",
    "me", "mi", "na", "ni", "pa", "pr", "ra", "ri", "ro", "sa", "sh",
    "si", "so", "ta", "ti", "va", "ve", "vi", "ya",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _available_script_fonts() -> List[Path]:
    found = [WINDOWS_FONTS_DIR / name for name in SCRIPT_FONT_NAMES if (WINDOWS_FONTS_DIR / name).exists()]
    return found


def _random_name(rng: np.random.Generator) -> str:
    first_len = int(rng.integers(2, 4))
    first = "".join(rng.choice(SYLLABLES, size=first_len)).capitalize()
    if rng.random() < 0.45:
        initial = chr(int(rng.integers(65, 91)))
        return f"{initial}. {first}"
    if rng.random() < 0.35:
        last = "".join(rng.choice(SYLLABLES, size=2)).capitalize()
        return f"{first} {last}"
    return first


class ScriptNamePrototype:
    """Generates realistic cursive/handwritten name signatures using script fonts + distortions."""

    def __init__(self, rng: np.random.Generator, font_paths: List[Path]):
        self.text = _random_name(rng)
        self.font_path = str(font_paths[int(rng.integers(0, len(font_paths)))])
        self.font_size = int(rng.integers(58, 92))
        self.has_underline = bool(rng.random() < 0.45)
        self.underline_thick = int(rng.integers(2, 6))
        self.slant = float(rng.uniform(-0.22, 0.22))
        self.ink_color = (
            (int(rng.integers(15, 55)), int(rng.integers(15, 55)), int(rng.integers(110, 195)))
            if rng.random() < 0.50
            else (int(rng.integers(15, 45)), int(rng.integers(15, 45)), int(rng.integers(15, 45)))
        )

    def render(self, rng: np.random.Generator, forge_perturb: float = 0.0) -> np.ndarray:
        text = self.text
        font_path = self.font_path
        if forge_perturb > 0 and rng.random() < 0.5:
            # Slightly altered spelling or different handwriting style for hard negatives
            text = text[:-1] + chr(int(rng.integers(97, 123)))

        font = ImageFont.truetype(font_path, int(self.font_size * rng.uniform(0.92, 1.08)))
        dummy = Image.new("RGB", (800, 300), (255, 255, 255))
        draw = ImageDraw.Draw(dummy)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = max(40, bbox[2] - bbox[0])
        th = max(25, bbox[3] - bbox[1])

        pad = 36
        cw, ch = tw + 2 * pad, th + 2 * pad + 20
        bg_val = int(rng.integers(175, 253)) if rng.random() < 0.45 else int(rng.integers(242, 255))
        bg_rgb = (
            max(0, bg_val - int(rng.integers(0, 8))),
            max(0, bg_val - int(rng.integers(0, 5))),
            bg_val,
        )
        pil_img = Image.new("RGB", (cw, ch), bg_rgb)
        draw = ImageDraw.Draw(pil_img)
        ink_rgb = (self.ink_color[2], self.ink_color[1], self.ink_color[0])
        draw.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=ink_rgb)

        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        if self.has_underline and (forge_perturb == 0.0 or rng.random() < 0.4):
            y_u = int(pad + th + rng.integers(3, 12))
            x1 = int(pad * 0.7)
            x2 = int(cw - pad * 0.7)
            cv2.line(img, (x1, y_u), (x2, y_u + int(rng.integers(-3, 4))), self.ink_color, self.underline_thick, cv2.LINE_AA)

        # Apply natural slant + slight rotation + mild scale jitter
        slant = self.slant + float(rng.normal(0, 0.03 if forge_perturb == 0 else 0.16))
        angle = float(rng.uniform(-4.5, 4.5))
        M = cv2.getRotationMatrix2D((cw / 2, ch / 2), angle, 1.0)
        M[0, 1] += slant * 0.25
        img = cv2.warpAffine(img, M, (cw, ch), borderMode=cv2.BORDER_CONSTANT, borderValue=(bg_rgb[2], bg_rgb[1], bg_rgb[0]))

        # Random stroke thickness jitter (dilate/erode ink slightly)
        if rng.random() < 0.35:
            k = np.ones((2, 2), np.uint8)
            img = cv2.erode(img, k, iterations=1)

        noise = rng.normal(0, float(rng.uniform(1.5, 6.0)), size=img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


class SignerPrototype:
    """Parametric freehand cursive signature generator."""

    def __init__(self, rng: np.random.Generator):
        self.num_strokes = int(rng.integers(1, 5))
        self.slant = float(rng.uniform(-0.35, 0.35))
        self.aspect_w = float(rng.uniform(180, 380))
        self.aspect_h = float(rng.uniform(75, 160))
        self.base_thickness = float(rng.uniform(2.0, 4.8))
        self.has_underline = bool(rng.random() < 0.35)
        self.has_doc_baseline = bool(rng.random() < 0.35)
        self.ink_color = (
            (int(rng.integers(15, 55)), int(rng.integers(15, 55)), int(rng.integers(110, 190)))
            if rng.random() < 0.55
            else (int(rng.integers(15, 50)), int(rng.integers(15, 50)), int(rng.integers(15, 50)))
        )

        self.strokes: List[np.ndarray] = []
        cursor_x = float(rng.uniform(0.03, 0.12))
        for s_idx in range(self.num_strokes):
            n_pts = int(rng.integers(5, 14))
            span = float(rng.uniform(0.18, 0.52))
            xs = np.linspace(cursor_x, min(0.96, cursor_x + span), n_pts)
            for k in range(1, n_pts - 1):
                if rng.random() < 0.40:
                    xs[k] -= float(rng.uniform(0.03, 0.10))
            ys = rng.uniform(0.12, 0.88, size=n_pts)
            if s_idx == 0:
                ys[0] = float(rng.uniform(0.05, 0.25))
                ys[1] = float(rng.uniform(0.75, 0.95))
            self.strokes.append(np.stack([xs, ys], axis=1))
            cursor_x = float(np.clip(xs[-1] + rng.uniform(-0.05, 0.08), 0.08, 0.78))

    def render(self, rng: np.random.Generator, forge_perturb: float = 0.0) -> np.ndarray:
        w = int(self.aspect_w * rng.uniform(0.93, 1.07))
        h = int(self.aspect_h * rng.uniform(0.93, 1.07))
        pad = 28
        cw, ch = w + 2 * pad, h + 2 * pad

        bg_val = int(rng.integers(180, 253)) if rng.random() < 0.40 else int(rng.integers(240, 254))
        img = np.full((ch, cw, 3), bg_val, dtype=np.uint8)

        if self.has_doc_baseline:
            by = int(pad + h * 0.86)
            cv2.line(img, (pad // 2, by), (cw - pad // 2, by), (120, 125, 135), 1, cv2.LINE_AA)

        jitter = 0.020 if forge_perturb == 0.0 else forge_perturb
        slant = self.slant + float(rng.normal(0, 0.03 if forge_perturb == 0 else 0.20))
        thickness = max(1, int(round(self.base_thickness + rng.uniform(-0.5, 0.7))))

        for pts in self.strokes:
            p = pts.copy()
            p += rng.normal(0, jitter, size=p.shape)
            px = pad + p[:, 0] * w + (0.5 - p[:, 1]) * slant * h
            py = pad + p[:, 1] * h
            dense = self._catmull_rom_spline(px, py, samples_per_seg=12)
            for i in range(len(dense) - 1):
                pt1 = (int(round(dense[i, 0])), int(round(dense[i, 1])))
                pt2 = (int(round(dense[i + 1, 0])), int(round(dense[i + 1, 1])))
                cv2.line(img, pt1, pt2, self.ink_color, thickness, cv2.LINE_AA)

        if self.has_underline and (forge_perturb == 0.0 or rng.random() < 0.4):
            y_line = int(pad + h * rng.uniform(0.84, 0.94))
            x1 = int(pad + w * rng.uniform(0.06, 0.20))
            x2 = int(pad + w * rng.uniform(0.72, 0.95))
            cv2.line(
                img,
                (x1, y_line),
                (x2, y_line + int(rng.integers(-4, 5))),
                self.ink_color,
                max(1, thickness - 1),
                cv2.LINE_AA,
            )

        angle = float(rng.uniform(-4.5, 4.5))
        M = cv2.getRotationMatrix2D((cw / 2, ch / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (cw, ch), borderMode=cv2.BORDER_CONSTANT, borderValue=(bg_val, bg_val, bg_val))
        noise = rng.normal(0, float(rng.uniform(2.0, 5.5)), size=img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    @staticmethod
    def _catmull_rom_spline(xs: np.ndarray, ys: np.ndarray, samples_per_seg: int = 12) -> np.ndarray:
        pts = np.stack([xs, ys], axis=1)
        if len(pts) < 4:
            return pts
        padded = np.vstack([pts[0], pts, pts[-1]])
        curve = []
        for i in range(1, len(padded) - 2):
            p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
            for t in np.linspace(0, 1, samples_per_seg, endpoint=False):
                t2 = t * t
                t3 = t2 * t
                pt = 0.5 * (
                    (2 * p1)
                    + (-p0 + p2) * t
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
                )
                curve.append(pt)
        curve.append(pts[-1])
        return np.array(curve, dtype=np.float32)


def _render_non_signature_logo(rng: np.random.Generator) -> np.ndarray:
    """Render geometric icons, emblems, scales, stamps, and frames as hard negatives."""
    w, h = int(rng.integers(140, 240)), int(rng.integers(120, 220))
    bg = int(rng.integers(170, 250))
    img = np.full((h, w, 3), bg, dtype=np.uint8)
    col = (int(rng.integers(15, 50)), int(rng.integers(15, 50)), int(rng.integers(15, 50)))
    kind = int(rng.integers(0, 4))
    cx, cy = w // 2, h // 2

    if kind == 0:
        # Scales / balance icon
        cv2.line(img, (cx, 20), (cx, h - 25), col, 5)
        cv2.line(img, (cx - 45, h - 25), (cx + 45, h - 25), col, 6)
        cv2.line(img, (30, 45), (w - 30, 45), col, 4)
        for sx in (36, w - 36):
            cv2.line(img, (sx, 45), (sx - 20, 95), col, 2)
            cv2.line(img, (sx, 45), (sx + 20, 95), col, 2)
            cv2.ellipse(img, (sx, 95), (22, 10), 0, 0, 180, col, -1)
    elif kind == 1:
        # Stamp / seal circles
        cv2.circle(img, (cx, cy), min(w, h) // 3, col, 4)
        cv2.circle(img, (cx, cy), min(w, h) // 5, col, 2)
        cv2.line(img, (20, cy), (w - 20, cy), col, 3)
    elif kind == 2:
        # Geometric emblem / shield
        pts = np.array([[cx, 20], [w - 30, 45], [w - 40, h - 35], [cx, h - 18], [40, h - 35], [30, 45]])
        cv2.polylines(img, [pts], True, col, 4)
        cv2.rectangle(img, (cx - 20, cy - 20), (cx + 20, cy + 20), col, -1)
    else:
        # Boxed grid / barcode-like graphic
        for x in range(25, w - 25, 14):
            cv2.line(img, (x, 25), (x, h - 25), col, int(rng.integers(2, 6)))
        cv2.line(img, (20, h - 25), (w - 20, h - 25), col, 5)

    return img


@torch.inference_mode()
def build_cached_pair_tensors(
    stem: nn.Module,
    num_signers: int,
    samples_per_signer: int,
    num_pairs: int,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    preprocessor = OpenCVSignaturePreprocessor()
    font_paths = _available_script_fonts()

    all_images: List[torch.Tensor] = []
    signer_slices: List[Tuple[int, int]] = []
    forgery_indices: List[List[int]] = []
    logo_indices: List[int] = []

    for s_idx in range(num_signers):
        use_font = bool(font_paths) and (s_idx % 2 == 0)
        proto = ScriptNamePrototype(rng, font_paths) if use_font else SignerPrototype(rng)

        start = len(all_images)
        for _ in range(samples_per_signer):
            pre = preprocessor.preprocess_crop(proto.render(rng, forge_perturb=0.0))
            all_images.append(SiameseSignatureMatcher.canvas_to_tensor(pre.siamese_canvas).squeeze(0))
        end = len(all_images)
        signer_slices.append((start, end))

        f_idxs = []
        for _ in range(2):
            pre_f = preprocessor.preprocess_crop(proto.render(rng, forge_perturb=0.16))
            f_idxs.append(len(all_images))
            all_images.append(
                SiameseSignatureMatcher.canvas_to_tensor(pre_f.siamese_canvas).squeeze(0)
            )
        forgery_indices.append(f_idxs)

    for _ in range(36):
        pre_logo = preprocessor.preprocess_crop(_render_non_signature_logo(rng))
        logo_indices.append(len(all_images))
        all_images.append(
            SiameseSignatureMatcher.canvas_to_tensor(pre_logo.siamese_canvas).squeeze(0)
        )

    img_batch = torch.stack(all_images, dim=0)
    feats_list = []
    for i in range(0, len(img_batch), 64):
        chunk = img_batch[i : i + 64].to(device)
        feats_list.append(stem(chunk).cpu())
    cached_feats = torch.cat(feats_list, dim=0)

    idx1_list, idx2_list, labels = [], [], []
    for p_idx in range(num_pairs):
        s1 = int(rng.integers(0, num_signers))
        s1_start, s1_end = signer_slices[s1]
        if p_idx % 2 == 0:
            a, b = rng.choice(range(s1_start, s1_end), size=2, replace=False)
            idx1_list.append(int(a))
            idx2_list.append(int(b))
            labels.append(1.0)
        else:
            a = int(rng.integers(s1_start, s1_end))
            r_choice = rng.random()
            if r_choice < 0.20:
                b = int(rng.choice(forgery_indices[s1]))
            elif r_choice < 0.35:
                b = int(rng.choice(logo_indices))
            else:
                s2 = (s1 + int(rng.integers(1, num_signers))) % num_signers
                s2_start, s2_end = signer_slices[s2]
                b = int(rng.integers(s2_start, s2_end))
            idx1_list.append(a)
            idx2_list.append(b)
            labels.append(0.0)

    return cached_feats[idx1_list], cached_feats[idx2_list], torch.tensor(labels, dtype=torch.float32)


def train_model(epochs: int = 6, batch_size: int = 64) -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training SiameseSignatureNet on {device}...", flush=True)

    model = SiameseSignatureNet(embedding_dim=128, pretrained_backbone=True).to(device)
    stem = model.encoder.stem.eval()
    for p in stem.parameters():
        p.requires_grad = False

    print("Generating & caching ResNet-18 spatial features...", flush=True)
    tr_f1, tr_f2, tr_y = build_cached_pair_tensors(
        stem, num_signers=150, samples_per_signer=5, num_pairs=1800, seed=42, device=device
    )
    va_f1, va_f2, va_y = build_cached_pair_tensors(
        stem, num_signers=50, samples_per_signer=4, num_pairs=500, seed=999, device=device
    )
    print(f"Cached features ready: train={len(tr_y)} pairs, val={len(va_y)} pairs", flush=True)

    train_loader = DataLoader(TensorDataset(tr_f1, tr_f2, tr_y), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(va_f1, va_f2, va_y), batch_size=batch_size, shuffle=False)

    trainable_params = (
        list(model.encoder.adapter.parameters())
        + list(model.encoder.projection.parameters())
        + [model.logit_scale, model.logit_bias]
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=8e-4, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    bce_loss_fn = nn.BCEWithLogitsLoss()
    cos_loss_fn = nn.CosineEmbeddingLoss(margin=0.05)

    best_score = -1.0
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    def encode_from_cached(f: torch.Tensor) -> torch.Tensor:
        h = model.encoder.adapter(f)
        avg_f = model.encoder.avg_pool(h).flatten(1)
        max_f = model.encoder.max_pool(h).flatten(1)
        emb = model.encoder.projection(torch.cat([avg_f, max_f], dim=1))
        return F.normalize(emb, p=2, dim=1)

    for epoch in range(1, epochs + 1):
        model.train()
        stem.eval()
        total_loss = 0.0
        for f1, f2, y in train_loader:
            f1, f2, y = f1.to(device), f2.to(device), y.to(device)
            optimizer.zero_grad()
            e1 = encode_from_cached(f1)
            e2 = encode_from_cached(f2)
            cos_sim = torch.sum(e1 * e2, dim=1)
            logits = model.logit_scale * cos_sim + model.logit_bias

            bce = bce_loss_fn(logits, y)
            y_cos = torch.where(y > 0.5, 1.0, -1.0)
            cos_loss = cos_loss_fn(e1, e2, y_cos)
            loss = bce + 1.5 * cos_loss
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * f1.size(0)

        scheduler.step()

        model.eval()
        correct = 0
        total = 0
        pos_scores, neg_scores = [], []
        pos_cos, neg_cos = [], []
        with torch.inference_mode():
            for f1, f2, y in val_loader:
                f1, f2, y = f1.to(device), f2.to(device), y.to(device)
                e1 = encode_from_cached(f1)
                e2 = encode_from_cached(f2)
                cos_sim = torch.sum(e1 * e2, dim=1)
                probs = torch.sigmoid(model.logit_scale * cos_sim + model.logit_bias)
                preds = (probs >= 0.5).float()
                correct += int((preds == y).sum().item())
                total += f1.size(0)
                pos_scores.extend(probs[y == 1.0].cpu().tolist())
                neg_scores.extend(probs[y == 0.0].cpu().tolist())
                pos_cos.extend(cos_sim[y == 1.0].cpu().tolist())
                neg_cos.extend(cos_sim[y == 0.0].cpu().tolist())

        val_acc = correct / max(1, total)
        avg_pos = float(np.mean(pos_scores)) * 100.0
        avg_neg = float(np.mean(neg_scores)) * 100.0
        gap = avg_pos - avg_neg
        print(
            f"Epoch {epoch:02d}/{epochs} | loss={total_loss/len(tr_y):.4f} "
            f"| val_acc={val_acc*100:.2f}% | genuine={avg_pos:.1f}% (cos={np.mean(pos_cos):.3f}) "
            f"| impostor={avg_neg:.1f}% (cos={np.mean(neg_cos):.3f})",
            flush=True,
        )

        composite = val_acc * 100.0 + 0.15 * gap
        if composite >= best_score:
            best_score = composite
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "val_accuracy": val_acc,
                    "avg_genuine_score": avg_pos,
                    "avg_impostor_score": avg_neg,
                },
                SIAMESE_MODEL_PATH,
            )

    print(f"Saved best Siamese weights to {SIAMESE_MODEL_PATH}", flush=True)


if __name__ == "__main__":
    train_model()
