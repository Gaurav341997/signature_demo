"""Train and calibrate the PyTorch SiameseSignatureNet on synthetic handwritten signatures.

Precomputes frozen ResNet-18 early-stem features (conv1..layer3) once, then trains
layer4, the Avg+Max dual-pool projection head, and similarity calibration parameters
with CosineEmbeddingLoss + BCEWithLogitsLoss in ~25 seconds on CPU.
"""

from pathlib import Path
import random
import sys
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import MODELS_DIR, SIAMESE_MODEL_PATH
from app.services.opencv_preprocessor import OpenCVSignaturePreprocessor
from app.services.siamese_network import SiameseSignatureMatcher, SiameseSignatureNet


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SignerPrototype:
    """Parametric handwritten signature generator for a unique synthetic signer."""

    def __init__(self, rng: np.random.Generator):
        self.num_strokes = int(rng.integers(1, 5))
        self.slant = float(rng.uniform(-0.35, 0.35))
        self.aspect_w = float(rng.uniform(160, 380))
        self.aspect_h = float(rng.uniform(75, 165))
        self.base_thickness = float(rng.uniform(2.0, 5.0))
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

        bg_val = int(rng.integers(238, 254))
        img = np.full((ch, cw, 3), bg_val, dtype=np.uint8)

        # Optional faint printed document signature baseline
        if self.has_doc_baseline:
            by = int(pad + h * 0.86)
            cv2.line(img, (pad // 2, by), (cw - pad // 2, by), (140, 145, 155), 1, cv2.LINE_AA)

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
        img = cv2.warpAffine(
            img, M, (cw, ch), borderMode=cv2.BORDER_CONSTANT, borderValue=(bg_val, bg_val, bg_val)
        )
        noise = rng.normal(0, 2.5, size=img.shape)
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


@torch.inference_mode()
def build_cached_pair_tensors(
    early_stem: nn.Module,
    num_signers: int,
    samples_per_signer: int,
    num_pairs: int,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    preprocessor = OpenCVSignaturePreprocessor()

    all_images: List[torch.Tensor] = []
    signer_slices: List[Tuple[int, int]] = []
    forgery_indices: List[List[int]] = []

    for _ in range(num_signers):
        proto = SignerPrototype(rng)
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

    # Precompute stem[:7] (conv1..layer3) features in batches
    img_batch = torch.stack(all_images, dim=0)
    feats_list = []
    for i in range(0, len(img_batch), 64):
        chunk = img_batch[i : i + 64].to(device)
        feats_list.append(early_stem(chunk).cpu())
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
            if rng.random() < 0.25:
                b = int(rng.choice(forgery_indices[s1]))
            else:
                s2 = (s1 + int(rng.integers(1, num_signers))) % num_signers
                s2_start, s2_end = signer_slices[s2]
                b = int(rng.integers(s2_start, s2_end))
            idx1_list.append(a)
            idx2_list.append(b)
            labels.append(0.0)

    f1 = cached_feats[idx1_list]
    f2 = cached_feats[idx2_list]
    y = torch.tensor(labels, dtype=torch.float32)
    return f1, f2, y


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
        stem, num_signers=160, samples_per_signer=6, num_pairs=2000, seed=42, device=device
    )
    va_f1, va_f2, va_y = build_cached_pair_tensors(
        stem, num_signers=60, samples_per_signer=5, num_pairs=600, seed=999, device=device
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
    cos_loss_fn = nn.CosineEmbeddingLoss(margin=0.20)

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
