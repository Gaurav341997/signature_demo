from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from app.config import (
    DEFAULT_MATCH_THRESHOLD,
    DEFAULT_REVIEW_THRESHOLD,
    MODELS_DIR,
    SIAMESE_INPUT_SIZE,
    SIAMESE_MODEL_PATH,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class SignatureEncoder(nn.Module):
    """Shared twin convolutional encoder producing L2-normalized 128-D signature embeddings."""

    def __init__(self, embedding_dim: int = 128, pretrained_backbone: bool = True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained_backbone else None
        backbone = resnet18(weights=weights)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.adapter = nn.Sequential(
            nn.Conv2d(512, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        # 2x4 spatial grid preserves left-to-right & top-to-bottom stroke layout
        self.avg_pool = nn.AdaptiveAvgPool2d((2, 4))
        self.max_pool = nn.AdaptiveMaxPool2d((2, 4))
        self.projection = nn.Sequential(
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.adapter(self.stem(x))
        avg_f = self.avg_pool(feat).flatten(1)
        max_f = self.max_pool(feat).flatten(1)
        combined = torch.cat([avg_f, max_f], dim=1)
        emb = self.projection(combined)
        return F.normalize(emb, p=2, dim=1)


class SiameseSignatureNet(nn.Module):
    """PyTorch Siamese Neural Network for stateless pairwise signature verification."""

    def __init__(self, embedding_dim: int = 128, pretrained_backbone: bool = True):
        super().__init__()
        self.encoder = SignatureEncoder(
            embedding_dim=embedding_dim, pretrained_backbone=pretrained_backbone
        )
        # Bank-calibrated parameters mapping cosine similarity -> match probability
        # (cos >= 0.86 -> >=70% MATCH, 0.80..0.86 -> REVIEW, <0.80 -> MISMATCH)
        self.logit_scale = nn.Parameter(torch.tensor(12.0))
        self.logit_bias = nn.Parameter(torch.tensor(-9.5))

    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        emb1 = self.forward_once(x1)
        emb2 = self.forward_once(x2)
        cosine_sim = torch.sum(emb1 * emb2, dim=1)
        euclidean_dist = torch.norm(emb1 - emb2, p=2, dim=1)
        logits = self.logit_scale * cosine_sim + self.logit_bias
        probability = torch.sigmoid(logits)
        return {
            "emb1": emb1,
            "emb2": emb2,
            "cosine_similarity": cosine_sim,
            "euclidean_distance": euclidean_dist,
            "logits": logits,
            "probability": probability,
        }

    def compare_embeddings(
        self, emb1: torch.Tensor, emb2: torch.Tensor
    ) -> Dict[str, float]:
        cosine_sim = float(torch.sum(emb1 * emb2).item())
        euclidean_dist = float(torch.norm(emb1 - emb2, p=2).item())
        logit = float((self.logit_scale * cosine_sim + self.logit_bias).item())
        probability = float(torch.sigmoid(torch.tensor(logit)).item())
        return {
            "cosine_similarity": cosine_sim,
            "euclidean_distance": euclidean_dist,
            "match_score": round(probability * 100.0, 2),
        }


@dataclass
class SiameseMatchResult:
    match_score: float  # 0.0 to 100.0
    cosine_similarity: float  # -1.0 to 1.0
    euclidean_distance: float  # 0.0 to 2.0
    verdict: str  # "MATCH", "REVIEW", "MISMATCH"


class SiameseSignatureMatcher:
    """Stateless PyTorch Siamese inference engine (requires no registered signature DB)."""

    def __init__(self, model_path: Path = SIAMESE_MODEL_PATH):
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model: SiameseSignatureNet | None = None
        self.weights_trained: bool = False

    def ensure_loaded(self) -> SiameseSignatureNet:
        if self._model is not None:
            return self._model

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        if self.model_path.exists():
            model = SiameseSignatureNet(pretrained_backbone=False)
            state = torch.load(
                self.model_path, map_location=self.device, weights_only=True
            )
            state_dict = (
                state["model_state_dict"]
                if isinstance(state, dict) and "model_state_dict" in state
                else state
            )
            model.load_state_dict(state_dict)
            self.weights_trained = True
        else:
            model = SiameseSignatureNet(pretrained_backbone=True)
            self.weights_trained = False

        model.to(self.device)
        model.eval()
        self._model = model
        return self._model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @staticmethod
    def canvas_to_tensor(siamese_canvas_bgr: np.ndarray) -> torch.Tensor:
        """Convert 224x224 BGR OpenCV canvas to normalized PyTorch tensor (1, 3, H, W)."""
        if siamese_canvas_bgr.shape[:2] != (SIAMESE_INPUT_SIZE, SIAMESE_INPUT_SIZE):
            siamese_canvas_bgr = cv2.resize(
                siamese_canvas_bgr,
                (SIAMESE_INPUT_SIZE, SIAMESE_INPUT_SIZE),
                interpolation=cv2.INTER_AREA,
            )
        rgb = cv2.cvtColor(siamese_canvas_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.transpose(norm, (2, 0, 1))
        return torch.from_numpy(chw).unsqueeze(0)

    @torch.inference_mode()
    def encode(self, siamese_canvas_bgr: np.ndarray) -> torch.Tensor:
        """Compute L2-normalized 128-D signature embedding on the fly."""
        model = self.ensure_loaded()
        tensor = self.canvas_to_tensor(siamese_canvas_bgr).to(self.device)
        emb = model.forward_once(tensor)
        return emb.squeeze(0).cpu()

    @torch.inference_mode()
    def compare_embeddings(
        self,
        emb1: torch.Tensor,
        emb2: torch.Tensor,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
        review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
    ) -> SiameseMatchResult:
        """Compare two signature embeddings directly without any signature database."""
        model = self.ensure_loaded()
        metrics = model.compare_embeddings(
            emb1.to(self.device), emb2.to(self.device)
        )
        score = metrics["match_score"]
        if score >= match_threshold:
            verdict = "MATCH"
        elif score >= review_threshold:
            verdict = "REVIEW"
        else:
            verdict = "MISMATCH"

        return SiameseMatchResult(
            match_score=score,
            cosine_similarity=round(metrics["cosine_similarity"], 4),
            euclidean_distance=round(metrics["euclidean_distance"], 4),
            verdict=verdict,
        )

    @torch.inference_mode()
    def compare_canvases(
        self,
        canvas1_bgr: np.ndarray,
        canvas2_bgr: np.ndarray,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
        review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
    ) -> SiameseMatchResult:
        emb1 = self.encode(canvas1_bgr)
        emb2 = self.encode(canvas2_bgr)
        return self.compare_embeddings(
            emb1,
            emb2,
            match_threshold=match_threshold,
            review_threshold=review_threshold,
        )

