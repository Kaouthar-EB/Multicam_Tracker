"""
reid/osnet_reid.py
==================
Person Re-Identification embedding extractor using self-contained OSNet.

NO torchreid. NO gdown. NO external ReID library.
Dependencies: torch, torchvision, opencv-python, numpy — all already
installed for the rest of the pipeline.

Embedding: 512-dimensional L2-normalised float32 vector.
"""

import logging
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T

from reid.osnet_arch import build_osnet
from reid.weight_downloader import get_weight_path

logger = logging.getLogger(__name__)


class OSNetReID:
    """
    Extracts appearance embeddings from person crops using OSNet.

    Usage:
        reid = OSNetReID(cfg)
        emb = reid.extract(crop_bgr)   # -> np.ndarray shape (512,)
    """

    _IMAGENET_MEAN = [0.485, 0.456, 0.406]
    _IMAGENET_STD  = [0.229, 0.224, 0.225]

    def __init__(self, cfg: dict):
        self.cfg          = cfg
        self.width_key    = self._parse_width(cfg.get("model", "osnet_x0_25"))
        self.weights_path = cfg.get("weights", None)
        self.device       = torch.device(cfg.get("device", "cpu"))
        h, w              = cfg.get("input_size", [256, 128])
        self.input_h      = h
        self.input_w      = w
        self.do_normalize = cfg.get("normalize", True)

        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((self.input_h, self.input_w)),
            T.ToTensor(),
            T.Normalize(mean=self._IMAGENET_MEAN, std=self._IMAGENET_STD),
        ])

        self._build_model()

    # ---- Setup ---------------------------------------------------------------
    @staticmethod
    def _parse_width(model_name: str) -> str:
        name = model_name.lower().replace("osnet_", "")
        if name not in ("x0_25", "x0_5", "x0_75", "x1_0"):
            logger.warning(f"Unknown OSNet width '{model_name}', defaulting to x0_25")
            return "x0_25"
        return name

    def _build_model(self):
        logger.info(f"Building OSNet osnet_{self.width_key} on {self.device}")
        self.model = build_osnet(self.width_key)

        weight_file: Optional[Path] = None
        if self.weights_path and Path(self.weights_path).exists():
            weight_file = Path(self.weights_path)
            logger.info(f"Using user-supplied weights: {weight_file}")
        else:
            weight_file = get_weight_path(self.width_key)

        if weight_file is not None and weight_file.exists():
            self._load_weights(weight_file)
        else:
            logger.warning(
                "OSNet running with RANDOM weights. "
                "Cross-camera ReID will work structurally but appearance "
                "matching accuracy will be reduced."
            )

        self.model.eval()
        self.model.to(self.device)
        logger.info("OSNet ready.")

    def _load_weights(self, path: Path):
        logger.info(f"Loading weights from {path}")
        try:
            ckpt = torch.load(str(path), map_location="cpu")
        except Exception as e:
            logger.warning(f"Could not load weights ({e}) -- using random init")
            return

        if isinstance(ckpt, dict):
            for key in ("state_dict", "model", "net"):
                if key in ckpt:
                    ckpt = ckpt[key]
                    break

        cleaned = {k.replace("module.", ""): v for k, v in ckpt.items()}
        missing, unexpected = self.model.load_state_dict(cleaned, strict=False)
        if missing:
            logger.debug(f"Missing keys ({len(missing)}): {missing[:3]}...")
        if unexpected:
            logger.debug(f"Unexpected keys ({len(unexpected)}): {unexpected[:3]}...")
        logger.info("Weights loaded successfully.")

    # ---- Inference API -------------------------------------------------------

    @torch.no_grad()
    def extract(self, crop_bgr: np.ndarray) -> np.ndarray:
        if crop_bgr is None or crop_bgr.size == 0:
            return self._zero_vec()
        tensor = self._preprocess_one(crop_bgr)
        feat   = self.model(tensor)
        if self.do_normalize:
            feat = F.normalize(feat, p=2, dim=1)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def extract_batch(self, crops_bgr: List[np.ndarray]) -> np.ndarray:
        if not crops_bgr:
            return np.empty((0, 512), dtype=np.float32)

        tensors    = []
        valid_mask = []
        for crop in crops_bgr:
            if crop is None or crop.size == 0:
                tensors.append(torch.zeros(3, self.input_h, self.input_w))
                valid_mask.append(False)
            else:
                tensors.append(self._preprocess_one(crop).squeeze(0))
                valid_mask.append(True)

        batch = torch.stack(tensors).to(self.device)
        feats = self.model(batch)
        if self.do_normalize:
            feats = F.normalize(feats, p=2, dim=1)

        out = feats.cpu().numpy().astype(np.float32)
        for i, ok in enumerate(valid_mask):
            if not ok:
                out[i] = 0.0
        return out

    # ---- Helpers -------------------------------------------------------------

    def _preprocess_one(self, crop_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        t   = self.transform(rgb)
        return t.unsqueeze(0).to(self.device)

    def _zero_vec(self) -> np.ndarray:
        return np.zeros(512, dtype=np.float32)