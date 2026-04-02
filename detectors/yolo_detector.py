"""
detectors/yolo_detector.py
===========================
YOLOv8-based person detector.

Why YOLOv8 over v5/v7:
  - Best accuracy/speed tradeoff as of 2024
  - Native Python API (ultralytics), no custom repo needed
  - Anchor-free head reduces false positives on partially-occluded persons
  - Straightforward class filtering (class 0 = person)
"""

import logging
from typing import List, Dict

import numpy as np

logger = logging.getLogger(__name__)


class YOLODetector:
    """
    Wraps Ultralytics YOLOv8 for person detection.

    Output format per detection:
        {"bbox": [x1, y1, x2, y2], "confidence": float, "class_id": int}
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model_path = cfg.get("model", "yolov8n.pt")
        self.conf_thresh = cfg.get("confidence", 0.35)
        self.iou_thresh = cfg.get("iou", 0.45)
        self.classes = cfg.get("classes", [0])
        self.device = cfg.get("device", "cpu")
        self.img_size = cfg.get("img_size", 640)

        self._load_model()

    def _load_model(self):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "ultralytics not installed. Run: pip install ultralytics"
            )

        logger.info(f"Loading YOLO model: {self.model_path} on {self.device}")
        self.model = YOLO(self.model_path)
        self.model.to(self.device)
        logger.info("YOLO model ready.")

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Run inference on a BGR frame (OpenCV format).
        Returns a list of detection dicts.
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            classes=self.classes,
            imgsz=self.img_size,
            device=self.device,
            verbose=False,
        )

        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)

            for i in range(len(xyxy)):
                detections.append(
                    {
                        "bbox": xyxy[i].tolist(),        # [x1,y1,x2,y2]
                        "confidence": float(confs[i]),
                        "class_id": int(cls_ids[i]),
                    }
                )

        return detections
