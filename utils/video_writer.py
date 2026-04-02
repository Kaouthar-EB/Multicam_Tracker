"""
utils/video_writer.py
======================
Thin wrapper around cv2.VideoWriter with safe open/close semantics.
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoWriter:
    """OpenCV VideoWriter with auto-codec fallback."""

    _CODECS = ["mp4v", "avc1", "XVID"]

    def __init__(self, path: str, width: int, height: int, fps: float):
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self._writer = None
        self._init_writer()

    def _init_writer(self):
        for codec in self._CODECS:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(self.path, fourcc, self.fps, (self.width, self.height))
            if writer.isOpened():
                self._writer = writer
                logger.info(f"VideoWriter opened: {self.path} [{codec}] {self.width}x{self.height}@{self.fps:.1f}")
                return
        raise RuntimeError(f"Could not open VideoWriter for {self.path}")

    def write(self, frame: np.ndarray):
        if self._writer is None:
            return
        h, w = frame.shape[:2]
        if w != self.width or h != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        self._writer.write(frame)

    def release(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            logger.info(f"VideoWriter closed: {self.path}")
