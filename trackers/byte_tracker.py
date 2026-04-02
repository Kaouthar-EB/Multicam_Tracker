import logging
from typing import List, Dict
import numpy as np

logger = logging.getLogger(__name__)

# Global counter — never reset, guarantees unique IDs across both cameras
_GLOBAL_TRACK_COUNT = 0


class KalmanBoxTracker:
    def __init__(self, bbox: List[float]):
        from filterpy.kalman import KalmanFilter

        global _GLOBAL_TRACK_COUNT
        _GLOBAL_TRACK_COUNT += 1
        self.id = _GLOBAL_TRACK_COUNT

        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([
            [1,0,0,0,1,0,0],
            [0,1,0,0,0,1,0],
            [0,0,1,0,0,0,1],
            [0,0,0,1,0,0,0],
            [0,0,0,0,1,0,0],
            [0,0,0,0,0,1,0],
            [0,0,0,0,0,0,1],
        ], dtype=float)
        self.kf.H = np.array([
            [1,0,0,0,0,0,0],
            [0,1,0,0,0,0,0],
            [0,0,1,0,0,0,0],
            [0,0,0,1,0,0,0],
        ], dtype=float)

        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        self.kf.x[:4] = self._bbox_to_z(bbox)

        self.time_since_update = 0
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.confidence = 1.0

    @staticmethod
    def _bbox_to_z(bbox):
        bbox = np.array(bbox, dtype=float).flatten()
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        cx = bbox[0] + w / 2.0
        cy = bbox[1] + h / 2.0
        s = w * h
        r = w / float(h) if h > 0 else 1.0
        return np.array([[cx], [cy], [s], [r]], dtype=float)

    @staticmethod
    def _z_to_bbox(z):
        z = np.array(z, dtype=float).flatten()
        s = max(z[2], 1e-6)
        r = max(z[3], 1e-6)
        w = float(np.sqrt(s * r))
        h = float(s / w) if w > 0 else 1.0
        x1 = float(z[0]) - w / 2.0
        y1 = float(z[1]) - h / 2.0
        x2 = float(z[0]) + w / 2.0
        y2 = float(z[1]) + h / 2.0
        return [x1, y1, x2, y2]

    def predict(self):
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        pred = self._z_to_bbox(self.kf.x)
        self.history.append(pred)
        return pred

    def update(self, bbox, confidence=1.0):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.confidence = confidence
        self.kf.update(self._bbox_to_z(bbox))

    def get_state(self):
        return self._z_to_bbox(self.kf.x)


def iou_batch(bboxes_a, bboxes_b):
    bboxes_a = np.array(bboxes_a, dtype=np.float64).reshape(-1, 4)
    bboxes_b = np.array(bboxes_b, dtype=np.float64).reshape(-1, 4)
    area_a = (bboxes_a[:, 2] - bboxes_a[:, 0]) * (bboxes_a[:, 3] - bboxes_a[:, 1])
    area_b = (bboxes_b[:, 2] - bboxes_b[:, 0]) * (bboxes_b[:, 3] - bboxes_b[:, 1])
    inter_x1 = np.maximum(bboxes_a[:, None, 0], bboxes_b[None, :, 0])
    inter_y1 = np.maximum(bboxes_a[:, None, 1], bboxes_b[None, :, 1])
    inter_x2 = np.minimum(bboxes_a[:, None, 2], bboxes_b[None, :, 2])
    inter_y2 = np.minimum(bboxes_a[:, None, 3], bboxes_b[None, :, 3])
    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    union = area_a[:, None] + area_b[None, :] - inter_area
    iou = inter_area / np.maximum(union, 1e-6)
    return np.array(iou, dtype=np.float64).reshape(len(bboxes_a), len(bboxes_b))


def linear_assignment(cost_matrix):
    from scipy.optimize import linear_sum_assignment
    cost_matrix = np.array(cost_matrix, dtype=np.float64)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    return np.stack([row_ind, col_ind], axis=1)


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty(0, dtype=int)

    iou_matrix = iou_batch(
        np.array(detections, dtype=float),
        np.array(trackers, dtype=float),
    )

    if min(iou_matrix.shape) > 0:
        matched_indices = linear_assignment(-iou_matrix)
    else:
        matched_indices = np.empty((0, 2), dtype=int)

    unmatched_dets = [d for d in range(len(detections)) if d not in matched_indices[:, 0]]
    unmatched_trks = [t for t in range(len(trackers)) if t not in matched_indices[:, 1]]

    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_dets.append(m[0])
            unmatched_trks.append(m[1])
        else:
            matches.append(m.reshape(1, 2))

    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    return matches, np.array(unmatched_dets), np.array(unmatched_trks)


class ByteTrackerWrapper:
    def __init__(self, cfg: dict):
        self.track_thresh = cfg.get("track_thresh", 0.5)
        self.track_buffer = cfg.get("track_buffer", 30)
        self.match_thresh = cfg.get("match_thresh", 0.8)
        self.frame_rate   = cfg.get("frame_rate", 25)
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0
        self.max_age = self.track_buffer
        self.min_hits = 3
        # NOTE: no counter reset here — _GLOBAL_TRACK_COUNT is module-level
        # and never resets, ensuring cam0 and cam1 never share local track IDs

    def update(self, detections: List[Dict], frame: np.ndarray) -> List[Dict]:
        self.frame_count += 1

        if not detections:
            for trk in self.trackers:
                trk.predict()
            self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
            return []

        dets_high = [d for d in detections if d["confidence"] >= self.track_thresh]
        dets_low  = [d for d in detections if d["confidence"] <  self.track_thresh]

        trk_preds = [trk.predict() for trk in self.trackers]
        trk_preds_arr = np.array(trk_preds, dtype=np.float64).reshape(-1, 4) if trk_preds else np.empty((0, 4))

        # Round 1: high-conf dets <-> all tracks
        if len(dets_high) > 0 and len(self.trackers) > 0:
            det_boxes = np.array([d["bbox"] for d in dets_high], dtype=np.float64).reshape(-1, 4)
            matched, unmatched_dh, unmatched_trk = associate_detections_to_trackers(
                det_boxes, trk_preds_arr, iou_threshold=1 - self.match_thresh
            )
            for m in matched:
                self.trackers[m[1]].update(dets_high[m[0]]["bbox"], dets_high[m[0]]["confidence"])
        else:
            unmatched_dh  = list(range(len(dets_high)))
            unmatched_trk = list(range(len(self.trackers)))

        # Round 2: low-conf dets <-> unmatched tracks
        if len(dets_low) > 0 and len(unmatched_trk) > 0:
            remain_preds = trk_preds_arr[unmatched_trk]
            det_boxes_low = np.array([d["bbox"] for d in dets_low], dtype=np.float64).reshape(-1, 4)
            matched2, _, still_unmatched = associate_detections_to_trackers(
                det_boxes_low, remain_preds, iou_threshold=0.5
            )
            for m in matched2:
                self.trackers[unmatched_trk[m[1]]].update(dets_low[m[0]]["bbox"], dets_low[m[0]]["confidence"])
            unmatched_trk = [unmatched_trk[i] for i in still_unmatched]

        # Spawn new tracks for unmatched high-conf detections
        for i in unmatched_dh:
            self.trackers.append(KalmanBoxTracker(dets_high[i]["bbox"]))

        # Collect confirmed tracks
        results   = []
        survivors = []
        for trk in self.trackers:
            if trk.time_since_update <= self.max_age:
                survivors.append(trk)
                if (trk.time_since_update < 1 and
                        (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits)):
                    results.append({
                        "track_id":   trk.id,
                        "bbox":       trk.get_state(),
                        "confidence": trk.confidence,
                    })
        self.trackers = survivors
        return results