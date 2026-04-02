import logging
import time
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_GLOBAL_ID_COUNTER = 0


def _next_global_id() -> int:
    global _GLOBAL_ID_COUNTER
    _GLOBAL_ID_COUNTER += 1
    return _GLOBAL_ID_COUNTER


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class GlobalIdentity:
    def __init__(self, global_id: int, embedding: np.ndarray, timestamp: float):
        self.global_id = global_id
        self.gallery: deque = deque()
        self.gallery.append((timestamp, embedding.copy()))
        self.last_seen: Dict[int, float] = {}
        self.local_track_map: Dict[Tuple[int, int], float] = {}
        self.created_at = timestamp
        self._mean_embedding: Optional[np.ndarray] = embedding.copy()

    def update(self, embedding, cam_id, local_id, timestamp, window_secs, ema_alpha, max_embeddings):
        self.gallery.append((timestamp, embedding.copy()))
        self.last_seen[cam_id] = timestamp
        self.local_track_map[(cam_id, local_id)] = timestamp

        cutoff = timestamp - window_secs
        while self.gallery and self.gallery[0][0] < cutoff:
            self.gallery.popleft()
        while len(self.gallery) > max_embeddings:
            self.gallery.popleft()

        if self._mean_embedding is None:
            self._mean_embedding = embedding.copy()
        else:
            self._mean_embedding = ema_alpha * embedding + (1.0 - ema_alpha) * self._mean_embedding
            norm = np.linalg.norm(self._mean_embedding)
            if norm > 1e-8:
                self._mean_embedding /= norm

    def gallery_max_similarity(self, query: np.ndarray, window_secs: float, now: float) -> float:
        cutoff = now - window_secs
        best = 0.0
        for ts, emb in self.gallery:
            if ts >= cutoff:
                sim = cosine_similarity(query, emb)
                if sim > best:
                    best = sim
        return best

    def last_seen_any(self) -> float:
        if not self.last_seen:
            return 0.0
        return max(self.last_seen.values())


class GlobalIDManager:
    def __init__(self, cfg: dict):
        self.sim_threshold    = cfg.get("similarity_threshold", 0.80)
        self.max_time_gap     = cfg.get("max_time_gap", 30.0)
        self.embedding_window = cfg.get("embedding_window", 5.0)
        self.min_track_age    = cfg.get("min_track_age", 5)
        self.global_id_ttl    = cfg.get("global_id_ttl", 60.0)
        self.ema_alpha        = cfg.get("ema_alpha", 0.9)
        self.max_embeddings   = cfg.get("max_embeddings_per_id", 30)

        self.identities: Dict[int, GlobalIdentity] = {}
        self.local_to_global: Dict[Tuple[int, int], int] = {}
        self._track_ages: Dict[Tuple[int, int], int] = defaultdict(int)

    def update(self, all_tracks: List[Dict], timestamp: float):
        current_keys = {(t["cam_id"], t["track_id"]) for t in all_tracks}

        # Remove stale local mappings for tracks no longer active
        for key in list(self._track_ages.keys()):
            if key not in current_keys:
                del self._track_ages[key]
                self.local_to_global.pop(key, None)

        for trk in all_tracks:
            self._track_ages[(trk["cam_id"], trk["track_id"])] += 1

        self._prune_expired(timestamp)

        for trk in all_tracks:
            cam_id    = trk["cam_id"]
            local_id  = trk["track_id"]
            embedding = trk["embedding"]
            key       = (cam_id, local_id)

            # Wait for track to stabilize before assigning global ID
            if self._track_ages[key] < self.min_track_age:
                continue

            # Skip near-zero embeddings (random weights / bad crop)
            if np.linalg.norm(embedding) < 0.1:
                continue

            if key in self.local_to_global:
                gid = self.local_to_global[key]
                if gid in self.identities:
                    self.identities[gid].update(
                        embedding, cam_id, local_id, timestamp,
                        self.embedding_window, self.ema_alpha, self.max_embeddings,
                    )
            else:
                gid = self._match(embedding, cam_id, timestamp)
                if gid is None:
                    gid = _next_global_id()
                    self.identities[gid] = GlobalIdentity(gid, embedding, timestamp)
                    logger.debug(f"New global ID {gid} → cam{cam_id} local{local_id}")

                self.local_to_global[key] = gid
                self.identities[gid].update(
                    embedding, cam_id, local_id, timestamp,
                    self.embedding_window, self.ema_alpha, self.max_embeddings,
                )

    def get_global_id(self, cam_id: int, local_id: int) -> Optional[int]:
        return self.local_to_global.get((cam_id, local_id))

    def num_active(self) -> int:
        return len(self.identities)

    def _match(self, query: np.ndarray, cam_id: int, timestamp: float) -> Optional[int]:
        best_gid = None
        best_sim = self.sim_threshold  # must beat this to match

        for gid, identity in self.identities.items():
            # Temporal gate
            if timestamp - identity.last_seen_any() > self.max_time_gap:
                continue

            # If this identity was seen on the SAME camera very recently,
            # it's almost certainly a different person still in frame — skip.
            if cam_id in identity.last_seen:
                time_since_cam = timestamp - identity.last_seen[cam_id]
                if time_since_cam < 1.0:
                    continue

            sim = identity.gallery_max_similarity(query, self.embedding_window, timestamp)
            if sim > best_sim:
                best_sim = sim
                best_gid = gid

        return best_gid

    def _prune_expired(self, timestamp: float):
        expired = [
            gid for gid, identity in self.identities.items()
            if timestamp - identity.last_seen_any() > self.global_id_ttl
        ]
        for gid in expired:
            del self.identities[gid]
        stale = [k for k, v in self.local_to_global.items() if v in set(expired)]
        for k in stale:
            del self.local_to_global[k]