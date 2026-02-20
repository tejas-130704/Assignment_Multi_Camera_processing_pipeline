import numpy as np
import time


class GlobalTrackRegistry:

    def __init__(self,
                 similarity_threshold=0.75,
                 memory_timeout=30):

        self.similarity_threshold = similarity_threshold
        self.memory_timeout = memory_timeout

        # track_id -> {embedding, last_seen}
        self.registry = {}

        self.next_id = 1

    # --------------------------------------------------

    def _cosine_similarity(self, emb1, emb2):
        emb1 = emb1 / np.linalg.norm(emb1)
        emb2 = emb2 / np.linalg.norm(emb2)
        return float(np.dot(emb1, emb2))

    # --------------------------------------------------

    def _cleanup(self):
        now = time.time()
        self.registry = {
            tid: data
            for tid, data in self.registry.items()
            if now - data["last_seen"] < self.memory_timeout
        }

    # --------------------------------------------------

    def get_track_id(self, embedding):

        now = time.time()
        self._cleanup()

        best_tid = None
        best_score = 0

        for tid, data in self.registry.items():
            score = self._cosine_similarity(
                embedding,
                data["embedding"]
            )

            if score > best_score:
                best_score = score
                best_tid = tid

        if best_score > self.similarity_threshold:
            self.registry[best_tid]["embedding"] = embedding
            self.registry[best_tid]["last_seen"] = now
            return best_tid

        # Create new Track ID
        track_id = f"T{self.next_id:02d}"
        self.next_id += 1

        self.registry[track_id] = {
            "embedding": embedding,
            "last_seen": now
        }

        return track_id
