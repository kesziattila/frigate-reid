import logging
from abc import ABC, abstractmethod
from typing import Optional

from PIL import Image
import numpy as np
import torch

from .utils import default_transform


logger = logging.getLogger(__name__)


class BaseEmbedder(ABC):
    def __init__(self, device: Optional[torch.device] = None, transform=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = transform or default_transform()

    @abstractmethod
    def _forward_features(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Return raw feature tensor from the underlying model."""

    @torch.no_grad()
    def get_embedding(self, pil_image):
        # Image embedding
        img_t = self.transform(pil_image).unsqueeze(0).to(self.device)
        features = self._forward_features(img_t)
        features = features.cpu().numpy().flatten()
        
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        return features

    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute similarity (or distance) between two embeddings.
        Default implementation uses dot product (cosine similarity since embeddings are normalized).
        """
        return float(np.dot(emb1, emb2))

    def refine_similarity(self, query_emb: np.ndarray, best_score: float, other_embs: list[np.ndarray]) -> float:
        """Refine similarity score using query expansion / verification against other embeddings of the same person.
        """
        if not other_embs:
            return best_score
            
        other_scores = [self.compute_similarity(query_emb, emb) for emb in other_embs]
        other_scores.sort(reverse=True)
        
        # Take top 5 other similarities if available
        k = min(5, len(other_scores))
        top_others = other_scores[:k]
        avg_top_others = sum(top_others) / len(top_others)
        
        # Strict refinement: we require consistent high similarity across multiple images.
        # This significantly reduces false positives (inter-person matches).
        # We use a 30/70 weighting to favor consistency over a single best match.
        refined_score = (best_score * 0.3 + avg_top_others * 0.7)
        return refined_score
