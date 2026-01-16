import logging
from typing import Optional

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from .base import BaseEmbedder

logger = logging.getLogger(__name__)

class DINOv2Embedder(BaseEmbedder):
    """
    DINOv2-based embedder for person identification.
    Uses Vision Transformer (ViT) backbones pretrained with self-supervision.
    """
    def __init__(
        self,
        model_name: str = 'dinov2_vits14',
        device: Optional[torch.device] = None,
    ):
        # DINOv2 uses 224x224 input by default, or multiples of patch size (14).
        # We use square 224x224 as it matches the pretraining and is efficient.
        res = 224
        transform = T.Compose([
            T.Resize(res, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(res),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        super().__init__(device=device, transform=transform)
        
        logger.info("Initializing %s from torch.hub...", model_name)
        try:
            self.model = torch.hub.load('facebookresearch/dinov2', model_name)
        except Exception as e:
            logger.error("Failed to load %s from torch.hub: %s", model_name, e)
            raise
            
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def _forward_features(self, image_tensor: torch.Tensor) -> torch.Tensor:
        # DINOv2 models return the CLS token feature by default.
        # For ReID tasks, global average pool of patch tokens often works better than CLS alone.
        
        # We'll use the "x_norm_patchtokens" which are normalized features for each patch.
        feat_dict = self.model.forward_features(image_tensor)
        patch_tokens = feat_dict["x_norm_patchtokens"] # (B, N, C)
        
        # Global average pool of patch tokens (ignores CLS)
        avg_patch = patch_tokens.mean(dim=1)
        return avg_patch

    def get_embedding(self, pil_image: Image.Image) -> np.ndarray:
        # Standard ReID crops are usually 2:1 aspect ratio (e.g. 256x128).
        # DINOv2 is trained on squares. We use the square transform defined in __init__.
        return super().get_embedding(pil_image)
