import logging
from typing import Optional

import numpy as np
import torch
from torchreid.reid.models import build_model

from .base import BaseEmbedder
from .utils import load_model_weights, default_transform
import torch.nn.functional as F


logger = logging.getLogger(__name__)


MODEL_NAME = 'resnet50_ibn_a'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class ResNetIBNEmbedder(BaseEmbedder):
    def __init__(
        self,
        model_name: str = 'resnet50_ibn_a',
        weights_path: Optional[str] = None,
        default_weights_path: Optional[str] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__(device=device, transform=default_transform())
        logger.info("Initializing %s model...", model_name)

        state_dict, num_classes, pretrained = load_model_weights(
            model_name,
            weights_path,
            default_weights_path,
            self.device,
            strict=False,
        )

        self.model = build_model(
            name=model_name,
            num_classes=num_classes,
            loss='softmax',
            pretrained=pretrained,
            use_gpu=torch.cuda.is_available(),
        )
        self.model.to(self.device)

        if state_dict is not None:
            missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
            if missing_keys:
                logger.warning("Missing keys when loading weights: %s", missing_keys)
            if unexpected_keys:
                logger.warning("Unexpected keys when loading weights: %s", unexpected_keys)

        self.model.eval()

    def _forward_features(self, image_tensor: torch.Tensor) -> torch.Tensor:
        # torchreid models in eval() mode return features by default if they are ReID models.
        # However, for standard resnet50 from torchreid, it might return logits if num_classes > 1.
        # We ensure we get the pooled features.
        features = self.model(image_tensor)
        
        # If the output is a list or tuple (common in some torchreid models during training, 
        # but less so in eval), take the first element.
        if isinstance(features, (list, tuple)):
            features = features[0]
            
        return features