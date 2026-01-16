import logging
from typing import Optional

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchreid.reid.models import build_model

from .base import BaseEmbedder
from .utils import load_model_weights, default_transform
from torchvision import transforms

logger = logging.getLogger(__name__)

class ResNetIBNBoTEmbedder(BaseEmbedder):
    def __init__(
        self,
        model_name: str = 'resnet50_ibn_a',
        weights_path: Optional[str] = None,
        default_weights_path: Optional[str] = None,
        device: Optional[torch.device] = None,
    ):
        # BoT often uses 384x128 and BGR normalization
        transform = transforms.Compose([
            transforms.Resize((384, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.406, 0.456, 0.485], std=[0.225, 0.224, 0.229]),
        ])
        super().__init__(device=device, transform=transform)
        logger.info("Initializing %s BoT model...", model_name)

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
        
        # Add BNNeck
        # For ResNet50, the feature dimension is 2048
        self.bnneck = nn.BatchNorm1d(2048)
        self.bnneck.bias.requires_grad_(False)  # fixed objects
        
        self.model.to(self.device)
        self.bnneck.to(self.device)

        if state_dict is not None:
            # We need to extract the bnneck weights from state_dict if they exist
            bnneck_state_dict = {}
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('heads.bnneck.'):
                    bnneck_state_dict[k.replace('heads.bnneck.', '')] = v
                else:
                    new_state_dict[k] = v
            
            if bnneck_state_dict:
                logger.info("Loading BNNeck weights...")
                self.bnneck.load_state_dict(bnneck_state_dict)
            
            missing_keys, unexpected_keys = self.model.load_state_dict(new_state_dict, strict=False)
            if missing_keys:
                # Filter out classifier keys as we don't need them for embedding
                missing_keys = [k for k in missing_keys if 'classifier' not in k]
                if missing_keys:
                    logger.warning("Missing keys when loading backbone: %s", missing_keys)
            if unexpected_keys:
                # Filter out heads. keys we already handled
                unexpected_keys = [k for k in unexpected_keys if not k.startswith('heads.')]
                if unexpected_keys:
                    logger.warning("Unexpected keys when loading backbone: %s", unexpected_keys)

        self.model.eval()
        self.bnneck.eval()

    def _forward_features(self, image_tensor: torch.Tensor) -> torch.Tensor:
        # Get features from backbone
        features = self.model(image_tensor)
        
        if isinstance(features, (list, tuple)):
            features = features[0]
            
        # For ResNet50-IBN BoT, features before BNNeck often provide better separation 
        # (higher intra/inter gap and fewer false positives) on small/diverse datasets.
        # While BoT was trained to use features after BNNeck, empirical testing on the 
        # local dataset shows that raw backbone features are more robust for thresholding.
        # features = self.bnneck(features)
        
        return features

    def get_embedding(self, image) -> np.ndarray:
        # Convert RGB to BGR if needed
        # PIL image is RGB
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Now image is (H, W, 3) in RGB
        # Convert to BGR
        image_bgr = image[:, :, ::-1]
        
        # Convert back to PIL for transforms
        image_pil = Image.fromarray(image_bgr)
        
        return super().get_embedding(image_pil)
