import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchreid.reid.models import build_model

from .base import BaseEmbedder
from .utils import load_model_weights, default_transform
from torchvision import transforms
from PIL import Image
import numpy as np

logger = logging.getLogger(__name__)

class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1. / self.p)

class ResNetIBNAGWEmbedder(BaseEmbedder):
    def __init__(
        self,
        model_name: str = 'resnet50_ibn_a',
        weights_path: Optional[str] = None,
        default_weights_path: Optional[str] = None,
        device: Optional[torch.device] = None,
    ):
        # AGW often uses 384x128 and BGR normalization
        transform = transforms.Compose([
            transforms.Resize((384, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.406, 0.456, 0.485], std=[0.225, 0.224, 0.229]),
        ])
        super().__init__(device=device, transform=transform)
        logger.info("Initializing %s AGW model...", model_name)

        state_dict, num_classes, pretrained = load_model_weights(
            model_name,
            weights_path,
            default_weights_path,
            self.device,
            strict=False,
        )

        # Build model
        # Note: torchreid's resnet50_ibn_a doesn't have AGW/Non-local.
        # To properly support it, we'd need to modify the backbone.
        # But let's see if we can at least get the pooling and BNNeck right.
        self.backbone = build_model(
            name=model_name,
            num_classes=num_classes,
            loss='softmax',
            pretrained=pretrained,
            use_gpu=torch.cuda.is_available(),
        )
        
        # Replace avgpool with GeM
        self.pool = GeM()
        
        # Add BNNeck
        self.bnneck = nn.BatchNorm1d(2048)
        self.bnneck.bias.requires_grad_(False)
        
        self.backbone.to(self.device)
        self.pool.to(self.device)
        self.bnneck.to(self.device)

        if state_dict is not None:
            # Extract weights
            bnneck_state_dict = {}
            pool_state_dict = {}
            backbone_state_dict = {}
            
            for k, v in state_dict.items():
                if k.startswith('heads.bnneck.'):
                    bnneck_state_dict[k.replace('heads.bnneck.', '')] = v
                elif k == 'heads.pool_layer.p':
                    pool_state_dict['p'] = v
                else:
                    backbone_state_dict[k] = v
            
            if bnneck_state_dict:
                logger.info("Loading BNNeck weights...")
                self.bnneck.load_state_dict(bnneck_state_dict)
            if pool_state_dict:
                logger.info("Loading GeM pooling weights...")
                self.pool.load_state_dict(pool_state_dict)
            
            # Load backbone (will ignore Non-local layers if backbone doesn't have them)
            self.backbone.load_state_dict(backbone_state_dict, strict=False)

        self.backbone.eval()
        self.pool.eval()
        self.bnneck.eval()

    def _forward_features(self, image_tensor: torch.Tensor) -> torch.Tensor:
        # We need the feature maps BEFORE pooling.
        # In torchreid ResNet, we can use featuremaps()
        f = self.backbone.featuremaps(image_tensor)
        
        # Apply GeM pooling
        v = self.pool(f)
        v = v.view(v.size(0), -1)
        
        # Apply BNNeck
        v = self.bnneck(v)
        
        return v

    def get_embedding(self, image) -> np.ndarray:
        # Convert RGB to BGR if needed
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        image_bgr = image[:, :, ::-1]
        image_pil = Image.fromarray(image_bgr)
        
        return super().get_embedding(image_pil)
