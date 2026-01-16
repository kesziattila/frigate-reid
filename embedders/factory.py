import logging
from typing import Optional

import torch

from .osnet import OSNetEmbedder
from .resnet_ibn import ResNetIBNEmbedder


logger = logging.getLogger(__name__)


def create_embedder(
    model_name: Optional[str] = None,
    osnet_weights_path: Optional[str] = None,
    resnet50_ibn_a_weights_path: Optional[str] = None,
    device: Optional[torch.device] = None,
):
    normalized = (model_name or "").strip()

    if normalized == "resnet50_ibn_a" or normalized == "resnet50":
        logger.info("Selected ResNet50 embedder: %s", normalized)
        model_to_build = "resnet50" if normalized == "resnet50" else "resnet50_ibn_a"
        return ResNetIBNEmbedder(
            model_name=model_to_build,
            weights_path=resnet50_ibn_a_weights_path,
            default_weights_path=resnet50_ibn_a_weights_path,
            device=device,
        )

    if not normalized:
        normalized = "osnet_ain_x1_0"

    logger.info("Selected OSNet embedder: %s", normalized)
    return OSNetEmbedder(
        model_name=normalized,
        weights_path=osnet_weights_path,
        default_weights_path=osnet_weights_path,
        device=device,
    )
