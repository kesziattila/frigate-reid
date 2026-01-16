import logging
import os
from typing import Optional, Tuple

from PIL import Image
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F


logger = logging.getLogger(__name__)


def resolve_weights_path(weights_path: Optional[str]) -> Optional[str]:
    if not weights_path:
        return None

    if not os.path.isabs(weights_path):
        weights_path = os.path.join(os.path.dirname(__file__), os.pardir, weights_path)

    return os.path.abspath(weights_path)


def load_model_weights(
    model_name: str,
    weights_path: Optional[str],
    default_weights_path: Optional[str],
    device: torch.device,
    default_num_classes: int = 1000,
    strict: bool = True,
) -> Tuple[Optional[dict], int, bool]:
    state_dict = None
    num_classes = default_num_classes
    pretrained = True

    resolved_path = resolve_weights_path(weights_path or default_weights_path)

    if not resolved_path:
        if strict:
            raise FileNotFoundError(f"No weights path provided for {model_name}")
        logger.warning(
            "%s: No weights path provided. Falling back to pretrained weights.",
            model_name,
        )
        return state_dict, num_classes, pretrained

    if not os.path.isfile(resolved_path):
        if strict:
            raise FileNotFoundError(f"Model weights not found at {resolved_path}")
        logger.warning(
            "%s: weights not found at %s. Falling back to pretrained weights.",
            model_name,
            resolved_path,
        )
        return state_dict, num_classes, pretrained

    try:
        checkpoint = torch.load(resolved_path, map_location=device)
        if isinstance(checkpoint, dict):
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        # Handle 'backbone.' prefix (common in some AGW/FastReID models)
        state_dict = {
            k.replace('backbone.', '', 1): v for k, v in state_dict.items()
        }

        # Handle 'module.' prefix (common in DataParallel checkpoints)
        state_dict = {
            k.replace('module.', '', 1): v for k, v in state_dict.items()
        }

        # Handle 'fc' vs 'classifier' naming (ResNet uses 'fc', OSNet uses 'classifier' in torchreid)
        if 'fc.weight' in state_dict and 'classifier.weight' not in state_dict:
            state_dict['classifier.weight'] = state_dict.pop('fc.weight')
        if 'fc.bias' in state_dict and 'classifier.bias' not in state_dict:
            state_dict['classifier.bias'] = state_dict.pop('fc.bias')

        # Handle 'heads.classifier' (common in AGW)
        if 'heads.classifier.weight' in state_dict and 'classifier.weight' not in state_dict:
            state_dict['classifier.weight'] = state_dict.pop('heads.classifier.weight')
        if 'heads.classifier.bias' in state_dict and 'classifier.bias' not in state_dict:
            state_dict['classifier.bias'] = state_dict.pop('heads.classifier.bias')

        classifier_weight = state_dict.get('classifier.weight')
        if classifier_weight is not None:
            num_classes = classifier_weight.shape[0]
            if num_classes == 1000:
                logger.warning(
                    "%s: Loaded weights appear to be ImageNet-pretrained (1000 classes). "
                    "For better person Re-Identification, consider using weights trained on ReID datasets (e.g., MSMT17, Market1501).",
                    model_name
                )

        pretrained = False
    except Exception as e:  # pragma: no cover - defensive logging
        if strict:
            raise
        logger.warning(
            "Failed to load %s weights from %s. Falling back to pretrained weights. Error: %s",
            model_name,
            resolved_path,
            e,
        )
        state_dict = None
        num_classes = default_num_classes
        pretrained = True

    return state_dict, num_classes, pretrained


def default_transform() -> T.Compose:
    return T.Compose([
        T.Resize((256, 128)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
