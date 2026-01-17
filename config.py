import os
import yaml
import logging

logger = logging.getLogger(__name__)

class Config:
    def __init__(self, config_path="config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self):
        config = {}
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r') as f:
                    config = yaml.safe_load(f) or {}
                logger.info(f"Loaded configuration from {self.config_path}")
            except Exception as e:
                logger.error(f"Error loading {self.config_path}: {e}")
        else:
            logger.info(f"Config file {self.config_path} not found, using environment variables and defaults.")
        return config

    def get(self, key, default=None, env_var=None):
        # Keys are dot-separated for nested config
        parts = key.split('.')
        val = self.config
        for part in parts:
            if isinstance(val, dict):
                val = val.get(part)
            else:
                val = None
                break
        
        if val is not None:
            return val
        
        if env_var:
            env_val = os.getenv(env_var)
            if env_val is not None:
                # Try to cast to same type as default if default exists
                if default is not None:
                    try:
                        if isinstance(default, bool):
                            return env_val.lower() in ('true', '1', 'yes', 'y')
                        return type(default)(env_val)
                    except (ValueError, TypeError):
                        return env_val
                return env_val
        
        return default

# Instantiate a global config object
config = Config()

# MQTT
MQTT_BROKER = config.get('mqtt.broker', '127.0.0.1', 'MQTT_BROKER')
MQTT_PORT = config.get('mqtt.port', 1883, 'MQTT_PORT')
MQTT_TOPIC = config.get('mqtt.topic', 'frigate/events', 'MQTT_TOPIC')
MQTT_USER = config.get('mqtt.user', None, 'MQTT_USER')
MQTT_PASSWORD = config.get('mqtt.password', None, 'MQTT_PASSWORD')

# Frigate
FRIGATE_URL = config.get('frigate.url', 'http://127.0.0.1:5000', 'FRIGATE_URL')
FRIGATE_FACE_THRESHOLD = config.get('frigate.face_threshold', 0.9, 'FRIGATE_FACE_THRESHOLD')

# Storage
STORAGE_FILE = config.get('storage.file', 'embeddings.json', 'STORAGE_FILE')
SNAPSHOTS_DIR = config.get('storage.snapshots_dir', 'snapshots', 'SNAPSHOTS_DIR')

# Recognition
MATCH_THRESHOLD = config.get('recognition.match_threshold', 0.7, 'MATCH_THRESHOLD')
SUB_LABEL_SKIP_SECONDS = config.get('recognition.sub_label_skip_seconds', 3.0, 'SUB_LABEL_SKIP_SECONDS')

# Models
EMBEDDER_MODEL_NAME = config.get('models.embedder_model_name', 'osnet_ain_x1_0', 'EMBEDDER_MODEL_NAME')
MODEL_WEIGHTS_PATH = config.get('models.model_weights_path', 'osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth', 'MODEL_WEIGHTS_PATH')
RESNET50_IBN_A_WEIGHTS_PATH = config.get('models.resnet50_ibn_a_weights_path', 'resnet50_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth', 'RESNET50_IBN_A_WEIGHTS_PATH')

# Debug
DEBUG_SAVE_IMAGES = config.get('debug.save_images', False, 'DEBUG_SAVE_IMAGES')
DEBUG_SAVE_HEADERS = config.get('debug.save_headers', False, 'DEBUG_SAVE_HEADERS')
DEBUG_DIR = config.get('debug.dir', 'debug', 'DEBUG_DIR')
