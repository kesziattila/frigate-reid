import os
import json
import logging
import time
import paho.mqtt.client as mqtt
import cv2
import numpy as np
import hashlib
import requests
from PIL import Image
from embedders import create_embedder, BaseEmbedder

from store import EmbeddingStore
from frigate_utils import set_frigate_sub_label, fetch_latest_snapshot
from debug_utils import (
    save_debug_image,
    save_comparison_debug_image,
    save_snapshot_debug_image,
    log_decision
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
# MQTT_BROKER = os.getenv("MQTT_BROKER", "127.0.0.1")
MQTT_BROKER = os.getenv("MQTT_BROKER", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "frigate/events")
MQTT_USER = os.getenv("MQTT_USER", "frigate")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD", "your_password")
FRIGATE_URL = os.getenv("FRIGATE_URL", "http://127.0.0.1:5000")
# FRIGATE_URL = os.getenv("FRIGATE_URL", "http://127.0.0.1:5000")
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", 0.7))
STORAGE_FILE = os.getenv("STORAGE_FILE", "embeddings.json")
SUB_LABEL_SKIP_SECONDS = float(os.getenv("SUB_LABEL_SKIP_SECONDS", 3.0))
FRIGATE_FACE_THRESHOLD = float(os.getenv("FRIGATE_FACE_THRESHOLD", 0.9))
MODEL_WEIGHTS_PATH = os.getenv(
    "MODEL_WEIGHTS_PATH",
    os.path.join(
        os.path.dirname(__file__),
        "osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth",
    ),
)
EMBEDDER_MODEL_NAME = os.getenv("EMBEDDER_MODEL_NAME", "osnet_ain_x1_0")
# RESNET50_IBN_A_WEIGHTS_PATH = os.getenv("RESNET50_IBN_A_WEIGHTS_PATH")
RESNET50_IBN_A_WEIGHTS_PATH = os.getenv("RESNET50_IBN_A_WEIGHTS_PATH",
    os.path.join(
        os.path.dirname(__file__),
        "resnet50_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
        # "r50_ibn_a.pth",
    ))

# Global state for person counts per camera
# If a camera is not yet known, we assume there is more than 1 person
camera_person_counts = {}
subscribed_cameras = set()

# Track last seen time of each person per camera
camera_person_occurrences = {}

# Track the best score for each event to reduce processing frequency
best_event_scores = {}

# Global components
embedder:BaseEmbedder|None = None
store:EmbeddingStore|None = None


def update_person_occurrence(
    person_label,
    camera,
    occurrence_time=None,
    source=None,
    confidence=None,
    current_zone=None,
):
    """Record the last occurrence of a person for a given camera, with source, confidence, and zone."""
    if not person_label or not camera:
        return
    if occurrence_time is None:
        occurrence_time = time.time()

    camera_entries = camera_person_occurrences.setdefault(camera, {})
    camera_entries[person_label] = {
        "last_seen": occurrence_time,
        "source": source,
        "confidence": confidence,
        "current_zone": current_zone,
    }


def _format_occurrence_time(ts):
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
    except Exception:
        return str(ts)


def _get_latest_person_info():
    """Collect the latest occurrence info per person across all cameras."""
    latest = {}
    for cam, persons in camera_person_occurrences.items():
        if not persons:
            continue
        for person, info in persons.items():
            if isinstance(info, dict):
                ts = info.get("last_seen")
                zone = info.get("current_zone")
                source = info.get("source")
                conf = info.get("confidence")
            else:
                ts = info
                zone = None
                source = None
                conf = None

            if ts is None:
                continue

            current = latest.get(person)
            if current is None or ts > current["last_seen"]:
                latest[person] = {
                    "last_seen": ts,
                    "zone": zone,
                    "camera": cam,
                    "source": source,
                    "confidence": conf,
                }

    return latest


def on_connect(client, userdata, flags, rc, properties=None):
    if rc == 0:
        logger.info("Connected to MQTT broker")
        client.subscribe(MQTT_TOPIC)
        logger.info(f"Subscribed to {MQTT_TOPIC}")
    else:
        logger.error(f"Connection failed with code {rc}")

def log_decision_wrapper(decision, level="info"):
    log_decision(decision, camera_person_occurrences, level=level)

def set_frigate_sub_label_wrapper(event_id, sub_label, score=None, camera=None):
    set_frigate_sub_label(FRIGATE_URL, event_id, sub_label, score, camera)

def fetch_latest_snapshot_wrapper(camera, event_id):
    """Wrapper that returns (image_content, frame_time, obj_data, all_objects)"""
    return fetch_latest_snapshot(FRIGATE_URL, camera, event_id)

def on_message(client, userdata, msg):
    global camera_person_counts, subscribed_cameras
    
    # Check if this is a person count topic: frigate/<camera_name>/person
    topic_parts = msg.topic.split('/')
    if len(topic_parts) == 3 and topic_parts[0] == 'frigate' and topic_parts[2] == 'person':
        camera_name = topic_parts[1]
        try:
            payload_str = msg.payload.decode()
            count = int(float(payload_str))
            camera_person_counts[camera_name] = count
            logger.info(f"Updated person count for camera '{camera_name}': {count}")
        except Exception as e:
            logger.error(f"Error parsing person count from topic {msg.topic}: {e}")
        return

    event_id = None
    event_type = None
    try:
        payload_str = msg.payload.decode()
        logger.debug(f"Full event payload: {payload_str}")
        payload = json.loads(payload_str)
        after = payload.get('after', {})
        event_id = after.get('id')
        label = after.get('label')
        camera = after.get('camera')
        event_type = payload.get('type')

        if camera and camera not in subscribed_cameras:
            person_topic = f"frigate/{camera}/person"
            client.subscribe(person_topic)
            subscribed_cameras.add(camera)
            logger.info(f"Dynamically subscribed to person count topic for camera: {person_topic}")

        if label != 'person':
            return

        sub_label_data = after.get('sub_label')
        current_score = 0.0
        if isinstance(sub_label_data, list) and len(sub_label_data) == 2:
            try:
                current_score = float(sub_label_data[1])
            except (ValueError, TypeError):
                current_score = 0.0

        # Track if we already have a valid face recognition for this event
        if event_id not in best_event_scores:
            best_event_scores[event_id] = {'score': -1.0, 'has_valid_face': False, 'last_update_time': 0.0}
        
        event_state = best_event_scores[event_id]
        prev_best = event_state['score']
        prev_has_face = event_state['has_valid_face']
        last_update = event_state['last_update_time']

        # Skip if we recently updated this event
        if last_update > 0 and (time.time() - last_update) < SUB_LABEL_SKIP_SECONDS:
            logger.info(f"Skipping {event_type} event {event_id}: recently processed (< {SUB_LABEL_SKIP_SECONDS}s ago)")
            return

        if prev_has_face and current_score <= prev_best:
            logger.info(f"Skipping {event_type} event {event_id}: valid face already found and score {current_score} is not better than previous best {prev_best}")
            return

        has_face = False

        # Frigate's internal face detection usually has a specific score range or we can 
        # check if it's already what we would set.
        # User says it is always an array: [name, score]
        if isinstance(sub_label_data, list) and len(sub_label_data) == 2:
            sub_label_name, confidence = sub_label_data
            if confidence >= FRIGATE_FACE_THRESHOLD:
                has_face = True
                logger.info(f"Face detected: {sub_label_name} with confidence {confidence}, get the last frame of the camera")

        # Simple deduplication if needed, but for now we process what we get
        logger.info(f"Processing {event_type} event: {event_id} (has_face: {has_face})")

        if has_face:
            count = camera_person_counts.get(camera, 1)
            if count > 1:
                decision = f"Person count for camera '{camera}' is {count} (> 1). Skipping storage of new face embedding for event {event_id} to avoid contamination."
                log_decision_wrapper(decision)
                return


        logger.info(f"Fetching latest frame for camera {camera} (event: {event_id})")
        
        try:
            image_content, latest_frame_time, header_obj_data, all_objects = fetch_latest_snapshot_wrapper(camera, event_id)
            if not image_content:
                logger.warning(f"Failed to fetch latest frame for camera {camera}")
                return

            if not header_obj_data:
                logger.warning(f"Event {event_id} not found in latest frame headers for camera {camera}. Skipping frame.")
                return

            # Validate frame time consistency between headers
            obj_frame_time = header_obj_data.get('frame_time')

            try:
                obj_frame_time = float(obj_frame_time) if obj_frame_time is not None else None
            except (TypeError, ValueError):
                obj_frame_time = None

            if latest_frame_time is None:
                logger.warning(f"Missing x-frigate-frame-time header for event {event_id}. Skipping frame.")
                return

            if obj_frame_time is None:
                logger.warning(f"Missing frame_time in header object for event {event_id}. Skipping frame.")
                return

            if abs(obj_frame_time - latest_frame_time) > 1e-6:
                logger.warning(
                    f"Frame time mismatch for event {event_id}: header object frame_time {obj_frame_time} "
                    f"!= x-frigate-frame-time {latest_frame_time}. Skipping frame."
                )
                return

            # Check other tracked objects for person and overlap
            current_box = header_obj_data.get('box')
            if current_box and len(current_box) == 4:
                for other_id, other_obj in all_objects.items():
                    if other_id == event_id:
                        continue
                    
                    if other_obj.get('label') != 'person':
                        continue

                    # Check frame_time of other person
                    other_frame_time = other_obj.get('frame_time')
                    try:
                        other_frame_time = float(other_frame_time) if other_frame_time is not None else None
                    except (TypeError, ValueError):
                        other_frame_time = None

                    # If other person has different frame_time, skip
                    if other_frame_time is not None and abs(other_frame_time - latest_frame_time) > 1e-6:
                        logger.info(f"Skipping frame for event {event_id}: other person {other_id} has different frame_time {other_frame_time} (expected {latest_frame_time})")
                        return

                    # Check for overlap
                    other_box = other_obj.get('box')
                    if other_box and len(other_box) == 4:
                        # [x1, y1, x2, y2]
                        ix1 = max(current_box[0], other_box[0])
                        iy1 = max(current_box[1], other_box[1])
                        ix2 = min(current_box[2], other_box[2])
                        iy2 = min(current_box[3], other_box[3])
                        
                        if ix1 < ix2 and iy1 < iy2:
                            intersection_area = (ix2 - ix1) * (iy2 - iy1)
                            # Simple overlap check: if there is any intersection
                            if intersection_area > 0:
                                logger.info(f"Skipping frame for event {event_id}: overlapped with other person {other_id}")
                                return


            # Process event information from x-frigate-objects
            header_label = header_obj_data.get('label')
            if header_label != 'person':
                logger.warning(f"Event {event_id} in headers is not a person ({header_label}). Skipping frame.")
                return

            header_sub_label_data = header_obj_data.get('sub_label')
            header_has_face = False
            header_sub_label_name = None
            header_confidence = 0.0
            header_current_zone = None
            
            if isinstance(header_sub_label_data, list) and len(header_sub_label_data) == 2:
                header_sub_label_name, header_confidence = header_sub_label_data
                if header_confidence >= FRIGATE_FACE_THRESHOLD:
                    header_has_face = True

            header_current_zones = header_obj_data.get('current_zones')
            if isinstance(header_current_zones, list) and header_current_zones:
                header_current_zone = header_current_zones[0]
            elif isinstance(header_current_zones, str) and header_current_zones:
                header_current_zone = header_current_zones

            if has_face:
                tracking_id = f"{event_id}_face"
            else:
                tracking_id = f"{event_id}_rec"

            # Check if this frame time was already processed for this event/tracking_id
            if latest_frame_time and store.is_snapshot_processed(tracking_id, latest_frame_time):
                decision = f"Latest snapshot for {event_id} ({tracking_id}) at {latest_frame_time} already processed. Skipping."
                log_decision_wrapper(decision)
                return

            if store.is_image_processed(image_content):
                decision = f"Image for event {event_id} already processed. Skipping."
                log_decision_wrapper(decision)
                return

            nparr = np.frombuffer(image_content, np.uint8)
            full_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if full_image is None:
                decision = f"Failed to decode image for event {event_id}"
                log_decision_wrapper(decision, level="warning")
                return

            # Update best score and face flag
            event_state['score'] = max(header_confidence, prev_best)
            event_state['has_valid_face'] = prev_has_face or header_has_face

            if header_has_face:
                event_state['last_update_time'] = time.time()

            logger.debug(f"Full image dimensions - Width: {full_image.shape[1]}, Height: {full_image.shape[0]}")

            # Use box from header - MUST be available
            effective_box = header_obj_data.get('box')

            if not effective_box or len(effective_box) != 4:
                logger.warning(f"No valid box information in headers for event {event_id}. Skipping frame.")
                return

            # Manual cropping based on the box [x1, y1, x2, y2]
            try:
                h, w = full_image.shape[:2]
                bx1, by1, bx2, by2 = effective_box
                
                x1 = max(0, int(bx1))
                y1 = max(0, int(by1))
                x2 = min(w, int(bx2))
                y2 = min(h, int(by2))
                
                if x2 <= x1 or y2 <= y1:
                    logger.warning(f"Invalid crop dimensions for event {event_id}: {x1},{y1},{x2},{y2}. Skipping frame.")
                    return

                image = full_image[y1:y2, x1:x2]
                logger.debug(f"Cropped image dimensions: {image.shape[1]}x{image.shape[0]} from box {effective_box}")
                
                # Save the latest snapshot for debug if not already processed
                if latest_frame_time and not store.is_debug_snapshot_processed(event_id, latest_frame_time):
                    # Use score from the header object data as probability
                    prob = header_obj_data.get('score')
                    save_snapshot_debug_image(full_image, image, event_id, latest_frame_time, probability=prob, camera=camera)
                    store.processed_debug_snapshots.setdefault(event_id, []).append(latest_frame_time)
                    store.save_to_disk()
                elif latest_frame_time:
                    logger.debug(f"Debug latest snapshot for event {event_id} at {latest_frame_time} already saved. Skipping.")

            except Exception as e:
                logger.error(f"Error cropping image for event {event_id}: {e}")
                return

            # Record that we processed this snapshot frame time
            if latest_frame_time:
                store.processed_snapshots.setdefault(tracking_id, []).append(latest_frame_time)
                # store.save_to_disk() # Moved to finally or periodic? Let's keep it for now but call save_to_disk less often if performance is an issue.
                store.save_to_disk()

            # Convert to RGB for PIL/Torch
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            
            embedding = embedder.get_embedding(pil_image)

            if header_has_face:
                occurrence_time = latest_frame_time or time.time()
                update_person_occurrence(
                    header_sub_label_name,
                    camera,
                    occurrence_time,
                    source="frigate_face",
                    confidence=header_confidence,
                    current_zone=header_current_zone,
                )
                if store.add(embedding, header_sub_label_name, image=image, confidence=header_confidence, camera=camera):
                    decision = f"Face detected in header (confidence >= {FRIGATE_FACE_THRESHOLD}). Stored embedding for event {event_id} (sub_label: {header_sub_label_name})."
                    save_debug_image(image, header_sub_label_name, header_confidence, event_id, camera=camera)
                else:
                    decision = f"Face detected in header (confidence >= {FRIGATE_FACE_THRESHOLD}), but embedding was too similar to existing one. Not stored for event {event_id}."
            else:
                match = store.find_match(embedding, threshold=MATCH_THRESHOLD)
                if match is not None:
                    match_score, matched_label, matched_entry = match
                    decision = f"No face in header. Matched previous embedding (score: {match_score:.2f}, sub_label: {matched_label}) for event {event_id}."
                    # set_frigate_sub_label(event_id, matched_label, float(match_score), camera=camera)
                    save_comparison_debug_image(image, matched_entry, float(match_score), event_id, camera=camera)
                    occurrence_time = latest_frame_time or time.time()
                    update_person_occurrence(
                        matched_label,
                        camera,
                        occurrence_time,
                        source="embedding_match",
                        confidence=match_score,
                        current_zone=header_current_zone,
                    )
                    event_state['last_update_time'] = time.time()
                else:
                    decision = f"No face in header. No match found for event {event_id}."
            
            log_decision_wrapper(decision)

        except Exception as e:
            logger.error(f"Error processing latest snapshot for event {event_id}: {e}", exc_info=True)

    except Exception as e:
        logger.error(f"Error processing message: {e}", exc_info=True)
    finally:
        if event_type == 'end' and event_id:
            best_event_scores.pop(event_id, None)
            # Also clean up snapshot tracking for the ended event
            if event_id in store.processed_snapshots:
                store.processed_snapshots.pop(event_id)
            if event_id in store.processed_debug_snapshots:
                store.processed_debug_snapshots.pop(event_id)
            if f"{event_id}_rec" in store.processed_snapshots:
                store.processed_snapshots.pop(f"{event_id}_rec")
            if f"{event_id}_face" in store.processed_snapshots:
                store.processed_snapshots.pop(f"{event_id}_face")
            store.save_to_disk()

def main():
    global embedder, store
    
    # Initialize components
    embedder = create_embedder(
        EMBEDDER_MODEL_NAME,
        osnet_weights_path=MODEL_WEIGHTS_PATH,
        resnet50_ibn_a_weights_path=RESNET50_IBN_A_WEIGHTS_PATH,
    )
    
    store = EmbeddingStore(STORAGE_FILE, embedder)
    
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message

    if MQTT_USER and MQTT_PASSWORD:
        client.username_pw_set(MQTT_USER, MQTT_PASSWORD)

    logger.info(f"Connecting to MQTT broker {MQTT_BROKER}:{MQTT_PORT}...")
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        logger.info("Stopping...")
        client.disconnect()

if __name__ == "__main__":
    main()
