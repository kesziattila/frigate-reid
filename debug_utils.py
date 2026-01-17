import cv2
import os
import time
import numpy as np
import logging
from PIL import Image
from datetime import datetime
from config import DEBUG_SAVE_IMAGES, DEBUG_SAVE_HEADERS, DEBUG_DIR

logger = logging.getLogger(__name__)

def _save_with_exif(image_cv, path, camera=None):
    """Save OpenCV image as JPG with EXIF metadata using PIL."""
    try:
        # Convert BGR (OpenCV) to RGB (PIL)
        image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(image_rgb)
        
        exif = pil_img.getexif()
        # 306 = DateTime
        # 271 = Make (using for camera name)
        now_str = datetime.now().strftime("%Y:%m:%d %H:%M:%S")
        exif[306] = now_str
        if camera:
            exif[271] = str(camera)
            
        pil_img.save(path, exif=exif, quality=95)
    except Exception as e:
        logger.error(f"Failed to save image with EXIF to {path}: {e}")
        # Fallback to standard save if PIL fails
        cv2.imwrite(path, image_cv)

def save_debug_image(image, sub_label, confidence, event_id, camera=None):
    """Save an image with sub-label and confidence text."""
    if not DEBUG_SAVE_IMAGES:
        return
    debug_dir = DEBUG_DIR
    os.makedirs(debug_dir, exist_ok=True)
    
    img_copy = image.copy()
    text = f"{sub_label} ({confidence:.2f})"
    
    # Simple text drawing
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img_copy, text, (10, 30), font, 1, (0, 255, 0), 2, cv2.LINE_AA)
    
    filename = f"{event_id}_face_{int(time.time())}.jpg"
    path = os.path.join(debug_dir, filename)
    _save_with_exif(img_copy, path, camera)
    logger.info(f"Saved debug image to {path}")

def save_comparison_debug_image(current_image, match_data, match_confidence, event_id, camera=None):
    """Save a side-by-side comparison of original(s) and current matched image."""
    if not DEBUG_SAVE_IMAGES:
        return
    debug_dir = DEBUG_DIR
    os.makedirs(debug_dir, exist_ok=True)
    
    if isinstance(match_data, tuple):
        best_entry, used_others = match_data
    else:
        best_entry = match_data
        used_others = []

    sub_label = best_entry.get('sub_label')
    
    # Collect all images for the left side
    left_images = []
    
    # 1. The best matching entry
    path = best_entry.get('image_path')
    if path and os.path.exists(path):
        img = cv2.imread(path)
        if img is not None:
            left_images.append((img, best_entry.get('confidence'), "Best"))

    # 2. Top "other" entries used for refinement
    for i, entry in enumerate(used_others):
        path = entry.get('image_path')
        if path and os.path.exists(path):
            img = cv2.imread(path)
            if img is not None:
                left_images.append((img, entry.get('confidence'), f"Ref {i+1}"))

    if not left_images:
        logger.warning(f"No original images found for {sub_label}. Saving single image.")
        save_debug_image(current_image, sub_label, match_confidence, event_id, camera=camera)
        return

    # Resize images to have same height
    h2, w2 = current_image.shape[:2]
    target_h = h2 # Use current image height as baseline
    
    processed_left = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    for img, conf, label in left_images:
        h, w = img.shape[:2]
        scaled = cv2.resize(img, (int(w * target_h / h), target_h))
        
        # Draw info
        text_conf = f"{label}: {conf:.2f}" if conf is not None else label
        cv2.putText(scaled, text_conf, (10, 30), font, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(scaled, sub_label, (10, 60), font, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        processed_left.append(scaled)

    # Prepare current image
    current_img_scaled = current_image.copy()
    text_match = f"Match: {match_confidence:.2f}"
    cv2.putText(current_img_scaled, text_match, (10, 30), font, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(current_img_scaled, sub_label, (10, 60), font, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

    # Combine all left images and the current image
    all_imgs = processed_left + [current_img_scaled]
    combined = np.hstack(all_imgs)
    
    filename = f"{event_id}_match_{int(time.time())}.jpg"
    path = os.path.join(debug_dir, filename)
    _save_with_exif(combined, path, camera)
    logger.info(f"Saved comparison debug image with {len(processed_left)} references to {path}")

def save_snapshot_debug_image(full_image, cropped_image, event_id, frame_time, probability=None, camera=None):
    """Save the full snapshot and the cropped object for debug purposes."""
    if not DEBUG_SAVE_IMAGES:
        return
    debug_dir = os.path.join(DEBUG_DIR, "snapshots")
    os.makedirs(debug_dir, exist_ok=True)
    
    # Save full image
    full_filename = f"{event_id}_{frame_time}_full.jpg"
    full_path = os.path.join(debug_dir, full_filename)
    _save_with_exif(full_image, full_path, camera)
    
    # Save cropped image with probability in filename
    prob_suffix = f"_{probability:.2f}" if probability is not None else ""
    crop_filename = f"{event_id}_{frame_time}_crop{prob_suffix}.jpg"
    crop_path = os.path.join(debug_dir, crop_filename)
    _save_with_exif(cropped_image, crop_path, camera)
    
    logger.info(f"Saved snapshot debug images to {debug_dir} (event: {event_id}, prob: {probability})")

def save_header_debug(all_objects, event_id, frame_time):
    """Save the x-frigate-objects header to a JSON file for debug purposes."""
    if not DEBUG_SAVE_HEADERS:
        return
    debug_dir = os.path.join(DEBUG_DIR, "headers")
    os.makedirs(debug_dir, exist_ok=True)
    
    import json
    filename = f"{event_id}_{frame_time}_headers.json"
    path = os.path.join(debug_dir, filename)
    
    try:
        with open(path, 'w') as f:
            json.dump(all_objects, f, indent=2)
        logger.info(f"Saved header debug to {path}")
    except Exception as e:
        logger.error(f"Failed to save header debug to {path}: {e}")

def _format_occurrence_time(ts):
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
    except Exception:
        return str(ts)

def log_person_summary(camera_person_occurrences, max_age_seconds=60):
    """Log a summary per person with last zone and occurrence time, marking outdated entries."""
    if not camera_person_occurrences:
        logger.info("Persons summary -> none recorded yet.")
        return

    latest_info = {}
    for cam, persons in camera_person_occurrences.items():
        if not persons:
            continue
        for person, info in persons.items():
            if isinstance(info, dict):
                ts = info.get("last_seen")
                zone = info.get("current_zone")
                camera = cam
                source = info.get("source")
                conf = info.get("confidence")
            else:
                ts = info
                zone = None
                camera = cam
                source = None
                conf = None

            if ts is None:
                continue

            current = latest_info.get(person)
            if current is None or ts > current["last_seen"]:
                latest_info[person] = {
                    "last_seen": ts,
                    "zone": zone,
                    "camera": camera,
                    "source": source,
                    "confidence": conf,
                }

    if not latest_info:
        logger.info("Persons summary -> none recorded yet.")
        return

    now = time.time()
    parts = []
    for person, info in sorted(latest_info.items()):
        ts = info["last_seen"]
        zone = info.get("zone")
        camera = info.get("camera")
        source = info.get("source")
        conf = info.get("confidence")
        age = now - ts if ts is not None else None
        outdated = age is not None and age > max_age_seconds

        meta = []
        if zone:
            meta.append(f"zone: {zone}")
        if camera:
            meta.append(f"camera: {camera}")
        if source:
            meta.append(f"via: {source}")
        if conf is not None:
            meta.append(f"conf: {conf:.2f}")
        meta.append(f"last: {_format_occurrence_time(ts)}")
        if outdated:
            meta.append("OUTDATED")

        parts.append(f"{person} ({'; '.join(meta)})")

    logger.info("Persons summary -> " + " | ".join(parts))

def log_person_camera_summary(camera_person_occurrences):
    """Log a summary of persons seen per camera and their last occurrence."""
    if not camera_person_occurrences:
        logger.info("Persons per camera -> none recorded yet.")
        return

    parts = []
    for cam, persons in sorted(camera_person_occurrences.items()):
        if not persons:
            parts.append(f"{cam}: none")
            continue

        person_parts = []
        for person, info in sorted(persons.items()):
            if isinstance(info, dict):
                ts = info.get("last_seen")
                source = info.get("source")
                conf = info.get("confidence")
                zone = info.get("current_zone")
            else:
                ts = info
                source = None
                conf = None
                zone = None

            meta = [f"last: {_format_occurrence_time(ts)}"]
            if source:
                meta.append(f"via: {source}")
            if conf is not None:
                meta.append(f"conf: {conf:.2f}")
            if zone:
                meta.append(f"zone: {zone}")

            person_parts.append(f"{person} ({'; '.join(meta)})")

        parts.append(f"{cam}: {', '.join(person_parts)}")

    logger.info("Persons per camera -> " + " | ".join(parts))

def log_decision(decision, camera_person_occurrences, level="info"):
    log_fn = logger.info if level != "warning" else logger.warning
    log_fn(f"DECISION: {decision}")
    log_person_camera_summary(camera_person_occurrences)
    log_person_summary(camera_person_occurrences)
