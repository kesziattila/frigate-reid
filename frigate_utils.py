import json
import logging
import requests

logger = logging.getLogger(__name__)

def set_frigate_sub_label(frigate_url, event_id, sub_label, score=None, camera=None):
    """Set the sub_label for a Frigate event via API."""
    url = f"{frigate_url}/api/events/{event_id}/sub_label"
    data = {
        "sub_label": sub_label,
    }
    if score is not None:
        data["score"] = score
    
    try:
        response = requests.post(url, json=data, timeout=5)
        if response.status_code == 200:
            logger.info(f"Successfully set sub_label '{sub_label}' for event {event_id}")
        else:
            logger.error(f"Failed to set sub_label for event {event_id}: {response.text}")
    except Exception as e:
        logger.error(f"Error calling Frigate API: {e}")

def fetch_latest_snapshot(frigate_url, camera, event_id):
    """Fetch the latest snapshot for a camera and extract frame time and object data from headers."""
    url = f"{frigate_url}/api/{camera}/latest.png?bbox=1&timestamp=1"
    
    try:
        response = requests.get(url, timeout=5)
        if response.status_code != 200:
            return None, None, None
            
        frame_time = response.headers.get('x-frigate-frame-time')
        if frame_time:
            try:
                frame_time = float(frame_time)
            except ValueError:
                frame_time = None
                
        obj_data = None
        all_objects = {}
        objects_str = response.headers.get('x-frigate-objects')
        if objects_str:
            try:
                all_objects = json.loads(objects_str)
                if event_id in all_objects:
                    obj_data = all_objects[event_id]
                else:
                    logger.debug(f"Event {event_id} not found in x-frigate-objects header")
            except Exception as e:
                logger.warning(f"Error parsing x-frigate-objects header: {e}")
                
        return response.content, frame_time, obj_data, all_objects
    except Exception as e:
        logger.error(f"Error fetching latest snapshot for camera {camera}: {e}")
        return None, None, None, {}
