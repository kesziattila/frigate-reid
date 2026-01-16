import os
import json
import time
import paho.mqtt.client as mqtt

MQTT_BROKER = os.getenv("MQTT_BROKER", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "frigate/events")
MQTT_USER = os.getenv("MQTT_USER")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")

def simulate_event(event_id, label="person", sub_label=None, event_type="update", camera="test_camera", box=None, snapshot_box=None, has_snapshot=True):
    if box is None:
        box = [100, 100, 300, 500]  # Default box [x1, y1, x2, y2]
    
    after_data = {"id": event_id, "label": label, "sub_label": sub_label, "camera": camera, "box": box, "has_snapshot": has_snapshot}
    if snapshot_box:
        after_data["snapshot"] = {"box": snapshot_box}
        
    payload = {
        "before": {"id": event_id, "label": label, "sub_label": sub_label, "camera": camera, "box": box, "has_snapshot": has_snapshot},
        "after": after_data,
        "type": event_type
    }
    return json.dumps(payload)

def main():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    
    if MQTT_USER and MQTT_PASSWORD:
        client.username_pw_set(MQTT_USER, MQTT_PASSWORD)

    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    
    print("Simulating event with has_snapshot=False - should be SKIPPED...")
    event_payload = simulate_event("test_event_no_snapshot", has_snapshot=False)
    client.publish(MQTT_TOPIC, event_payload)
    
    time.sleep(1)

    print("Simulating event with face sub_label (high confidence) - should be SKIPPED for storage (count is 2)...")
    event_payload = simulate_event("test_event_face_hi_skipped", sub_label=["Virág", 0.95], camera="living_room")
    client.publish(MQTT_TOPIC, event_payload)
    
    time.sleep(1)

    print("Simulating event WITHOUT face sub_label, but with count 2 - should be PROCESSED for matching...")
    event_payload = simulate_event("test_event_no_face_count_2", sub_label=None, camera="living_room")
    client.publish(MQTT_TOPIC, event_payload)

    time.sleep(1)

    print("Setting person count for 'living_room' to 1...")
    client.publish("frigate/living_room/person", "1")
    time.sleep(1)

    print("Simulating event with face sub_label (high confidence) - should be PROCESSED...")
    event_payload = simulate_event("test_event_face_hi", sub_label=["Virág", 0.95], camera="living_room")
    client.publish(MQTT_TOPIC, event_payload)
    
    time.sleep(1)

    print("Setting person count for 'living_room' to 2...")
    client.publish("frigate/living_room/person", "2")
    time.sleep(1)

    print("Simulating event with face sub_label (low confidence) - should be SKIPPED...")
    event_payload = simulate_event("test_event_face_lo", sub_label=["Virág", 0.85], camera="living_room")
    client.publish(MQTT_TOPIC, event_payload)
    
    time.sleep(1)
    
    print("Simulating event without face sub_label...")
    event_payload = simulate_event("test_event_no_face", sub_label=None)
    client.publish(MQTT_TOPIC, event_payload)
    
    time.sleep(1)

    print("Simulating event with high confidence sub_label (recursion prevention)...")
    # Using 1.0 score to simulate our own write-back
    event_payload = simulate_event("test_event_recursion", sub_label=["Virág", 1.0])
    client.publish(MQTT_TOPIC, event_payload)
    
    print("Simulating event with specific snapshot box...")
    # Root box is different from snapshot box
    event_payload = simulate_event("test_event_snapshot_box", box=[0, 0, 10, 10], snapshot_box=[150, 150, 350, 550])
    client.publish(MQTT_TOPIC, event_payload)
    
    time.sleep(1)

    print("Simulating MQTT snapshot message for debug...")
    with open("debug/test_snapshot.jpg", "wb") as f:
        # Create a dummy jpg content if it doesn't exist just for simulation
        f.write(b'\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01\x01\x00\x60\x00\x60\x00\x00\xFF\xDB\x00\x43\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\x09\x09\x08\x0A\x0C\x14\x0D\x0C\x0B\x0B\x0C\x19\x12\x13\x0F\x14\x1D\x1A\x1F\x1E\x1D\x1A\x1C\x1C\x20\x24\x2E\x27\x20\x22\x2C\x23\x1C\x1C\x28\x37\x29\x2C\x30\x31\x34\x34\x34\x1F\x27\x39\x3D\x38\x32\x3C\x2E\x33\x34\x32\xFF\xC0\x00\x0B\x08\x00\x01\x00\x01\x01\x01\x11\x00\xFF\xC4\x00\x14\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xFF\xC4\x00\x14\x10\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xFF\xDA\x00\x08\x01\x01\x00\x00\x3F\x00\x37\xFF\xD9')
    
    with open("debug/test_snapshot.jpg", "rb") as f:
        img_payload = f.read()
    client.publish("frigate/test3/person/snapshot", img_payload)
    
    time.sleep(1)

    print("Published events.")
    
    client.disconnect()

if __name__ == "__main__":
    main()
