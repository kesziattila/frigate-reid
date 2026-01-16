import os
import json
import time
import paho.mqtt.client as mqtt

MQTT_BROKER = os.getenv("MQTT_BROKER", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "frigate/events")
MQTT_USER = os.getenv("MQTT_USER", "frigate")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD", "your_password")

def simulate_event(event_id, frame_time, event_type="update", camera="test_camera", has_face=False):
    after_data = {
        "id": event_id,
        "label": "person",
        "camera": camera,
        "frame_time": frame_time,
        "snapshot": {"frame_time": frame_time - 10} # "best" snapshot is older
    }
    if has_face:
        after_data["sub_label"] = ["PersonName", 0.95]
    
    payload = {
        "before": {"id": event_id, "camera": camera},
        "after": after_data,
        "type": event_type
    }
    return json.dumps(payload)

def main():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    
    if MQTT_USER and MQTT_PASSWORD:
        client.username_pw_set(MQTT_USER, MQTT_PASSWORD)

    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    
    event_id = "test_snapshot_types"
    t = time.time()

    print("Step 0: Set person count to 1")
    client.publish("frigate/test_camera/person", "1")
    time.sleep(1)

    print(f"Step 1: Sending event with face (should use SNAPSHOT frame_time {t-10})")
    payload = simulate_event(event_id, t, has_face=True)
    client.publish(MQTT_TOPIC, payload)
    time.sleep(2)

    print(f"Step 2: Sending event NO face (should use RECORDINGS frame_time {t+1})")
    payload = simulate_event(event_id, t+1, has_face=False)
    client.publish(MQTT_TOPIC, payload)
    time.sleep(2)

    print(f"Step 3: Sending event NO face SAME frame_time {t+1} (should be SKIPPED by _rec tracker)")
    client.publish(MQTT_TOPIC, payload)
    time.sleep(2)

    print(f"Step 4: Sending 'end' event to clear tracking")
    payload = simulate_event(event_id, t+1, event_type="end")
    client.publish(MQTT_TOPIC, payload)
    time.sleep(1)

    print("Published test events.")
    client.disconnect()

if __name__ == "__main__":
    camera = "test_camera"
    main()
