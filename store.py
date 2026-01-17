import os
import json
import time
import hashlib
import numpy as np
import logging
from config import SNAPSHOTS_DIR

logger = logging.getLogger(__name__)

class EmbeddingStore:
    def __init__(self, storage_file, embedder):
        self.storage_file = storage_file
        self.embedder = embedder
        self.snapshots_dir = SNAPSHOTS_DIR
        os.makedirs(self.snapshots_dir, exist_ok=True)
        self.entries = []  # List of dicts: {'embedding': ..., 'sub_label': ..., 'image_path': ...}
        self.image_hashes = set()
        self.processed_snapshots = {}  # {event_id: frame_time}
        self.processed_debug_snapshots = {}  # {event_id: frame_time}
        self.load_from_disk()

    def save_to_disk(self):
        try:
            data = {
                'entries': [
                    {
                        'embedding': e['embedding'].tolist(),
                        'sub_label': e['sub_label'],
                        'confidence': e.get('confidence'),
                        'timestamp': e.get('timestamp', time.time()),
                        'image_path': e.get('image_path')
                    } for e in self.entries
                ],
                'image_hashes': list(self.image_hashes),
                'processed_snapshots': self.processed_snapshots,
                'processed_debug_snapshots': self.processed_debug_snapshots
            }
            with open(self.storage_file, 'w') as f:
                json.dump(data, f)
            logger.debug(f"Saved {len(self.entries)} embeddings to {self.storage_file}")
        except Exception as e:
            logger.error(f"Failed to save embeddings to {self.storage_file}: {e}")

    def load_from_disk(self):
        if not os.path.exists(self.storage_file):
            return
        try:
            with open(self.storage_file, 'r') as f:
                data = json.load(f)
                self.entries = [
                    {
                        'embedding': np.array(e['embedding']),
                        'sub_label': e['sub_label'],
                        'confidence': e.get('confidence'),
                        'timestamp': e.get('timestamp'),
                        'image_path': e.get('image_path')
                    } for e in data.get('entries', [])
                ]
                self.image_hashes = set(data.get('image_hashes', []))
                self.processed_snapshots = data.get('processed_snapshots', {})
                self.processed_debug_snapshots = data.get('processed_debug_snapshots', {})
            logger.info(f"Loaded {len(self.entries)} embeddings from {self.storage_file}")
        except Exception as e:
            logger.error(f"Failed to load embeddings from {self.storage_file}: {e}")

    def is_snapshot_processed(self, tracking_id, frame_time):
        processed = self.processed_snapshots.get(tracking_id, [])
        return frame_time in processed

    def is_debug_snapshot_processed(self, event_id, frame_time):
        processed = self.processed_debug_snapshots.get(event_id, [])
        return frame_time in processed

    def is_image_processed(self, image_bytes):
        h = hashlib.sha256(image_bytes).hexdigest()
        if h in self.image_hashes:
            return True
        self.image_hashes.add(h)
        return False

    def add(self, embedding, sub_label=None, image=None, confidence=None, camera=None):
        # Don't add if too similar to an existing one for the same label
        if sub_label:
            for entry in self.entries:
                if entry['sub_label'] == sub_label:
                    # Score embeddings
                    score = self.embedder.compute_similarity(embedding, entry['embedding'])
                    if score > 0.95: # Very similar
                        logger.debug(f"Embedding too similar (score: {score:.4f}) to existing one for {sub_label}. Skipping.")
                        return False

        image_path = None
        if image is not None:
            import cv2
            from PIL import Image
            from datetime import datetime
            filename = f"face_{sub_label}_{int(time.time() * 1000)}.jpg"
            image_path = os.path.join(self.snapshots_dir, filename)
            
            try:
                # Convert BGR (OpenCV) to RGB (PIL)
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(image_rgb)
                
                exif = pil_img.getexif()
                # 306 = DateTime, 271 = Make (using for camera)
                now_str = datetime.now().strftime("%Y:%m:%d %H:%M:%S")
                exif[306] = now_str
                if camera:
                    exif[271] = str(camera)
                
                pil_img.save(image_path, exif=exif, quality=95)
            except Exception as e:
                logger.error(f"Failed to save face image with EXIF to {image_path}: {e}")
                cv2.imwrite(image_path, image)

        self.entries.append({
            'embedding': embedding,
            'sub_label': sub_label,
            'confidence': confidence,
            'timestamp': time.time(),
            'image_path': image_path
        })
        
        # Keep only the last 10 embeddings per person to avoid infinite growth
        if sub_label:
            person_entries = [e for e in self.entries if e['sub_label'] == sub_label]
            if len(person_entries) > 10:
                # Sort by timestamp (oldest first)
                person_entries.sort(key=lambda x: x.get('timestamp', 0))
                to_remove = len(person_entries) - 10
                oldest_to_remove = person_entries[:to_remove]
                
                # Delete associated images
                for entry in oldest_to_remove:
                    if entry.get('image_path') and os.path.exists(entry['image_path']):
                        try:
                            os.remove(entry['image_path'])
                        except Exception as e:
                            logger.error(f"Failed to delete old image {entry['image_path']}: {e}")

                # Filter out the oldest entries from self.entries
                self.entries = [e for e in self.entries if not any(e is old for old in oldest_to_remove)]
                logger.info(f"Pruned {to_remove} old embeddings for sub_label: {sub_label}")

        logger.info(f"Added new embedding to memory (sub_label: {sub_label}). Total: {len(self.entries)}")
        self.save_to_disk()
        return True

    def find_match(self, embedding, threshold=0.7):
        if not self.entries:
            return None
        
        best_score = -1
        best_label = None
        best_entry = None
        mismatched_shapes = 0
        expected_shape = embedding.shape

        for entry in self.entries:
            stored_embedding = entry['embedding']
            if stored_embedding.shape != expected_shape:
                mismatched_shapes += 1
                continue

            # Use the embedder's compute_similarity method for consistency
            score = self.embedder.compute_similarity(embedding, stored_embedding)
            if score > best_score:
                best_score = score
                best_label = entry['sub_label']
                best_entry = entry

        # Query Expansion / Verification
        if best_entry and best_score > threshold:
            person_label = best_entry["sub_label"]
            other_entries = [entry for entry in self.entries 
                            if entry["sub_label"] == person_label and entry is not best_entry]
            other_embs = [entry["embedding"] for entry in other_entries]
            
            refined_score = self.embedder.refine_similarity(embedding, best_score, other_embs)
            
            if refined_score < threshold:
                logger.info("Match for %s refined: %.4f -> %.4f (rejected)", 
                            person_label, best_score, refined_score)
                return None
            
            # Find which "others" were used in refinement (the top 3) for debugging
            used_others = []
            if other_entries:
                scored_others = []
                for entry in other_entries:
                    s = self.embedder.compute_similarity(embedding, entry["embedding"])
                    scored_others.append((s, entry))
                scored_others.sort(key=lambda x: x[0], reverse=True)
                used_others = [x[1] for x in scored_others[:3]]

            if refined_score > 0:
                logger.info(f"Found match for embedding with refined score {refined_score}: {best_label}")

            return refined_score, best_label, (best_entry, used_others)

        if mismatched_shapes:
            logger.warning(
                f"Skipped {mismatched_shapes} stored embeddings due to shape mismatch. "
                f"Expected {expected_shape}, got different shapes."
            )

        return None
