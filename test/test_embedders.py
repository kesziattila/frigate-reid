import os
import unittest
from PIL import Image
import numpy as np
from embedders.factory import create_embedder

class TestEmbedders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.faces_dir = 'test/faces'
        cls.images = {}
        for filename in os.listdir(cls.faces_dir):
            if filename.endswith('.jpg'):
                name = filename.split('_')[0]
                if name not in cls.images:
                    cls.images[name] = []
                cls.images[name].append(os.path.join(cls.faces_dir, filename))
        
        # We need at least 2 people and 2 images per person for a meaningful test
        assert len(cls.images) >= 2, "Need at least 2 different people in test/faces"
        for name, paths in cls.images.items():
            assert len(paths) >= 1, f"Need at least 1 image for {name}"

    def calculate_similarities(self, embedder):
        embeddings = {}
        paths_by_name = {}
        for name, paths in self.images.items():
            embeddings[name] = []
            paths_by_name[name] = []
            for path in paths:
                with Image.open(path) as img:
                    emb = embedder.get_embedding(img)
                    embeddings[name].append(emb)
                    paths_by_name[name].append(path)
        
        intra_results = [] # list of (sim, path1, path2)
        inter_results = [] # list of (sim, path1, path2)

        names = list(embeddings.keys())
        for i, name1 in enumerate(names):
            # Intra-class (same person)
            person_embs = embeddings[name1]
            person_paths = paths_by_name[name1]
            for j in range(len(person_embs)):
                for k in range(j + 1, len(person_embs)):
                    # Sim with query expansion (as done in main.py)
                    best_score = embedder.compute_similarity(person_embs[j], person_embs[k])
                    
                    other_embs = [emb for idx, emb in enumerate(person_embs) if idx != j and idx != k]
                    sim = embedder.refine_similarity(person_embs[j], best_score, other_embs)
                        
                    intra_results.append((sim, person_paths[j], person_paths[k]))
            
            # Inter-class (different person)
            for name2 in names[i+1:]:
                other_embs_person2 = embeddings[name2]
                other_paths_person2 = paths_by_name[name2]
                for j, emb1 in enumerate(person_embs):
                    for k, emb2 in enumerate(other_embs_person2):
                        # Sim with query expansion (as done in main.py)
                        best_score = embedder.compute_similarity(emb1, emb2)
                        
                        # Verify against other embeddings of the "matched" person (name2)
                        other_embs_refined = [emb for idx, emb in enumerate(other_embs_person2) if idx != k]
                        sim = embedder.refine_similarity(emb1, best_score, other_embs_refined)
                            
                        inter_results.append((sim, person_paths[j], other_paths_person2[k]))
        
        return intra_results, inter_results

    def run_embedder_test(self, model_name, weights_path=None, is_distance=False):
        print(f"\nTesting {model_name} (weights: {weights_path})...")
        try:
            embedder = create_embedder(model_name=model_name, osnet_weights_path=weights_path, resnet50_ibn_a_weights_path=weights_path)
        except Exception as e:
            self.fail(f"Failed to create embedder {model_name}: {e}")

        intra_results, inter_results = self.calculate_similarities(embedder)
        
        intra_sims = [r[0] for r in intra_results]
        inter_sims = [r[0] for r in inter_results]
        
        avg_intra = np.mean(intra_sims) if intra_sims else 0
        avg_inter = np.mean(inter_sims) if inter_sims else 0
        
        if is_distance:
            print(f"  Average intra-person distance: {avg_intra:.4f}")
            print(f"  Average inter-person distance: {avg_inter:.4f}")
            print(f"  Gap: {avg_inter - avg_intra:.4f}")
            
            failing_inter = [r for r in inter_results if r[0] < avg_intra]
            print(f"  Inter-person pairs with distance < average intra-person distance ({avg_intra:.4f}): {len(failing_inter)}")
            for sim, p1, p2 in failing_inter[:10]:
                print(f"    {sim:.4f}: {os.path.basename(p1)} - {os.path.basename(p2)}")

            self.assertLess(avg_intra, avg_inter, f"Intra-person distance ({avg_intra}) should be less than inter-person distance ({avg_inter})")
        else:
            print(f"  Average intra-person similarity: {avg_intra:.4f}")
            print(f"  Average inter-person similarity: {avg_inter:.4f}")
            print(f"  Gap: {avg_intra - avg_inter:.4f}")
            
            failing_inter = [r for r in inter_results if r[0] > avg_intra]
            print(f"  Inter-person pairs with similarity > average intra-person similarity ({avg_intra:.4f}): {len(failing_inter)}")
            for sim, p1, p2 in failing_inter[:10]:
                print(f"    {sim:.4f}: {os.path.basename(p1)} - {os.path.basename(p2)}")

            failing_intra = [r for r in intra_results if r[0] < avg_inter]
            print(f"  Intra-person pairs with similarity < average inter-person similarity ({avg_inter:.4f}): {len(failing_intra)}")

            self.assertGreater(avg_intra, avg_inter, f"Intra-person similarity ({avg_intra}) should be greater than inter-person similarity ({avg_inter})")

    def test_osnet(self):
        # Using default weights or looking for local .pth
        weights = "osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth"
        if not os.path.exists(weights):
            weights = None
        self.run_embedder_test("osnet_ain_x1_0", weights, is_distance=False)

    def test_osnet_ibn(self):
        weights = "osnet_ibn_x1_0_msmt17.pth"
        if os.path.exists(weights):
            self.run_embedder_test("osnet_ibn_x1_0", weights, is_distance=False)
        else:
            self.skipTest("osnet_ibn_x1_0_msmt17.pth not found")

    def test_resnet_ibn_bot(self):
        weights = "msmt_bot_R50-ibn.pth"
        if os.path.exists(weights):
            self.run_embedder_test("resnet50_ibn_a", weights, is_distance=False)
        else:
            self.skipTest("msmt_bot_R50-ibn.pth not found")

    def test_resnet_ibn_msmt(self):
        weights = "msmt_agw_R50-ibn.pth"
        if os.path.exists(weights):
            self.run_embedder_test("resnet50_ibn_a", weights, is_distance=False)
        else:
            self.skipTest("msmt_agw_R50-ibn.pth not found")

    def test_resnet_ibn_standard(self):
        weights = "r50_ibn_a.pth"
        if os.path.exists(weights):
            self.run_embedder_test("resnet50_ibn_a", weights, is_distance=False)
        else:
            self.skipTest("r50_ibn_a.pth not found")

    def test_osnet_384(self):
        weights = "osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth"
        if os.path.exists(weights):
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.Resize((384, 128)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            embedder = create_embedder("osnet_ain_x1_0", weights)
            embedder.transform = transform
            
            self.run_embedder_test("osnet_ain_x1_0", weights, is_distance=False)

    def test_dinov2_s(self):
        self.run_embedder_test("dinov2_vits14", is_distance=False)

    def test_dinov2_b(self):
        self.run_embedder_test("dinov2_vitb14", is_distance=False)

    def test_resnet_384(self):
        msmt17_weights = "resnet50_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth"
        if os.path.exists(msmt17_weights):
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.Resize((384, 128)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            embedder = create_embedder("resnet50", msmt17_weights)
            embedder.transform = transform
            
            intra_results, inter_results = self.calculate_similarities(embedder)
            intra_sims = [r[0] for r in intra_results]
            inter_sims = [r[0] for r in inter_results]
            avg_intra = np.mean(intra_sims) if intra_sims else 0
            avg_inter = np.mean(inter_sims) if inter_sims else 0
            print(f"ResNet50 384x128: Intra={avg_intra:.4f}, Inter={avg_inter:.4f}, Gap={avg_intra-avg_inter:.4f}")
        # We prefer resnet50_msmt17... if it exists as it is tuned for ReID
        msmt17_weights = "resnet50_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth"
        ibn_weights = "r50_ibn_a.pth"
        
        if os.path.exists(msmt17_weights):
            weights = msmt17_weights
            model_name = "resnet50"
        elif os.path.exists(ibn_weights):
            weights = ibn_weights
            model_name = "resnet50_ibn_a"
        else:
            weights = None
            model_name = "resnet50"

        self.run_embedder_test(model_name, weights, is_distance=False)

if __name__ == '__main__':
    unittest.main()
