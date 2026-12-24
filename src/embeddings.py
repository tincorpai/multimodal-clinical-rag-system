"""Shared BiomedCLIP embedding space: normalized text and image vectors."""
from pathlib import Path
import numpy as np

MODEL_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

class Embedder:
    def __init__(self, device=None):
        import torch
        import open_clip
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(MODEL_ID)
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(MODEL_ID)

    def _normalized(self, x):
        return self.torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy()

    def text(self, texts, batch=32):
        result = []
        with self.torch.inference_mode():
            for i in range(0,len(texts),batch):
                tokens = self.tokenizer(list(texts[i:i+batch]), context_length=256).to(self.device)
                result.append(self._normalized(self.model.encode_text(tokens)))
        return np.concatenate(result)

    def images(self, paths, batch=16):
        from PIL import Image
        result = []
        with self.torch.inference_mode():
            for i in range(0,len(paths),batch):
                tensors = []
                for path in paths[i:i+batch]:
                    with Image.open(path) as image:
                        tensors.append(self.preprocess(image.convert("RGB")))
                x = self.torch.stack(tensors).to(self.device)
                result.append(self._normalized(self.model.encode_image(x)))
        return np.concatenate(result)

def embed_manifest(df, embedder, root="data", output="artifacts"):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    text = embedder.text(df.caption.tolist())
    image = embedder.images([Path(root)/p for p in df.image_path])
    assert image.shape == text.shape
    assert np.isfinite(image).all() and np.isfinite(text).all()
    np.savez_compressed(output/"embeddings.npz", image=image, text=text,
                        ids=df.image_id.to_numpy(dtype=str))
    return image, text

def load_embeddings(df, output="artifacts"):
    with np.load(Path(output)/"embeddings.npz", allow_pickle=False) as f:
        assert np.array_equal(f["ids"], df.image_id.to_numpy(dtype=str)), "Manifest/vector mismatch"
        return f["image"], f["text"]
