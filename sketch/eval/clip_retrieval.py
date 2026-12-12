"""Direct text-to-gallery retrieval with an open CLIP model (baseline B1: no face is drawn).

Weights come from the Hugging Face hub through open_clip; the model name and pretrained tag are recorded
with every result. Embeddings are cached as .npy files keyed by model and gallery photo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_MODEL = ("ViT-B-16", "laion2b_s34b_b88k")


class Clip:
    def __init__(self, model: str = DEFAULT_MODEL[0], pretrained: str = DEFAULT_MODEL[1], device: str = "cpu"):
        import open_clip
        import torch

        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        self.model.eval().to(device)
        self.tokenizer = open_clip.get_tokenizer(model)
        self.device, self.name = device, f"{model}/{pretrained}"

    def encode_text(self, texts: list[str], batch: int = 64) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch):
                tok = self.tokenizer(texts[i:i + batch]).to(self.device)   # truncated at 77 tokens
                e = self.model.encode_text(tok)
                out.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def encode_images(self, paths: list[Path], cache_dir: Path | None = None, batch: int = 32) -> np.ndarray:
        from PIL import Image

        tag = self.name.replace("/", "__")
        embs: list[np.ndarray | None] = [None] * len(paths)
        todo = []
        for i, p in enumerate(paths):
            c = cache_dir / tag / f"{Path(p).stem}.npy" if cache_dir else None
            if c is not None and c.exists():
                embs[i] = np.load(c)
            else:
                todo.append(i)
        with self.torch.no_grad():
            for j in range(0, len(todo), batch):
                ids = todo[j:j + batch]
                x = self.torch.stack([self.preprocess(Image.open(paths[i]).convert("RGB")) for i in ids])
                e = self.model.encode_image(x.to(self.device))
                e = (e / e.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
                for i, v in zip(ids, e):
                    embs[i] = v
                    if cache_dir:
                        c = cache_dir / tag / f"{Path(paths[i]).stem}.npy"
                        c.parent.mkdir(parents=True, exist_ok=True)
                        np.save(c, v)
        return np.stack(embs)
