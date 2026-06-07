# embedder.py — Batch protein embedding via ESM-2 or ProtT5
from __future__ import annotations
import torch, numpy as np
from typing import List, Literal
from tqdm import tqdm

ModelName = Literal["esm2_t33_650M_UR50D", "esm2_t36_3B_UR50D", "prot_t5_xl_uniref50"]

MAX_SEQ_LEN = 1022  # ESM-2 token limit (excluding BOS/EOS)

class ProteinEmbedder:
    def __init__(self, model_name: ModelName = "esm2_t33_650M_UR50D",
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 layer: int = -1):
        self.model_name = model_name
        self.device = device
        self.layer = layer
        self._load_model()

    def _load_model(self):
        if "esm" in self.model_name:
            import esm
            self.model, self.alphabet = esm.pretrained.load_model_and_alphabet(self.model_name)
            self.model = self.model.eval().to(self.device)
            self.batch_converter = self.alphabet.get_batch_converter()
            self.repr_layer = self.model.num_layers if self.layer == -1 else self.layer
            self._embed_fn = self._esm_embed
        elif "prot_t5" in self.model_name:
            from transformers import T5EncoderModel, T5Tokenizer
            self.tokenizer = T5Tokenizer.from_pretrained("Rostlab/prot_t5_xl_uniref50")
            self.model = T5EncoderModel.from_pretrained("Rostlab/prot_t5_xl_uniref50")
            self.model = self.model.eval().to(self.device)
            self._embed_fn = self._t5_embed
        print(f"Loaded {self.model_name} on {self.device}")

    def _esm_embed(self, seqs: List[str]) -> np.ndarray:
        data = [(f"seq{i}", s[:MAX_SEQ_LEN]) for i, s in enumerate(seqs)]
        _, _, tokens = self.batch_converter(data)
        tokens = tokens.to(self.device)
        with torch.no_grad():
            out = self.model(tokens, repr_layers=[self.repr_layer],
                             return_contacts=False)
        reps = out["representations"][self.repr_layer]
        # Mean-pool over sequence positions (excluding BOS/EOS)
        lengths = (tokens != self.model.alphabet.padding_idx).sum(dim=1) - 2
        pooled = []
        for i, l in enumerate(lengths):
            pooled.append(reps[i, 1:l+1].mean(dim=0).cpu().numpy())
        return np.stack(pooled)

    def _t5_embed(self, seqs: List[str]) -> np.ndarray:
        spaced = [" ".join(list(s[:MAX_SEQ_LEN])) for s in seqs]
        enc = self.tokenizer(spaced, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            out = self.model(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        embs = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
        return embs.cpu().numpy()

    def embed(self, seqs: List[str], batch_size: int = 32) -> np.ndarray:
        all_embs = []
        for i in tqdm(range(0, len(seqs), batch_size), desc="Embedding"):
            batch = seqs[i:i+batch_size]
            all_embs.append(self._embed_fn(batch))
        return np.concatenate(all_embs, axis=0).astype(np.float32)