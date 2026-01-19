import os
import json
from typing import List, Dict
import numpy as np
import faiss
 
class VectorStore:
    """
    Manages FAISS index & metadata per document index_name.
    Stores:
      - index.faiss (FAISS binary)
      - meta.json (list of chunk dicts)
      - embedder.json (embedding model metadata)
    """
    def __init__(self, base_dir: str = "vector_stores"):
        self.base_dir = base_dir
        os.makedirs(self.base_dir, exist_ok=True)
 
    def _paths(self, index_name: str) -> Dict[str, str]:
        idx_dir = os.path.join(self.base_dir, index_name)
        os.makedirs(idx_dir, exist_ok=True)
        return {
            "dir": idx_dir,
            "faiss": os.path.join(idx_dir, "index.faiss"),
            "meta": os.path.join(idx_dir, "meta.json"),
            "embedder": os.path.join(idx_dir, "embedder.json")
        }
 
    def list_indexes(self) -> List[str]:
        return [d for d in os.listdir(self.base_dir) if os.path.isdir(os.path.join(self.base_dir, d))]
 
    def save(self, index_name: str, faiss_index, metadata: List[Dict], embedder_name: str):
        paths = self._paths(index_name)
        faiss.write_index(faiss_index, paths["faiss"])
        with open(paths["meta"], "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        with open(paths["embedder"], "w", encoding="utf-8") as f:
            json.dump({"embedding_model": embedder_name}, f)
 
    def load(self, index_name: str):
        paths = self._paths(index_name)
        if not os.path.exists(paths["faiss"]) or not os.path.exists(paths["meta"]):
            raise FileNotFoundError(f"Index '{index_name}' not found or incomplete.")
        index = faiss.read_index(paths["faiss"])
        with open(paths["meta"], "r", encoding="utf-8") as f:
            meta = json.load(f)
        with open(paths["embedder"], "r", encoding="utf-8") as f:
            emb_meta = json.load(f)
        return index, meta, emb_meta
 
    def build_index(self, embeddings: np.ndarray):
        """
        Build a simple L2 index (IndexFlatL2). For cosine similarity you can normalize vectors.
        """
        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)
        return index
 
    def search(self, index, query_emb: np.ndarray, top_k: int = 4):
        query = query_emb.reshape(1, -1)
        distances, indices = index.search(query, top_k)
        return distances[0], indices[0]