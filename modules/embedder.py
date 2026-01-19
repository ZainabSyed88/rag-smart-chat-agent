from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
 
class EmbeddingClient:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
 
    def embed(self, texts: List[str]) -> np.ndarray:
        """
        Returns embeddings as a 2D numpy array of shape (len(texts), dim)
        """
        embs = self.model.encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True)
        return embs.astype(np.float32)
 
    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]