from typing import List
from modules.embedder import EmbeddingClient
from modules.vector_db import VectorStore
from modules.llm_client import LLMClient

class RAGEngine:
    """
    Retrieval-Augmented Generation Engine
    Combines vector search with LLM generation.
    """

    def __init__(self, embedder: EmbeddingClient, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm = LLMClient()  # Use your class-based LLM

    # ---------------------------
    # Build vector index
    # ---------------------------
    def build_index(self, index_name: str, chunks: List[str]):
        """
        Embed the chunks and store them in the vector database.
        """
        embeddings = self.embedder.embed_texts(chunks)
        self.vector_store.add(index_name=index_name, texts=chunks, embeddings=embeddings)
        print(f"🗄️ Built vector index '{index_name}' with {len(chunks)} chunks.")

    # ---------------------------
    # Retrieve + generate answer
    # ---------------------------
    def answer_query(self, index_name: str, question: str, top_k: int = 5) -> str:
        """
        Retrieve top-k relevant chunks and generate an answer using LLM.
        """
        # Retrieve from vector store
        chunks = self.vector_store.similarity_search(index_name=index_name, query=question, top_k=top_k)
        if not chunks:
            return "No relevant information found."

        # Use LLM to generate answer
        return self.llm.generate_answer(chunks, question)
