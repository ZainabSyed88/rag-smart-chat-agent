import os
import time
from typing import Set

# Correct imports
from modules.text_cleaner import clean_text
from modules.chunker import chunk_text
from modules.embedder import EmbeddingClient
from modules.vector_db import VectorStore
from modules.rag_engine import RAGEngine
from modules.llm_client import LLMClient
from modules.pdf_utils import load_pdf_text  # PDF loader utility


class DocumentAgent:
    """
    Autonomous Document Intelligence Agent

    - Watches uploads/ for new PDFs
    - Processes them automatically
    - Builds vector indexes
    - Stores summaries in agent_memory.log
    """

    def __init__(
        self,
        upload_dir: str = "uploads",
        store_dir: str = "vector_stores",
        poll_interval: int = 5,
    ):
        self.upload_dir = upload_dir
        self.store_dir = store_dir
        self.poll_interval = poll_interval

        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.store_dir, exist_ok=True)

        # Core components
        self.embedder = EmbeddingClient()  # Fixed class name
        self.vector_store = VectorStore(base_dir=self.store_dir)
        self.rag = RAGEngine(
            embedder=self.embedder,
            vector_store=self.vector_store,
        )

        # LLM client
        self.llm = LLMClient()

        # Track processed files
        self.processed_files: Set[str] = set()

    # ---------------------------
    # Main loop
    # ---------------------------
    def run(self):
        print("🤖 Document Agent started...")
        while True:
            self.observe()
            time.sleep(self.poll_interval)

    # ---------------------------
    # Observe folder
    # ---------------------------
    def observe(self):
        for file_name in os.listdir(self.upload_dir):
            if not file_name.lower().endswith(".pdf"):
                continue

            if file_name in self.processed_files:
                continue

            file_path = os.path.join(self.upload_dir, file_name)
            print(f"📄 New document detected: {file_name}")

            try:
                self.decide_and_act(file_path)
                self.processed_files.add(file_name)
                print(f"✅ Finished processing: {file_name}")
            except Exception as e:
                print(f"❌ Failed to process {file_name}: {e}")

    # ---------------------------
    # Decide and act
    # ---------------------------
    def decide_and_act(self, file_path: str):
        # 1. Load PDF
        raw_text, page_map = load_pdf_text(file_path)

        # 2. Clean text
        cleaned_text = clean_text(raw_text)

        # 3. Classify document
        doc_type = self.classify_document(cleaned_text)
        print(f"🧠 Classified as: {doc_type}")

        # 4. Chunk text
        chunks = chunk_text(
            cleaned_text,
            chunk_size=1000,
            chunk_overlap=200,
            page_map=page_map,
        )

        # 5. Build vector index
        index_name = os.path.splitext(os.path.basename(file_path))[0]
        self.rag.build_index(index_name=index_name, chunks=chunks)

        # 6. Summarize and store memory
        summary = self.summarize_document(cleaned_text)
        self.store_memory(
            file_name=os.path.basename(file_path),
            doc_type=doc_type,
            summary=summary,
            chunk_count=len(chunks),
        )

    # ---------------------------
    # Document classification
    # ---------------------------
    def classify_document(self, text: str) -> str:
        chunks = [text]
        question = (
            "Classify the following document into ONE category: "
            "Resume, Invoice, Research Paper, Policy, Report, Other."
        )
        return self.llm.generate_answer(chunks, question).strip()

    # ---------------------------
    # Summarization
    # ---------------------------
    def summarize_document(self, text: str) -> str:
        chunks = [text]
        question = "Provide a concise executive summary of the following document."
        return self.llm.generate_answer(chunks, question).strip()

    # ---------------------------
    # Store memory
    # ---------------------------
    def store_memory(
        self,
        file_name: str,
        doc_type: str,
        summary: str,
        chunk_count: int,
    ):
        memory_path = "agent_memory.log"
        with open(memory_path, "a", encoding="utf-8") as f:
            f.write(
                f"\nFILE: {file_name}\n"
                f"TYPE: {doc_type}\n"
                f"CHUNKS: {chunk_count}\n"
                f"SUMMARY: {summary}\n"
                f"{'-' * 50}\n"
            )
