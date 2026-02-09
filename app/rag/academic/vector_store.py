"""
Vector store implementation using FAISS and OpenAI embeddings.
"""
import os
import pickle
from typing import List, Tuple
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.docstore.document import Document
from app.core.config import settings


class VectorStore:
    """
    Manages document embeddings and similarity search using FAISS.
    """

    # --- Old version preserved for reference ---
    # def __init__(self, store_name: str = "academic"):
    #     self.store_name = store_name
    #     self.store_path = f"data/vector_stores/{store_name}"
    #     self.embeddings = OpenAIEmbeddings(
    #         model=settings.EMBEDDING_MODEL,
    #         openai_api_key=settings.OPENAI_API_KEY
    #     )
    #     self.vectorstore = None
    #
    #     # Create storage directory if needed
    #     os.makedirs("data/vector_stores", exist_ok=True)
    #
    #     # Try to load existing store
    #     self._load_store()

    def __init__(self, store_name: str = "academic"):
        self.store_name = store_name
        self.store_path = f"data/vector_stores/{store_name}"
        self.embeddings = None
        self.vectorstore = None

        # Create storage directory if needed
        os.makedirs("data/vector_stores", exist_ok=True)

    def initialize(self):
        """
        Explicitly initialize embeddings and load vector store.
        Must be called before ingestion or retrieval.
        """
        if self.embeddings is None:
            self.embeddings = OpenAIEmbeddings(
                model=settings.EMBEDDING_MODEL,
                openai_api_key=settings.OPENAI_API_KEY
            )

        if self.vectorstore is None:
            self._load_store()

    def add_documents(self, texts: List[str], metadatas: List[dict] = None):
        """
        Add documents to the vector store.
        """
        if self.embeddings is None:
            raise RuntimeError("VectorStore not initialized. Call initialize() first.")

        if not texts:
            return

        documents = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(texts, metadatas or [{}] * len(texts))
        ]

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(documents, self.embeddings)
        else:
            self.vectorstore.add_documents(documents)

        self._save_store()

    def similarity_search(self, query: str, k: int = 3) -> List[Tuple[str, float]]:
        """
        Search for similar documents.
        """
        if self.embeddings is None:
            raise RuntimeError("VectorStore not initialized. Call initialize() first.")

        if self.vectorstore is None:
            return []

        try:
            docs_and_scores = self.vectorstore.similarity_search_with_score(query, k=k)
            return [(doc.page_content, score) for doc, score in docs_and_scores]
        except Exception as e:
            print(f"Search error: {e}")
            return []
    
    def similarity_search_with_metadata(self, query: str, k: int = 3) -> List[dict]:
        """
        Search for similar documents with full metadata.
        
        Returns:
            List of dicts with 'text', 'score', 'source', 'chunk_index', 'total_chunks'
        """
        if self.embeddings is None:
            raise RuntimeError("VectorStore not initialized. Call initialize() first.")

        if self.vectorstore is None:
            return []

        try:
            docs_and_scores = self.vectorstore.similarity_search_with_score(query, k=k)
            
            results = []
            for doc, score in docs_and_scores:
                results.append({
                    'text': doc.page_content,
                    'score': float(score),
                    'source': doc.metadata.get('source', 'unknown'),
                    'chunk_index': doc.metadata.get('chunk_index', 0),
                    'total_chunks': doc.metadata.get('total_chunks', 1)
                })
            
            return results
        except Exception as e:
            print(f"Search error: {e}")
            return []

    def _save_store(self):
        """Save vector store to disk."""
        if self.vectorstore is not None:
            try:
                self.vectorstore.save_local(self.store_path)
            except Exception as e:
                print(f"Error saving vector store: {e}")

    def _load_store(self):
        """Load vector store from disk if it exists."""
        if os.path.exists(self.store_path):
            try:
                self.vectorstore = FAISS.load_local(
                    self.store_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                print(f"Loaded existing vector store: {self.store_name}")
            except Exception as e:
                print(f"Could not load vector store: {e}")
                self.vectorstore = None

    def clear(self):
        """Clear all documents from the store."""
        self.vectorstore = None
        if os.path.exists(self.store_path):
            import shutil
            shutil.rmtree(self.store_path)

    def get_document_count(self) -> int:
        """Return approximate number of documents."""
        if self.vectorstore is None:
            return 0
        return self.vectorstore.index.ntotal


# Global instances for different domains
academic_vector_store = VectorStore("academic")
academic_vector_store.initialize()
# technical_vector_store = VectorStore("technical")
