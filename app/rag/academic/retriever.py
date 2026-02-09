"""
Retriever for academic domain documents with source tracking.
"""
from typing import List, Tuple, Dict, Any
from app.rag.academic.vector_store import academic_vector_store
from app.core.config import settings


class AcademicRetriever:
    """
    Retrieves relevant context from academic documents using semantic search.
    Now includes source tracking for citations.
    """
    
    def __init__(self):
        self.vector_store = academic_vector_store
    
    def retrieve(self, query: str, top_k: int = None) -> List[str]:
        """
        Retrieve relevant document chunks for a query.
        
        Args:
            query: User's question
            top_k: Number of chunks to retrieve (defaults to settings.TOP_K_RESULTS)
            
        Returns:
            List of relevant text chunks
        """
        if top_k is None:
            top_k = settings.TOP_K_RESULTS
        
        # Perform similarity search
        results = self.vector_store.similarity_search(query, k=top_k)
        
        # Extract just the text content (ignore scores for now)
        context_chunks = [text for text, score in results]
        
        return context_chunks
    
    def retrieve_with_scores(self, query: str, top_k: int = None) -> List[Tuple[str, float]]:
        """
        Retrieve with similarity scores included.
        
        Returns:
            List of (text, score) tuples
        """
        if top_k is None:
            top_k = settings.TOP_K_RESULTS
        
        return self.vector_store.similarity_search(query, k=top_k)
    
    def retrieve_with_sources(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """
        Retrieve with full metadata including sources for citations.
        
        Args:
            query: User's question
            top_k: Number of chunks to retrieve
            
        Returns:
            List of dicts with keys: 'text', 'score', 'source', 'chunk_index'
        """
        if top_k is None:
            top_k = settings.TOP_K_RESULTS
        
        # Get results with metadata
        results = self.vector_store.similarity_search_with_metadata(query, k=top_k)
        
        return results
