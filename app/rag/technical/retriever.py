"""
Retriever for technical domain documents.
"""
from typing import List, Tuple
from app.rag.technical.vector_store import technical_vector_store
from app.core.config import settings


class TechnicalRetriever:
    """
    Retrieves relevant context from technical documents using semantic search.
    """
    
    def __init__(self):
        self.vector_store = technical_vector_store
    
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
