"""
ChatService orchestrates the full request flow:
1. Receive user input
2. Fetch relevant context from RAG
3. Merge memory + retrieved knowledge
4. Call the LLM
5. Return a safe, grounded response with source citations
"""

from app.rag.academic.retriever import AcademicRetriever
from app.rag.technical.retriever import TechnicalRetriever
from app.services.llm_service import llm_service
from app.core.constants import ERROR_NO_CONTEXT
from app.core.config import settings


class ChatService:
    """
    Main service that handles the complete RAG pipeline:
    1. Retrieve relevant context from vector store
    2. Check confidence threshold
    3. Generate answer using LLM with context
    4. Append source citations
    """
    
    # Confidence threshold for retrieval (FAISS distance)
    # Lower score = better match. Typical range: 0.0 (perfect) to 2.0+ (poor)
    CONFIDENCE_THRESHOLD = 1.5  # Adjust based on your data
    
    def __init__(self):
        self.academic_retriever = AcademicRetriever()
        self.technical_retriever = TechnicalRetriever()
    
    def handle_chat(self, domain: str, question: str) -> str:
        """
        Process a chat request through the RAG pipeline.
        
        Args:
            domain: 'academic' or 'technical'
            question: User's question
            
        Returns:
            Generated answer
        """
        # Step 1: Retrieve relevant chunks
        if domain == "academic":
            context_chunks = self.academic_retriever.retrieve(question)
        elif domain == "technical":
            context_chunks = self.technical_retriever.retrieve(question)
        else:
            raise ValueError(f"Invalid domain: {domain}")
        
        # Step 2: Check if we have chunks
        if not context_chunks:
            return ERROR_NO_CONTEXT
        
        # Step 3: Combine context chunks
        combined_context = "\n\n".join(context_chunks)
        
        # Step 4: Generate answer using LLM
        answer = llm_service.generate_answer(
            prompt=question,
            context=combined_context
        )
        
        return answer
    
    def handle_chat_with_metadata(self, domain: str, question: str) -> dict:
        """
        Enhanced version with confidence checking and source citations.
        
        Returns:
            Dict with 'answer', 'sources', 'confidence', 'num_chunks'
        """
        # Retrieve with full metadata including sources
        if domain == "academic":
            results = self.academic_retriever.retrieve_with_sources(question)
        elif domain == "technical":
            results = self.technical_retriever.retrieve_with_sources(question)
        else:
            raise ValueError(f"Invalid domain: {domain}")
        
        # Check if any results returned
        if not results:
            return {
                "answer": ERROR_NO_CONTEXT,
                "sources": [],
                "confidence": "none",
                "num_chunks": 0
            }
        
        # Check confidence threshold (use best score)
        best_score = results[0]['score']
        
        # If best match is poor quality, decline to answer
        if best_score > self.CONFIDENCE_THRESHOLD:
            return {
                "answer": "I couldn't find relevant information in the uploaded documents. The available content doesn't seem to address your question.",
                "sources": [],
                "confidence": "low",
                "num_chunks": 0
            }
        
        # Extract chunks
        context_chunks = [r['text'] for r in results]
        combined_context = "\n\n".join(context_chunks)
        
        # Generate answer
        answer = llm_service.generate_answer(
            prompt=question,
            context=combined_context
        )
        
        # Format sources for citation
        sources = []
        seen_sources = set()  # Avoid duplicate source citations
        
        for result in results:
            source_key = result['source']
            if source_key not in seen_sources:
                chunk_info = f"chunk {result['chunk_index'] + 1}/{result['total_chunks']}"
                sources.append({
                    'filename': result['source'],
                    'chunk': chunk_info,
                    'relevance': round(1.0 / (1.0 + result['score']), 2)  # Convert distance to 0-1 score
                })
                seen_sources.add(source_key)
        
        # Append source citations to answer
        if sources:
            citations = "\n\nSources:"
            for src in sources:
                citations += f"\n• {src['filename']} ({src['chunk']}, relevance: {src['relevance']})"
            answer_with_citations = answer + citations
        else:
            answer_with_citations = answer
        
        # Determine confidence level
        if best_score < 0.5:
            confidence = "high"
        elif best_score < 1.0:
            confidence = "medium"
        else:
            confidence = "low"
        
        return {
            "answer": answer_with_citations,
            "sources": sources,
            "confidence": confidence,
            "num_chunks": len(context_chunks),
            "relevance_scores": [r['score'] for r in results]
        }


# Global chat service instance
chat_service = ChatService()

