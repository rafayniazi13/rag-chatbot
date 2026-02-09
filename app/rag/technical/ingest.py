"""
Document ingestion and processing pipeline.
"""
import os
from typing import List
from pathlib import Path
from app.utils.text_processing import (
    extract_text_from_pdf,
    extract_text_from_docx,
    extract_text_from_txt,
    clean_text,
    chunk_text
)
from app.rag.academic.vector_store import academic_vector_store
from app.core.config import settings
from app.core.constants import SUPPORTED_FILE_TYPES


class DocumentIngestor:
    """
    Handles document ingestion into the vector store.
    """
    
    def __init__(self, vector_store):
        self.vector_store = vector_store
    
    def ingest_file(self, file_path: str) -> dict:
        """
        Ingest a single file into the vector store.
        
        Returns:
            Dict with status and metadata
        """
        file_path = Path(file_path)
        
        # Validate file type
        if file_path.suffix.lower() not in SUPPORTED_FILE_TYPES:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")
        
        # Extract text based on file type
        if file_path.suffix == '.pdf':
            text = extract_text_from_pdf(str(file_path))
        elif file_path.suffix == '.docx':
            text = extract_text_from_docx(str(file_path))
        elif file_path.suffix == '.txt':
            text = extract_text_from_txt(str(file_path))
        else:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")
        
        # Clean and chunk text
        cleaned_text = clean_text(text)
        chunks = chunk_text(
            cleaned_text,
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP
        )
        
        # Create metadata for each chunk
        metadatas = [
            {
                "source": file_path.name,
                "chunk_index": i,
                "total_chunks": len(chunks)
            }
            for i in range(len(chunks))
        ]
        
        # Add to vector store
        self.vector_store.add_documents(chunks, metadatas)
        
        return {
            "filename": file_path.name,
            "chunks_created": len(chunks),
            "total_characters": len(text),
            "status": "success"
        }
    
    def ingest_directory(self, directory_path: str) -> List[dict]:
        """
        Ingest all supported files from a directory.
        
        Returns:
            List of ingestion results
        """
        directory = Path(directory_path)
        results = []
        
        for file_path in directory.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_FILE_TYPES:
                try:
                    result = self.ingest_file(str(file_path))
                    results.append(result)
                except Exception as e:
                    results.append({
                        "filename": file_path.name,
                        "status": "error",
                        "error": str(e)
                    })
        
        return results


# Global ingestor instances
academic_ingestor = DocumentIngestor(academic_vector_store)
