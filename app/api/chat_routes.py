"""
API routes for chat and document management.
"""
from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import Literal, List, Optional
from pathlib import Path
import shutil

from app.services.chat_services import chat_service
from app.rag.academic.ingest import academic_ingestor
from app.rag.academic.vector_store import academic_vector_store
from app.rag.technical.vector_store import technical_vector_store
from app.core.constants import SUPPORTED_FILE_TYPES, MAX_FILE_SIZE_MB


router = APIRouter()


# -------- Schemas --------
class ChatRequest(BaseModel):
    domain: Literal["academic", "technical"]
    question: str


class ChatResponse(BaseModel):
    answer: str
    domain: str
    context_chunks_used: Optional[int] = None


class UploadResponse(BaseModel):
    filename: str
    status: str
    chunks_created: Optional[int] = None
    message: str


class StatsResponse(BaseModel):
    academic_documents: int
    technical_documents: int
    total_documents: int


# -------- Endpoints --------

@router.post("/", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    """
    Ask a question and get an AI-generated answer based on uploaded documents.
    """
    try:
        # Use the service with metadata to get chunk count
        result = chat_service.handle_chat_with_metadata(
            domain=request.domain,
            question=request.question
        )
        
        return ChatResponse(
            answer=result["answer"],
            domain=request.domain,
            context_chunks_used=result["num_chunks"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload/{domain}", response_model=UploadResponse)
async def upload_document(
    domain: Literal["academic", "technical"],
    file: UploadFile = File(...)
):
    """
    Upload a document to be added to the knowledge base.
    Supported formats: PDF, TXT, DOCX
    """
    # Validate file type
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in SUPPORTED_FILE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: {', '.join(SUPPORTED_FILE_TYPES)}"
        )
    
    # Save uploaded file temporarily
    upload_dir = Path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = upload_dir / file.filename
    
    try:
        # Save file
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Ingest based on domain
        if domain == "academic":
            result = academic_ingestor.ingest_file(str(file_path))
        else:
            # For technical domain, we'd use technical_ingestor
            # For now, using academic as template
            from app.rag.technical.ingest import DocumentIngestor
            tech_ingestor = DocumentIngestor(technical_vector_store)
            result = tech_ingestor.ingest_file(str(file_path))
        
        return UploadResponse(
            filename=file.filename,
            status="success",
            chunks_created=result.get("chunks_created"),
            message=f"Document successfully added to {domain} knowledge base"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")
    
    finally:
        # Clean up uploaded file
        if file_path.exists():
            file_path.unlink()


@router.get("/stats", response_model=StatsResponse)
def get_stats():
    """
    Get statistics about the knowledge base.
    """
    return StatsResponse(
        academic_documents=academic_vector_store.get_document_count(),
        technical_documents=technical_vector_store.get_document_count(),
        total_documents=(
            academic_vector_store.get_document_count() + 
            technical_vector_store.get_document_count()
        )
    )


@router.delete("/clear/{domain}")
def clear_domain(domain: Literal["academic", "technical"]):
    """
    Clear all documents from a specific domain.
    """
    try:
        if domain == "academic":
            academic_vector_store.clear()
        else:
            technical_vector_store.clear()
        
        return {"message": f"Cleared all {domain} documents", "status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
