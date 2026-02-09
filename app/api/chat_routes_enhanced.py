"""
Enhanced API routes with auto-classification, citations, memory, and confidence checks.
"""
from fastapi import APIRouter, HTTPException, UploadFile, File, Header
from pydantic import BaseModel
from typing import Literal, List, Optional, Dict, Any
from pathlib import Path
import shutil
import uuid

from app.services.chat_services import chat_service
from app.services.domain_classifier import domain_classifier
from app.services.memory_service import conversation_memory
from app.rag.academic.ingest import academic_ingestor
from app.rag.academic.vector_store import academic_vector_store
from app.rag.technical.vector_store import technical_vector_store
from app.core.constants import SUPPORTED_FILE_TYPES, MAX_FILE_SIZE_MB


router = APIRouter()


# -------- Enhanced Schemas --------

class ChatRequest(BaseModel):
    """Enhanced chat request with optional session and domain"""
    domain: Optional[Literal["academic", "technical"]] = None  # Now optional
    question: str
    session_id: Optional[str] = None  # For conversation memory
    include_sources: bool = True  # Whether to append source citations


class ChatResponse(BaseModel):
    """Enhanced response with sources and confidence"""
    answer: str
    domain: str
    sources: Optional[List[Dict[str, Any]]] = []
    confidence: Optional[str] = None
    context_chunks_used: Optional[int] = None
    session_id: Optional[str] = None


class UploadRequest(BaseModel):
    """Request for smart upload with auto-classification"""
    auto_classify: bool = True  # Automatically detect domain


class UploadResponse(BaseModel):
    filename: str
    status: str
    detected_domain: Optional[str] = None  # Auto-detected domain
    chunks_created: Optional[int] = None
    message: str


class StatsResponse(BaseModel):
    academic_documents: int
    technical_documents: int
    total_documents: int
    active_sessions: int


class MemoryResponse(BaseModel):
    session_id: str
    message_count: int
    messages: List[Dict[str, str]]


# -------- Endpoints --------

@router.post("/chat", response_model=ChatResponse)
def enhanced_chat_endpoint(request: ChatRequest):
    """
    Enhanced chat with:
    - Auto-domain detection (if domain not specified)
    - Source citations
    - Conversation memory
    - Confidence thresholding
    """
    try:
        # Generate session ID if not provided
        session_id = request.session_id or str(uuid.uuid4())
        
        # If domain not specified, use keyword-based quick check
        # (In production, you might want to use document classification)
        if request.domain is None:
            # Simple heuristic: check for academic keywords in question
            question_lower = request.question.lower()
            academic_keywords = ['course', 'exam', 'grade', 'student', 'assignment', 'professor']
            technical_keywords = ['api', 'function', 'code', 'error', 'deploy', 'install']
            
            academic_score = sum(1 for kw in academic_keywords if kw in question_lower)
            technical_score = sum(1 for kw in technical_keywords if kw in question_lower)
            
            domain = "academic" if academic_score > technical_score else "technical"
        else:
            domain = request.domain
        
        # Add user message to memory
        conversation_memory.add_message(session_id, "user", request.question)
        
        # Get conversation context
        conversation_context = conversation_memory.get_context_string(session_id, last_n=3)
        
        # Enhance question with conversation context if available
        enhanced_question = request.question
        if conversation_context:
            enhanced_question = f"{conversation_context}\nCurrent question: {request.question}"
        
        # Get answer with metadata
        result = chat_service.handle_chat_with_metadata(
            domain=domain,
            question=enhanced_question  # Use enhanced question with context
        )
        
        # Add assistant response to memory
        conversation_memory.add_message(session_id, "assistant", result["answer"])
        
        return ChatResponse(
            answer=result["answer"],
            domain=domain,
            sources=result.get("sources", []),
            confidence=result.get("confidence"),
            context_chunks_used=result["num_chunks"],
            session_id=session_id
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload/smart", response_model=UploadResponse)
async def smart_upload_endpoint(
    file: UploadFile = File(...),
    auto_classify: bool = True
):
    """
    Smart upload with automatic domain detection.
    
    If auto_classify=True, uses LLM/heuristic to detect document type.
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
        
        detected_domain = None
        
        if auto_classify:
            # Read file content for classification
            if file_ext == '.txt':
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
            elif file_ext == '.pdf':
                from app.utils.text_processing import extract_text_from_pdf
                content = extract_text_from_pdf(str(file_path))
            elif file_ext == '.docx':
                from app.utils.text_processing import extract_text_from_docx
                content = extract_text_from_docx(str(file_path))
            else:
                content = ""
            
            # Classify domain
            detected_domain = domain_classifier.classify(content, file.filename)
        else:
            # Default to academic if not auto-classifying
            detected_domain = "academic"
        
        # Ingest to appropriate domain
        if detected_domain == "academic":
            result = academic_ingestor.ingest_file(str(file_path))
        else:
            from app.rag.technical.ingest import DocumentIngestor
            tech_ingestor = DocumentIngestor(technical_vector_store)
            result = tech_ingestor.ingest_file(str(file_path))
        
        return UploadResponse(
            filename=file.filename,
            status="success",
            detected_domain=detected_domain,
            chunks_created=result.get("chunks_created"),
            message=f"Document auto-classified as '{detected_domain}' and added to knowledge base"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")
    
    finally:
        # Clean up uploaded file
        if file_path.exists():
            file_path.unlink()


@router.get("/stats", response_model=StatsResponse)
def enhanced_stats():
    """
    Get statistics including active conversation sessions.
    """
    return StatsResponse(
        academic_documents=academic_vector_store.get_document_count(),
        technical_documents=technical_vector_store.get_document_count(),
        total_documents=(
            academic_vector_store.get_document_count() + 
            technical_vector_store.get_document_count()
        ),
        active_sessions=conversation_memory.get_active_sessions_count()
    )


@router.get("/memory/{session_id}", response_model=MemoryResponse)
def get_conversation_history(session_id: str, limit: int = 10):
    """
    Get conversation history for a session.
    """
    history = conversation_memory.get_history(session_id, limit=limit)
    
    return MemoryResponse(
        session_id=session_id,
        message_count=len(history),
        messages=history
    )


@router.delete("/memory/{session_id}")
def clear_conversation(session_id: str):
    """
    Clear conversation history for a session.
    """
    conversation_memory.clear_session(session_id)
    return {"message": f"Cleared conversation for session {session_id}", "status": "success"}


# Original endpoints preserved for backwards compatibility
@router.post("/", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    """Original chat endpoint (preserved for compatibility)"""
    return enhanced_chat_endpoint(request)


@router.post("/upload/{domain}", response_model=UploadResponse)
async def upload_document(
    domain: Literal["academic", "technical"],
    file: UploadFile = File(...)
):
    """Original upload endpoint (preserved for compatibility)"""
    # ... keep original implementation
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in SUPPORTED_FILE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: {', '.join(SUPPORTED_FILE_TYPES)}"
        )
    
    upload_dir = Path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / file.filename
    
    try:
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        if domain == "academic":
            result = academic_ingestor.ingest_file(str(file_path))
        else:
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
        if file_path.exists():
            file_path.unlink()


@router.delete("/clear/{domain}")
def clear_domain(domain: Literal["academic", "technical"]):
    """Clear all documents from a specific domain."""
    try:
        if domain == "academic":
            academic_vector_store.clear()
        else:
            technical_vector_store.clear()
        
        return {"message": f"Cleared all {domain} documents", "status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
