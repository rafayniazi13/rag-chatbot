"""
FastAPI Application - RAG-based Document Q&A System
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.chat_routes import router as chat_router


app = FastAPI(
    title="SmartDocs AI",  # Your brand name
    description="AI-powered document intelligence for businesses and students",
    version="1.0.0",
    contact={
        "name": "Rafay Niazi",
        "email": "rafayniazi007@gmail.com",
    }
)

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(chat_router, prefix="/chat", tags=["Chat"])


@app.get("/", tags=["Health"])
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "message": "RAG Document Q&A System is running",
        "docs": "/docs"
    }


@app.get("/health", tags=["Health"])
def detailed_health():
    """Detailed health check with system info."""
    from app.core.config import settings
    return {
        "status": "healthy",
        "llm_provider": settings.LLM_PROVIDER,
        "llm_model": settings.LLM_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL
    }
