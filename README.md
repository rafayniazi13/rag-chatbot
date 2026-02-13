# Project Status: Deprecated (Version 1)

This repository contains the **initial version** of my Retrieval-Augmented Generation (RAG) chatbot.

After completing this version, I redesigned the system to address several architectural and evaluation gaps, including:
- explicit retrieval evaluation
- documented failure modes (hallucination, bad retrieval)
- domain specialization
- clearer separation of concerns

**The improved, production-oriented version is available here:**  
https://github.com/rafayniazi13/rag-chatbot-final

This repository is intentionally kept to demonstrate:
- early design decisions
- the learning and iteration process
- how the system evolved over time

## Limitations of This Version

This version does NOT include:
- formal retrieval evaluation (Precision@k, recall checks)
- documented hallucination and failure analysis
- confidence scoring or citation grounding
- domain specialization

These limitations are explicitly addressed in the newer version of the project.


# RAG Document Q&A System

A backend-focused **Retrieval-Augmented Generation (RAG)** system designed with production-style architecture, allowing users to upload documents and ask grounded, AI-powered questions.


This project was built as a hands-on learning exercise to deeply understand how RAG systems work beyond tutorials — focusing on ingestion pipelines, retrieval quality, and backend service design.


# Features

- **Multi-format Support**: Upload PDF, TXT, and DOCX files
- **Smart Retrieval**: Uses FAISS for fast, local vector search with persisted embeddings
- **LLM Integration**: OpenAI-based generation with extensible support for Anthropic Claude
- **Domain Separation**: Organize documents into academic or technical categories
- **Real-time Processing**: Instant document ingestion and query responses
- **Statistics API**: Track uploaded documents and system health
- **FastAPI Backend**: Modern, fast, with auto-generated API docs

# Domain Separation Strategy

This system intentionally uses **explicit domain selection (academic vs technical)** at upload and query time instead of automatic document classification.

This design keeps the ingestion pipeline deterministic, avoids unnecessary LLM calls during upload, and allows each domain to maintain its own vector store and retrieval behavior. Domain-specific retrieval improves relevance and makes the system easier to extend (e.g., legal, medical) without retraining or re-indexing unrelated data.

## Architecture

```
User Question  
→ Query Embedding  
→ Vector Search (FAISS)  
→ Relevant Chunks Retrieved  
→ Prompt Construction (Context + Question)  
→ LLM Generation  
→ Final Answer

```

## How It Works (High Level)

1. Uploaded documents are split into overlapping text chunks
2. Each chunk is converted into a vector embedding using OpenAI embeddings
3. Embeddings are stored in FAISS vector indexes (per domain)
4. When a question is asked:
   - The question is embedded
   - The most relevant chunks are retrieved via vector similarity
   - Retrieved context is injected into a prompt
   - The LLM generates a grounded answer


### Tech Stack

- **Framework**: FastAPI
- **Vector Store**: FAISS
- **Embeddings**: OpenAI text-embedding-3-small
- **LLM**: OpenAI GPT-3.5-turbo / Anthropic Claude
- **Document Processing**: LangChain, PyPDF, python-docx

## Quick Start

### Prerequisites

- Python 3.8+
- OpenAI API key (or Anthropic API key)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/rag-chatbot.git
cd rag-chatbot
```

2. **Set up environment**
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

3. **Configure API keys**
```bash
# Copy environment template
cp .env.example .env

# Edit .env and add your API key
# OPENAI_API_KEY=your_key_here
```

4. **Run the application**
```bash
# Using the run script (recommended)
./run.sh

# Or manually
uvicorn app.main:app --reload
```

5. **Access the system**
- API Documentation: http://localhost:8000/docs
- Alternative docs: http://localhost:8000/redoc
- Health check: http://localhost:8000/health

## API Usage

### Upload a Document

```bash
curl -X POST "http://localhost:8000/chat/upload/academic" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_document.pdf"
```

### Ask a Question

```bash
curl -X POST "http://localhost:8000/chat/" \
  -H "Content-Type: application/json" \
  -d '{
    "domain": "academic",
    "question": "What is the attendance policy?"
  }'
```

### Get Statistics

```bash
curl -X GET "http://localhost:8000/chat/stats"
```

### Clear Documents

```bash
curl -X DELETE "http://localhost:8000/chat/clear/academic"
```

## Use Cases

- **Educational**: Upload course materials, syllabi, handbooks - ask questions about policies, deadlines, requirements
- **Technical Documentation**: Upload API docs, user manuals - get instant answers
- **Research**: Upload papers and articles - query across multiple documents
- **Business**: Upload reports, contracts - extract insights quickly

## Project Structure

```
rag_chatbot/
├── app/
│   ├── api/                 # API routes
│   │   └── chat_routes.py
│   ├── core/                # Configuration
│   │   ├── config.py
│   │   └── constants.py
│   ├── rag/                 # RAG implementation
│   │   ├── academic/
│   │   │   ├── ingest.py    # Document processing
│   │   │   ├── retriever.py # Semantic search
│   │   │   └── vector_store.py
│   │   └── technical/
│   ├── services/            # Business logic
│   │   ├── chat_services.py
│   │   └── llm_service.py
│   ├── utils/               # Utilities
│   │   └── text_processing.py
│   └── main.py              # FastAPI app
├── data/                    # Data storage
│   ├── uploads/             # Temporary file storage
│   └── vector_stores/       # Persistent vector DBs
├── requirements.txt
├── .env.example
└── run.sh
```

## Configuration

Edit `.env.example` to customize:

```bash
# LLM Provider (openai or anthropic)
LLM_PROVIDER=openai
LLM_MODEL=gpt-3.5-turbo

# Embedding Model
EMBEDDING_MODEL=text-embedding-3-small

# RAG Parameters
CHUNK_SIZE=500        # Characters per chunk
CHUNK_OVERLAP=50      # Overlap between chunks
TOP_K_RESULTS=3       # Number of chunks to retrieve
```

## Advanced Usage

### Using Anthropic Claude

```bash
# In .env
LLM_PROVIDER=anthropic
LLM_MODEL=claude-3-haiku-20240307
ANTHROPIC_API_KEY=your_key_here
```

### Custom Chunk Size

For longer context:
```bash
CHUNK_SIZE=1000
CHUNK_OVERLAP=100
TOP_K_RESULTS=5
```

## License

MIT License - feel free to use for personal or commercial projects

## Author

Built by Rafay Niazi
- LinkedIn: linkedin.com/in/rafay-niazi/
- Email: rafayniazi007@gmail.com

## Acknowledgments

- FastAPI for the excellent framework
- LangChain for RAG utilities
- OpenAI for embeddings and LLM
- FAISS for efficient vector search


**Note**: This is a portfolio project demonstrating RAG implementation. For production use, add authentication, rate limiting, and monitoring.
