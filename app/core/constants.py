"""
Application constants and system prompts.
"""

# System Prompts
SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based on the provided context.

CRITICAL RULES:
1. ONLY use information from the provided context to answer questions
2. If the context doesn't contain the answer, say: "I don't have enough information to answer that question."
3. Be concise and direct
4. If you're uncertain, acknowledge it
5. Do not make up information or use knowledge outside the provided context

Context will be provided below each question."""


RAG_ANSWER_PROMPT = """Based on the following context, answer the user's question.

Context:
{context}

Question: {question}

Answer:"""


# File Processing
SUPPORTED_FILE_TYPES = [".pdf", ".txt", ".docx"]
MAX_FILE_SIZE_MB = 10

# Error Messages
ERROR_NO_CONTEXT = "I don't have enough information to answer that question based on the uploaded documents."
ERROR_FILE_TOO_LARGE = f"File size exceeds {MAX_FILE_SIZE_MB}MB limit."
ERROR_UNSUPPORTED_FILE = f"Unsupported file type. Supported types: {', '.join(SUPPORTED_FILE_TYPES)}"
ERROR_NO_DOCUMENTS = "No documents have been uploaded yet. Please upload documents first."
