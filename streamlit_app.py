"""
Streamlit Frontend for RAG Chatbot
Simple UI for testing the chatbot
"""
import streamlit as st
import requests
import os
from pathlib import Path

# API Configuration
API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG Document Q&A System")
st.markdown("Upload documents and ask questions - get AI-powered answers!")

# Sidebar for document upload
with st.sidebar:
    st.header("📄 Document Management")
    
    # Domain selection
    domain = st.selectbox(
        "Select Domain",
        ["academic", "technical"],
        help="Choose the category for your documents"
    )
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload Document",
        type=["pdf", "txt", "docx"],
        help="Supported formats: PDF, TXT, DOCX"
    )
    
    if uploaded_file and st.button("📤 Upload"):
        with st.spinner("Processing document..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
                response = requests.post(
                    f"{API_URL}/chat/upload/{domain}",
                    files=files
                )
                
                if response.status_code == 200:
                    result = response.json()
                    st.success(f"✅ {result['message']}")
                    st.info(f"Created {result['chunks_created']} chunks")
                else:
                    st.error(f"❌ Upload failed: {response.text}")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    st.markdown("---")
    
    # Statistics
    try:
        stats_response = requests.get(f"{API_URL}/chat/stats")
        if stats_response.status_code == 200:
            stats = stats_response.json()
            st.metric("Academic Docs", stats['academic_documents'])
            st.metric("Technical Docs", stats['technical_documents'])
    except:
        st.warning("⚠️ Could not fetch stats")
    
    st.markdown("---")
    
    # Clear documents
    if st.button("🗑️ Clear All Documents", type="secondary"):
        if st.checkbox("Confirm deletion"):
            try:
                response = requests.delete(f"{API_URL}/chat/clear/{domain}")
                if response.status_code == 200:
                    st.success("✅ Documents cleared")
                    st.rerun()
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

# Main chat interface
st.header("💬 Ask Questions")

# Domain selection for chat
chat_domain = st.selectbox(
    "Query Domain",
    ["academic", "technical"],
    key="chat_domain",
    help="Select which document category to query"
)

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get response from API
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_URL}/chat/",
                    json={
                        "domain": chat_domain,
                        "question": prompt
                    }
                )
                
                if response.status_code == 200:
                    result = response.json()
                    answer = result['answer']
                    chunks_used = result.get('context_chunks_used', 0)
                    
                    st.markdown(answer)
                    st.caption(f"📚 Used {chunks_used} context chunks")
                    
                    # Add to chat history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })
                else:
                    error_msg = f"❌ Error: {response.text}"
                    st.error(error_msg)
                    
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to API. Make sure the server is running!")
                st.info("Run: `./run.sh` or `uvicorn app.main:app --reload`")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Built with FastAPI + LangChain + FAISS + OpenAI</p>
        <p>📖 <a href='http://localhost:8000/docs'>API Documentation</a></p>
    </div>
    """,
    unsafe_allow_html=True
)
