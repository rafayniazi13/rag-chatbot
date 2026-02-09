"""
Test script for RAG chatbot - Run this to verify everything works
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

def test_imports():
    """Test that all modules can be imported"""
    print("🧪 Testing imports...")
    
    try:
        from app.core.config import settings
        from app.services.llm_service import llm_service
        from app.services.chat_services import chat_service
        from app.rag.academic.vector_store import academic_vector_store
        from app.rag.academic.retriever import AcademicRetriever
        from app.rag.academic.ingest import academic_ingestor
        print("✅ All imports successful")
        return True
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False


def test_config():
    """Test configuration loading"""
    print("\n🧪 Testing configuration...")
    
    try:
        from app.core.config import settings
        print(f"   LLM Provider: {settings.LLM_PROVIDER}")
        print(f"   LLM Model: {settings.LLM_MODEL}")
        print(f"   Chunk Size: {settings.CHUNK_SIZE}")
        print(f"   Top K Results: {settings.TOP_K_RESULTS}")
        
        # Check if API key is set
        if settings.LLM_PROVIDER == "openai":
            if not settings.OPENAI_API_KEY or settings.OPENAI_API_KEY == "":
                print("⚠️  Warning: OPENAI_API_KEY not set in .env")
                return False
        
        print("✅ Configuration loaded successfully")
        return True
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False


def test_document_ingestion():
    """Test document ingestion"""
    print("\n🧪 Testing document ingestion...")
    
    try:
        from app.rag.academic.ingest import academic_ingestor
        import os
        
        # Check if sample document exists
        sample_file = "data/sample_academic.txt"
        if not os.path.exists(sample_file):
            print(f"❌ Sample file not found: {sample_file}")
            return False
        
        # Ingest the sample document
        result = academic_ingestor.ingest_file(sample_file)
        
        print(f"   File: {result['filename']}")
        print(f"   Chunks created: {result['chunks_created']}")
        print(f"   Status: {result['status']}")
        print("✅ Document ingestion successful")
        return True
    except Exception as e:
        print(f"❌ Ingestion error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_retrieval():
    """Test document retrieval"""
    print("\n🧪 Testing retrieval...")
    
    try:
        from app.rag.academic.retriever import AcademicRetriever
        
        retriever = AcademicRetriever()
        query = "What is the attendance policy?"
        
        results = retriever.retrieve(query, top_k=2)
        
        print(f"   Query: '{query}'")
        print(f"   Retrieved chunks: {len(results)}")
        if results:
            print(f"   First result preview: {results[0][:100]}...")
        print("✅ Retrieval successful")
        return True
    except Exception as e:
        print(f"❌ Retrieval error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_chat_pipeline():
    """Test the complete chat pipeline"""
    print("\n🧪 Testing complete chat pipeline...")
    
    try:
        from app.services.chat_services import chat_service
        
        # Skip if no API key
        from app.core.config import settings
        if not settings.OPENAI_API_KEY or settings.OPENAI_API_KEY == "":
            print("⚠️  Skipping LLM test (no API key)")
            return True
        
        question = "What is the minimum attendance requirement?"
        result = chat_service.handle_chat_with_metadata(
            domain="academic",
            question=question
        )
        
        print(f"   Question: '{question}'")
        print(f"   Chunks used: {result['num_chunks']}")
        print(f"   Answer: {result['answer'][:200]}...")
        print("✅ Chat pipeline successful")
        return True
    except Exception as e:
        print(f"❌ Chat pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("=" * 60)
    print("🚀 RAG CHATBOT TEST SUITE")
    print("=" * 60)
    
    tests = [
        ("Imports", test_imports),
        ("Configuration", test_config),
        ("Document Ingestion", test_document_ingestion),
        ("Retrieval", test_retrieval),
        ("Chat Pipeline", test_chat_pipeline),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"❌ {name} crashed: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {name}")
    
    print(f"\nResults: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Your RAG chatbot is ready.")
        print("\nNext steps:")
        print("1. Run: ./run.sh")
        print("2. Visit: http://localhost:8000/docs")
        print("3. Upload documents and start chatting!")
    else:
        print("\n⚠️  Some tests failed. Please fix the issues above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
