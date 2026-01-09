import os
from rag_logic import RAGPipeline
from dotenv import load_dotenv

load_dotenv()

def test_gemini_integration():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not found in environment.")
        return

    print("Initializing RAGPipeline...")
    pipeline = RAGPipeline(index_dir='rag_index', api_key=api_key)
    
    question = "What is the highest rating in the dataset?"
    print(f"Asking question: {question}")
    
    try:
        answer, retrieved = pipeline.answer_question(question, k=3)
        print("\n--- Answer ---")
        print(answer)
        print("\n--- Retrieved ---")
        for res in retrieved:
            print(f"Score: {res['score']:.4f}, Rating: {res['metadata'].get('Rating')}")
    except Exception as e:
        print(f"Verification failed: {e}")

if __name__ == "__main__":
    test_gemini_integration()
