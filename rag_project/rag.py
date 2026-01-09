import argparse
import sys
import os
from rag_logic import DocumentIndexer, RAGPipeline

def main():
    parser = argparse.ArgumentParser(description="A production-ready RAG system CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Build command
    build_parser = subparsers.add_parser("build", help="Build the FAISS index from JSON data")
    build_parser.add_argument("--data", required=True, help="Path to the input JSON file")
    build_parser.add_argument("--output", default="rag_index", help="Directory to save the index")

    # Ask command
    ask_parser = subparsers.add_parser("ask", help="Ask a question to the RAG system")
    ask_parser.add_argument("question", help="The question you want to ask")
    ask_parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved documents to use as context")
    ask_parser.add_argument("--index", default="rag_index", help="Directory where the index is stored")

    args = parser.parse_args()

    if args.command == "build":
        indexer = DocumentIndexer()
        indexer.build_index(args.data, output_dir=args.output)
    
    elif args.command == "ask":
        if not os.path.exists(args.index):
            print(f"Error: Index directory '{args.index}' not found. Run 'build' first.")
            sys.exit(1)
        
        pipeline = RAGPipeline(index_dir=args.index, api_key=os.getenv("GEMINI_API_KEY"))
        answer, retrieved = pipeline.answer_question(args.question, k=args.top_k)
        
        print("\n" + "="*50)
        print("FINAL ANSWER:")
        print("="*50)
        print(answer)
        print("\n" + "="*50)
        print("TOP CONTEXTS:")
        print("="*50)
        for i, res in enumerate(retrieved):
            print(f"[{i+1}] Score: {res['score']:.4f}")
            print(f"Content: {res['text']}")
            print("-" * 30)

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
