from flask import Flask, request, jsonify, render_template
import os
from rag_logic import RAGPipeline
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# Initialize pipeline if index exists, otherwise it will be initialized on first request/error handled
pipeline = None
INDEX_DIR = 'rag_index'

def get_pipeline():
    global pipeline
    if pipeline is None:
        if os.path.exists(INDEX_DIR):
            pipeline = RAGPipeline(index_dir=INDEX_DIR, api_key=os.getenv("GEMINI_API_KEY"))
        else:
            return None
    return pipeline

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/ask', methods=['POST'])
def ask():
    data = request.json
    question = data.get('question')
    top_k = data.get('top_k', 5)
    
    if not question:
        return jsonify({"error": "No question provided"}), 400
    
    rag = get_pipeline()
    if rag is None:
        return jsonify({"error": "RAG index not found. Please build the index using CLI first."}), 500
    
    try:
        answer, retrieved = rag.answer_question(question, k=top_k)
        return jsonify({
            "answer": answer,
            "retrieved": retrieved
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
