import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

class DocumentIndexer:
    def __init__(self, model_name='sentence-transformers/all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.metadata = []
        self.config = {
            "model_name": model_name,
            "dimension": self.model.get_sentence_embedding_dimension(),
            "row_count": 0
        }

    def _convert_row_to_text(self, row):
        return " | ".join([f"{k}: {v}" for k, v in row.items()])

    def build_index(self, data_path, output_dir='rag_index'):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        with open(data_path, 'r') as f:
            data = json.load(f)

        documents = []
        self.metadata = []
        
        print(f"Processing {len(data)} records...")
        for row in data:
            text = self._convert_row_to_text(row)
            documents.append(text)
            self.metadata.append({"text": text, "original": row})

        print("Computing embeddings...")
        embeddings = self.model.encode(documents, show_progress_bar=True, normalize_embeddings=True)
        embeddings = np.array(embeddings).astype('float32')

        # Build FAISS index
        dimension = self.config["dimension"]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        # Save index and metadata
        faiss.write_index(self.index, os.path.join(output_dir, 'faiss.index'))
        
        with open(os.path.join(output_dir, 'metadata.jsonl'), 'w') as f:
            for item in self.metadata:
                f.write(json.dumps(item) + '\n')

        self.config["row_count"] = len(data)
        with open(os.path.join(output_dir, 'config.json'), 'w') as f:
            json.dump(self.config, f)
        
        print(f"Index built successfully in {output_dir}")

class RAGPipeline:
    def __init__(self, index_dir='rag_index', model_name='sentence-transformers/all-MiniLM-L6-v2', api_key=None):
        self.index_dir = index_dir
        self.embed_model = SentenceTransformer(model_name)
        
        # Load FAISS index
        self.index = faiss.read_index(os.path.join(index_dir, 'faiss.index'))
        
        # Load metadata
        self.metadata = []
        with open(os.path.join(index_dir, 'metadata.jsonl'), 'r') as f:
            for line in f:
                self.metadata.append(json.loads(line))
        
        # Initialize Gemini
        gemini_api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not gemini_api_key:
            print("Warning: GEMINI_API_KEY not found. generate_answer will fail.")
        else:
            genai.configure(api_key=gemini_api_key)
            self.llm_model = genai.GenerativeModel('gemini-2.0-flash-exp')

    def retrieve(self, query, k=5):
        query_vec = self.embed_model.encode([query], normalize_embeddings=True)
        query_vec = np.array(query_vec).astype('float32')
        scores, indices = self.index.search(query_vec, k)
        
        results = []
        for i in range(len(indices[0])):
            idx = indices[0][i]
            if idx != -1:
                results.append({
                    "score": float(scores[0][i]),
                    "text": self.metadata[idx]["text"],
                    "metadata": self.metadata[idx]["original"]
                })
        return results

    def generate_answer(self, query, retrieved_rows):
        context_text = "\n".join([row["text"] for row in retrieved_rows])
        prompt = f"""You are a business intelligence assistant. Answer the question specifically using the provided sales records.
If the data doesn't contain the answer, say you don't have enough information.

Question: {query}

Context from Sales Records:
{context_text}

Answer:"""

        try:
            response = self.llm_model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error generating answer with Gemini: {str(e)}"

    def answer_question(self, query, k=5):
        retrieved = self.retrieve(query, k=k)
        answer = self.generate_answer(query, retrieved)
        return answer, retrieved
