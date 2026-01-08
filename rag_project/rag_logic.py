import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from tqdm import tqdm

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
    def __init__(self, index_dir='rag_index', model_name='sentence-transformers/all-MiniLM-L6-v2', llm_name='google/flan-t5-base'):
        self.index_dir = index_dir
        self.embed_model = SentenceTransformer(model_name)
        
        # Load FAISS index
        self.index = faiss.read_index(os.path.join(index_dir, 'faiss.index'))
        
        # Load metadata
        self.metadata = []
        with open(os.path.join(index_dir, 'metadata.jsonl'), 'r') as f:
            for line in f:
                self.metadata.append(json.loads(line))
        
        # Load LLM
        print("Loading LLM model...")
        self.tokenizer = AutoTokenizer.from_pretrained(llm_name)
        self.llm = AutoModelForSeq2SeqLM.from_pretrained(llm_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.llm.to(self.device)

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
        prompt = f"""Answer the question using the provided records.
Question: {query}
Context:
{context_text}
Answer:"""

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        outputs = self.llm.generate(**inputs, max_new_tokens=100)
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return answer

    def answer_question(self, query, k=5):
        retrieved = self.retrieve(query, k=k)
        answer = self.generate_answer(query, retrieved)
        return answer, retrieved
