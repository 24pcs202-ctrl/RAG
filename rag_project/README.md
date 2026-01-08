# Super-RAG Project

A minimal but production-ready Retrieval-Augmented Generation (RAG) system with both CLI and a premium Flask web interface.

## Features
- **Semantic Search**: Uses `FAISS` and `sentence-transformers` for high-performance vector retrieval.
- **Answer Generation**: Uses Google's `FLAN-T5-base` model for grounded, context-aware answers.
- **CLI Interface**: Easy-to-use commands for building indexes and querying.
- **Web UI**: Modern, responsive glassmorphism interface powered by Flask.

## Installation

1. **Clone the project**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Build the Index
First, you need to process your JSON data and create the vector index.
```bash
python rag.py build --data data/dataset.json
```
This will create a `rag_index/` directory containing the FAISS index and metadata.

### 2. Query via CLI
Ask questions directly from your terminal:
```bash
python rag.py ask "What organic products do you have?" --top-k 3
```

### 3. Run the Web Interface
Launch the Flask server for a premium UI experience:
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

## Project Structure
- `rag_logic.py`: Core logic for indexing and RAG pipeline.
- `rag.py`: CLI wrapper for the system.
- `app.py`: Flask backend server.
- `data/`: Sample JSON data.
- `templates/` & `static/`: Frontend web assets.
- `rag_index/`: Generated FAISS index and metadata (created after build).
