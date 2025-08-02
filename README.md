# RAG with Gemini Example

A basic Retrieval-Augmented Generation (RAG) implementation using Google's Gemini API.

## Setup

1. **Install uv** (if not already installed):
   ```bash
   # On Windows
   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
   
   # Or via pip
   pip install uv
   ```

2. **Create virtual environment and install dependencies**:
   ```bash
   uv venv
   uv pip install -e .
   ```

3. **Activate virtual environment**:
   ```bash
   # On Windows
   .venv\Scripts\activate
   ```

4. **Set up your Gemini API key**:
   - Get an API key from [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Update the `.env` file with your key:
     ```
     GEMINI_API_KEY=your_actual_api_key_here
     ```

5. **Run the example**:
   ```bash
   python rag_example.py
   ```

## How it works

- **Vector Database**: ChromaDB stores document embeddings
- **Embeddings**: SentenceTransformers converts text to vectors
- **LLM**: Gemini Pro generates contextual responses
- **Retrieval**: Finds relevant documents using cosine similarity

## Usage

The system comes with sample documents about programming and AI. Ask questions like:
- "What is Python?"
- "Tell me about machine learning"
- "How does RAG work?"

Type 'quit' to exit the interactive session.