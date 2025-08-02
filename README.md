# RAG with Gemini

Basic RAG implementation using Google's Gemini API and ChromaDB.

## Quick Start

1. **Install dependencies**:
   ```bash
   uv pip install -e .
   ```

2. **Add your Gemini API key** to `.env`:
   ```
   GEMINI_API_KEY=your_api_key_here
   ```
   Get your key from [Google AI Studio](https://makersuite.google.com/app/apikey)

3. **Run**:
   ```bash
   uv run rag_gemini_example/rag_example.py
   ```

Ask questions about Python, ML, or RAG. Type 'quit' to exit.


## QA-Aware Embeddings

This project uses `multi-qa-MiniLM-L6-cos-v1`, a specialized embedding model for question-answering:

**Why QA-aware embeddings?**
- **Better question-document matching**: Trained on question-answer pairs to understand the semantic relationship between queries and relevant passages
- **Improved retrieval accuracy**: More precise at finding documents that actually answer your question vs general similarity
- **Optimized for RAG**: Designed specifically for retrieval tasks rather than general sentence similarity

**vs General embeddings**: Standard models like `all-MiniLM-L6-v2` are good for general text similarity but may miss the nuanced relationship between questions and their answers.


## RAG Challanges

| Challenge Area      | Problem Example                           | Typical Mitigation                     |
| ------------------- | ----------------------------------------- | -------------------------------------- |
| Embedding quality   | Wrong docs retrieved                      | Fine-tune or use domain-specific model |
| Chunking            | Context cut off mid-sentence              | Overlap, sentence-aware splitting      |
| Retrieval relevance | Top-k results irrelevant                  | Hybrid search, query rewriting         |
| Context limits      | Not all documents fit prompt              | Ranking, filtering                     |
| Output fidelity     | LLM hallucinates despite retrieved facts  | Prompt design, faithfulness filters    |
| Evaluation          | No clear win over baseline LLM            | Human eval + task-specific metrics     |
| Scaling/cost        | RAG takes 5x longer than vanilla LLM call | Caching, async batching, pruning steps |


## Demo Run

```txt
(rag_example) PS C:\Users\Dazhi Wang\rag\rag_gemini_example> uv run rag_gemini_example/rag_example.py
============================================================
🚀 RAG with Gemini - Interactive Demo
============================================================
🚀 Initializing RAG system...
✅ RAG system ready!
C:\Users\Dazhi Wang\rag\rag_gemini_example\.venv\Lib\site-packages\torch\nn\modules\module.py:1762: FutureWarning: `encoder_attention_mask` is deprecated and will be removed in version 4.55.0 for `BertSdpaSelfAttention.forward`.
  return forward_call(*args, **kwargs)
📝 Added 5 documents to knowledge base

============================================================
💬 RAG System Ready! Ask questions (type 'quit' or 'q' to exit)
============================================================

🤔 Your question: what is machine learning

----------------------------------------
🔍 Found 3 relevant documents
📄 Retrieved documents:
   1. Machine learning is a subset of artificial intelligence that enables computers t...
   2. Python is a high-level programming language known for its simplicity and readabi...
   3. ChromaDB is an open-source embedding database that makes it easy to build AI app...
🤖 Generating response...
----------------------------------------
🎯 Answer: Machine learning is a subset of artificial intelligence that enables computers to learn without explicit programming.

----------------------------------------

🤔 Your question:
```