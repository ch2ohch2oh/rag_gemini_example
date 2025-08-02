import os
import google.generativeai as genai
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class SimpleRAG:
    def __init__(self):
        print("🚀 Initializing RAG system...")

        # Initialize Gemini
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        self.model = genai.GenerativeModel("gemini-1.5-flash")

        # Initialize QA-aware embedding model
        self.embedding_model = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1")

        # Initialize ChromaDB
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(
            name="documents", metadata={"hnsw:space": "cosine"}
        )
        print("✅ RAG system ready!")

    def add_documents(self, documents):
        """Add documents to the vector database"""
        embeddings = self.embedding_model.encode(documents)

        # Add to ChromaDB
        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=documents,
            ids=[f"doc_{i}" for i in range(len(documents))],
        )
        print(f"📝 Added {len(documents)} documents to knowledge base")

    def retrieve_relevant_docs(self, query, n_results=3):
        """Retrieve relevant documents based on query"""
        query_embedding = self.embedding_model.encode([query])

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(), n_results=n_results
        )

        retrieved_docs = results["documents"][0] if results["documents"] else []
        print(f"🔍 Found {len(retrieved_docs)} relevant documents")

        # Show digest of retrieved documents
        if retrieved_docs:
            print("📄 Retrieved documents:")
            for i, doc in enumerate(retrieved_docs, 1):
                preview = doc[:80] + "..." if len(doc) > 80 else doc
                print(f"   {i}. {preview}")

        return retrieved_docs

    def generate_response(self, query):
        """Generate response using RAG approach"""
        # Retrieve relevant documents
        relevant_docs = self.retrieve_relevant_docs(query)

        if not relevant_docs:
            print("⚠️ No relevant documents found")
            return "I don't have relevant information to answer your question."

        # Create context from retrieved documents
        context = "\n\n".join(relevant_docs)

        # Create prompt for Gemini
        prompt = f"""Based on the following context, please answer the question.
        
Context:
{context}

Question: {query}

Answer:"""

        # Generate response with Gemini
        print("🤖 Generating response...")
        response = self.model.generate_content(prompt)

        return response.text


def main():
    print("=" * 60)
    print("🚀 RAG with Gemini - Interactive Demo")
    print("=" * 60)

    # Initialize RAG system
    rag = SimpleRAG()

    # Sample documents (you can replace with your own data)
    sample_documents = [
        "Python is a high-level programming language known for its simplicity and readability.",
        "Machine learning is a subset of artificial intelligence that enables computers to learn without explicit programming.",
        "RAG (Retrieval-Augmented Generation) combines information retrieval with text generation to provide more accurate responses.",
        "Vector databases store high-dimensional vectors and enable efficient similarity search.",
        "ChromaDB is an open-source embedding database that makes it easy to build AI applications.",
    ]

    # Add documents to knowledge base
    rag.add_documents(sample_documents)

    # Interactive query loop
    print("\n" + "=" * 60)
    print("💬 RAG System Ready! Ask questions (type 'quit' or 'q' to exit)")
    print("=" * 60)

    while True:
        query = input("\n🤔 Your question: ")
        if query.lower() in ["quit", "q"]:
            break

        print("\n" + "-" * 40)
        response = rag.generate_response(query)
        print("-" * 40)
        print(f"🎯 Answer: {response}")
        print("-" * 40)


if __name__ == "__main__":
    main()
