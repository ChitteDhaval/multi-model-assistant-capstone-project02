"""
Module 3 - Multimodal RAG (Retrieval-Augmented Generation)
Handles knowledge base loading, vector indexing, and question answering
Uses a simple approach: retrieve docs → format prompt → call LLM
"""

import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# Initialize components
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Cache the vector store
_vector_store = None


def load_knowledge_base():
    """Load documents from knowledge_base/documents and create FAISS vector store"""
    global _vector_store
    if _vector_store is not None:
        return _vector_store

    try:
        kb_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "knowledge_base", "documents"
        )

        loader = DirectoryLoader(
            kb_path,
            glob="*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        documents = loader.load()

        if not documents:
            return None

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = text_splitter.split_documents(documents)

        _vector_store = FAISS.from_documents(chunks, embeddings)
        return _vector_store

    except Exception as e:
        print(f"Error loading knowledge base: {str(e)}")
        return None


def query_knowledge_base(question):
    """Query the knowledge base using simple RAG: retrieve → prompt → generate"""
    try:
        vector_store = load_knowledge_base()

        if vector_store is None:
            return "Knowledge base is empty or could not be loaded. Please check the documents folder."

        # Step 1: Retrieve top 3 relevant chunks
        docs = vector_store.similarity_search(question, k=3)
        context = "\n\n".join([doc.page_content for doc in docs])

        # Step 2: Build the prompt
        prompt = f"""You are a knowledgeable assistant. Use the following context from the knowledge base to answer the user's question accurately and helpfully.

If the context contains relevant information, use it to provide a detailed answer.
If the context does not contain enough information, say so and provide the best answer you can.

Context:
{context}

Question: {question}

Provide a clear, well-structured answer:"""

        # Step 3: Call Groq LLM
        chat_completion = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.7,
            max_tokens=1024,
        )
        return chat_completion.choices[0].message.content

    except Exception as e:
        return f"Error querying knowledge base: {str(e)}"


def get_available_topics():
    """Return list of available knowledge base topics"""
    kb_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "knowledge_base", "documents"
    )
    try:
        files = [
            f.replace(".txt", "").replace("_", " ").title()
            for f in os.listdir(kb_path)
            if f.endswith(".txt")
        ]
        return files
    except Exception:
        return []
