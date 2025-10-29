import os
import whisper
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

PDF_PATH = "knowledge_base/Databases_for_GenAI.pdf"
AUDIO_PATH = "knowledge_base/lecture_audio.mp3"
CHROMA_DB_PATH = "./chroma_db"

def create_rag_chain(vector_store):
    print("Creating RAG chain with Ollama...")

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    try:
        llm = ChatOllama(model="phi3:mini", temperature=0.1)
        llm.invoke("Hi")
        print("Ollama connection successful.")
    except Exception as e:
        print(f"Error connecting to Ollama: {e}")
        print("Please ensure Ollama is running and the 'phi3:mini' model is pulled.")
        return None

    prompt_template = """
    You are an assistant for question-answering tasks.
    Use the following pieces of retrieved context to answer the question.
    If you don't know the answer, just say that you don't know.
    Keep the answer concise.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    prompt = ChatPromptTemplate.from_template(prompt_template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    print("RAG chain created successfully.")
    return rag_chain

def load_and_process_data():
    print("Loading data...")
    documents = []

    try:
        loader = PyPDFLoader(PDF_PATH)
        pdf_docs = loader.load()
        for doc in pdf_docs:
            doc.metadata["source"] = os.path.basename(PDF_PATH)
        documents.extend(pdf_docs)
        print(f"Loaded {len(pdf_docs)} pages from {PDF_PATH}")
    except Exception as e:
        print(f"Error loading PDF {PDF_PATH}: {e}")
        print("Please make sure the file is in the 'knowledge_base' directory.")

    try:
        print("Loading Whisper model (this may take a moment)...")
        whisper_model = whisper.load_model("base")
        print("Transcribing audio... (this can take a while for large files)")
        result = whisper_model.transcribe(AUDIO_PATH)
        transcription = result["text"]
        audio_doc = Document(
            page_content=transcription,
            metadata={"source": os.path.basename(AUDIO_PATH)}
        )
        documents.append(audio_doc)
        print(f"Successfully transcribed and loaded audio from {AUDIO_PATH}")
    except Exception as e:
        print(f"Error transcribing audio {AUDIO_PATH}: {e}")
        print("Please make sure 'ffmpeg' is installed on your system.")

    return documents

def chunk_documents(docs):
    print(f"Chunking {len(docs)} documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=100,
        length_function=len,
    )
    chunks = text_splitter.split_documents(docs)
    print(f"Split {len(docs)} documents into {len(chunks)} chunks.")
    return chunks

def get_or_create_vector_store_huggingface(chunks):
    if not chunks:
        print("No chunks to process. Cannot create vector store.")
        return None

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model_kwargs = {'device': 'cpu'}

    print(f"Initializing local embedding model: {model_name}...")
    embeddings_model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs
    )

    if os.path.exists(CHROMA_DB_PATH):
        print(f"Loading existing vector store from {CHROMA_DB_PATH}...")
        vector_store = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings_model
        )
        print("Vector store loaded.")
    else:
        print("Creating new vector store (using free local model)...")
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings_model,
            persist_directory=CHROMA_DB_PATH
        )
        print("Vector store created and saved to disk.")
    
    return vector_store

def get_or_create_vector_store_using_gemini(chunks):
    embeddings_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    if os.path.exists(CHROMA_DB_PATH):
        print(f"Loading existing vector store from {CHROMA_DB_PATH}...")
        vector_store = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings_model
        )
    else:
        print("Creating new vector store (using Google embeddings)...")
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings_model,
            persist_directory=CHROMA_DB_PATH
        )
        print("Vector store created and saved to disk.")
    
    return vector_store

def get_or_create_vector_store(chunks):
    embeddings_model = OpenAIEmbeddings()

    if os.path.exists(CHROMA_DB_PATH):
        print(f"Loading existing vector store from {CHROMA_DB_PATH}...")
        vector_store = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings_model
        )
    else:
        print("Creating new vector store...")
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings_model,
            persist_directory=CHROMA_DB_PATH
        )
        print("Vector store created and saved to disk.")
    
    return vector_store

def main():
    if not os.path.exists(CHROMA_DB_PATH):
        print("No existing vector store found. Starting ingestion pipeline...")
        documents = load_and_process_data()
        chunks = chunk_documents(documents)
        vector_store = get_or_create_vector_store_huggingface(chunks)
        if vector_store is None:
            print("Failed to create vector store. Exiting.")
            return
    else:
        vector_store = get_or_create_vector_store_huggingface(None)
        if vector_store is None:
             print("Failed to load vector store. Try deleting the chroma_db folder and restarting.")
             return

    rag_chain = create_rag_chain(vector_store)
    if rag_chain is None:
        print("Failed to create RAG chain. Exiting.")
        return

    print("\n--- RAG Chatbot is Ready! ---")
    print("Using local embeddings and Ollama (phi3:mini).")
    print("Ask questions about the loaded documents. (Type 'exit' to quit)")

    while True:
        question = input("\nQuestion: ")
        if question.lower().strip() == 'exit':
            print("Goodbye!")
            break
        
        print("Thinking...")
        try:
            answer = rag_chain.invoke(question)
            print(f"\nAnswer: {answer}")
        except Exception as e:
            print(f"An error occurred during generation: {e}")
            print("Please ensure Ollama is still running.")

if __name__ == "__main__":
    main()