
# --- Imports for Step 1 ---
# 'os' (Operating System) lets us work with files and folders
import os

# 'whisper' is the library that transcribes audio
import whisper
from dotenv import load_dotenv #To load our API key


from langchain_community.document_loaders import PyPDFLoader
# 'Document' is a standard way to hold our text and its source
from langchain_core.documents import Document
# ADD THIS LINE:
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- ADD THESE NEW IMPORTS FOR STEP 3 ---
# The tool to create embeddings (vectors)
from langchain_openai import OpenAIEmbeddings

# --- ADD THIS LINE ---
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# REMOVING Google/OpenAI and ADDING HuggingFace
from langchain_huggingface import HuggingFaceEmbeddings

# The vector database itself
from langchain_chroma import Chroma


# --- LLM and RAG Chain ---
# We previously imported ChatOllama
from langchain_ollama import ChatOllama
# ADD THESE:
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# --- File Paths ---
# Variables (in ALL_CAPS) to hold the paths to our files
#PDF_PATH = "knowledge_base/Databases_for_GenAI.pdf"
PDF_PATH = "knowledge_base/quotes100.pdf"
AUDIO_PATH = "knowledge_base/lecture_audio.mp3"
CHROMA_DB_PATH = "./chroma_db"  # A folder to save our database




def create_rag_chain(vector_store):
    """
    Creates the RAG chain using LangChain Expression Language (LCEL).
    This version uses a local Ollama LLM.
    """
    print("Creating RAG chain with Ollama...")

    # 1. The Retriever
    # This object fetches relevant documents from the vector store.
    retriever = vector_store.as_retriever(
        search_type="similarity",    # Find docs based on vector similarity
        search_kwargs={"k": 3}       # Get the top 3 most relevant chunks
    )

    
    # 2. LLM (Local via Ollama)
    # Ensure Ollama is running and has pulled the model: ollama pull phi3:mini
    try:
        llm = ChatOllama(model="phi3:mini", temperature=0.1) # Low temp for factual answers
        # Test connection
        llm.invoke("Hi") 
        print("Ollama connection successful.")
    except Exception as e:
        print(f"Error connecting to Ollama: {e}")
        print("Please ensure Ollama is running and the 'phi3:mini' model is pulled.")
        return None # Indicate failure
    
    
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

    # 4. Helper function to format retrieved documents
    def format_docs(docs):
        # Joins the content of all retrieved docs into a single string
        return "\n\n".join(doc.page_content for doc in docs)

    # 5. The RAG Chain (using LCEL)
    # This defines the step-by-step flow:
    rag_chain = (
        # Part 1: Retrieve context and prepare inputs for the prompt
        {
            # Takes the input question, passes it to the retriever,
            # formats the retrieved docs, and puts the result in "context"
            "context": retriever | format_docs,
            # Takes the input question and passes it through unchanged
            # into "question"
             "question": RunnablePassthrough()
        }
        # Part 2: Pass the context and question to the prompt template
        | prompt
        # Part 3: Pass the formatted prompt to the LLM
        | llm
        # Part 4: Parse the LLM's output into a simple string
        | StrOutputParser()
    )

    print("RAG chain created successfully.")
    return rag_chain

def load_and_process_data():
    """
    Loads data from PDF and audio, transcribes audio, and returns
    a list of LangChain Document objects.
    """
    print("Loading data...")
    documents = []

    # --- Part 1: Load PDF ---
    # 3. A "try/except" block is a safety net.
    # We will "try" to run the code. If it fails,
    # the "except" block will run instead of crashing.
    try:
        # 4. Create the PDF loader tool, telling it which file to read
        loader = PyPDFLoader(PDF_PATH)
        # 5. Tell the loader to "load" the file. This returns a list
        #    where each item is a page from the PDF.
        pdf_docs = loader.load()

        # 6. We loop through each page (which we call 'doc')
        #    in our 'pdf_docs' list.
        for doc in pdf_docs:
            # 7. We "tag" each page with its source file.
            #    'doc.metadata' is a Python dictionary (like key:value).
            #    We add a new key "source" and set its value to the
            #    filename (os.path.basename just gets the file's name).
            doc.metadata["source"] = os.path.basename(PDF_PATH)

        # 8. Add all the pages from 'pdf_docs' into our main 'documents' list
        documents.extend(pdf_docs)
        
        # 9. Print a success message. The 'f' before the string
        #    is an "f-string". It lets you put variables
        #    (like 'len(pdf_docs)') directly inside { }
        print(f"Loaded {len(pdf_docs)} pages from {PDF_PATH}")

    # 10. If the 'try' block failed (e.g., file not found),
    #     this code runs. 'Exception as e' saves the error as 'e'.
    except Exception as e:
        print(f"Error loading PDF {PDF_PATH}: {e}")
        print("Please make sure the file is in the 'knowledge_base' directory.")


# --- Part 2: Load Audio ---
    # 11. Another safety net for the audio file
   # try:
       # print("Loading Whisper model (this may take a moment)...")
        # 12. Load the 'base' whisper model. This is a one-time setup.
       # whisper_model = whisper.load_model("base")
       # print("Transcribing audio... (this can take a while for large files)")
        
        # 13. Tell the model to transcribe the audio file.
        #     This is the slow part that does all the work.
        #result = whisper_model.transcribe(AUDIO_PATH)
        
        # 14. The 'result' is a dictionary. We only need the
        #     'text' part, so we save it to a variable.
        #transcription = result["text"]
        
        # 15. Now, we manually create a 'Document' object.
        #     This standardizes it, just like the PDF pages.
        # audio_doc = Document(
        #     page_content=transcription, # The main text
        #     metadata={"source": os.path.basename(AUDIO_PATH)} # The tag
        # )
        
        # 16. Add our single new audio document to the main list
    #     documents.append(audio_doc)
    #     print(f"Successfully transcribed and loaded audio from {AUDIO_PATH}")

    # # 17. The safety net for the audio transcription
    # except Exception as e:
    #     print(f"Error transcribing audio {AUDIO_PATH}: {e}")
    #     print("Please make sure 'ffmpeg' is installed on your system.")

    
    # 18. Finally, the function "returns" (gives back)
    #     the complete list of documents.
    return documents


def chunk_documents(docs):
    """
    Takes a list of Documents and splits them into smaller,
    semantically meaningful chunks.
    """
    # 1. Start by printing a status message
    print(f"Chunking {len(docs)} documents...")

    # 2. Create the text splitter.
    # This is the tool that will do the chunking.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,      # Target size for each chunk (in characters)
        chunk_overlap=100,    # How many characters to overlap between chunks
        length_function=len,  # The function used to measure chunk size
    )

    # 3. Use the splitter to "split" the documents.
    # This will break our docs into many smaller chunks.
    chunks = text_splitter.split_documents(docs)
    # 4. Print a success message
    print(f"Split {len(docs)} documents into {len(chunks)} chunks.")
    # 5. Return the new list of chunks
    return chunks



# --- This is the MODIFIED function for a FREE, LOCAL model ---

def get_or_create_vector_store_huggingface(chunks):
    """
    Creates a new Chroma vector store from chunks or loads an
    existing one from disk, using a free, local embedding model.
    """
    if not chunks:
        print("No chunks to process. Cannot create vector store.")
        return None # Indicate failure

    # 1. Define the name of the free model we want to use.
    #    'all-MiniLM-L6-v2' is small, fast, and very popular.
    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    # 2. Set the model to run on your CPU.
    #    (If you have a powerful Nvidia GPU, you could change "cpu" to "cuda")
    model_kwargs = {'device': 'cpu'}

    # 3. Initialize the free, local embedding model.
    #    The first time you run this, it will download the model.
    print(f"Initializing local embedding model: {model_name}...")
    embeddings_model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs
    )

    # 4. Check if a database ALREADY exists on disk
    if os.path.exists(CHROMA_DB_PATH):
        # 5. If it exists: Load the database from disk.
        print(f"Loading existing vector store from {CHROMA_DB_PATH}...")
        vector_store = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings_model
        )
        print("Vector store loaded.")
    else:
        # 6. If it doesn't exist: Create a new database.
        print("Creating new vector store (using free local model)...")
        # This will run on your CPU. It might take a minute or two.
        vector_store = Chroma.from_documents(
            documents=chunks,            # The chunks to embed
            embedding=embeddings_model,  # The local embedding model
            persist_directory=CHROMA_DB_PATH  # The folder to save it to
        )
        print("Vector store created and saved to disk.")
    
    # 7. Return the vector store
    return vector_store




# --- This is the MODIFIED function ---

def get_or_create_vector_store_using_gemini(chunks):
    """
    Creates a new Chroma vector store from chunks or loads an
    existing one from disk.
    """
    # 1. Initialize the GOOGLE embedding model.
    #    We specify the model name recommended by Google.
    embeddings_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    # 2. Check if a database ALREADY exists on disk
    if os.path.exists(CHROMA_DB_PATH):
        # 3. If it exists: Load the database from disk.
        print(f"Loading existing vector store from {CHROMA_DB_PATH}...")
        vector_store = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings_model
        )
    else:
        # 4. If it doesn't exist: Create a new database.
        #    This will use the Google model to embed all chunks.
        print("Creating new vector store (using Google embeddings)...")
        vector_store = Chroma.from_documents(
            documents=chunks,            # The chunks to embed
            embedding=embeddings_model,  # The Google embedding model
            persist_directory=CHROMA_DB_PATH  # The folder to save it to
        )
        print("Vector store created and saved to disk.")
    
    # 5. Return the vector store
    return vector_store



def get_or_create_vector_store(chunks):
    """
    Creates a new Chroma vector store from chunks or loads an
    existing one from disk.
    """
    # 1. Initialize the OpenAI embedding model. This is the "translator"
    #    that turns text into numerical vectors.
    embeddings_model = OpenAIEmbeddings()

    # 2. Check if a database ALREADY exists on disk
    if os.path.exists(CHROMA_DB_PATH):
        # 3. If it exists: Load the database from disk.
        #    This is fast and free.
        print(f"Loading existing vector store from {CHROMA_DB_PATH}...")
        vector_store = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings_model
        )
    else:
        # 4. If it doesn't exist: Create a new database.
        #    This will take a moment as it embeds all 215+ chunks.
        print("Creating new vector store...")
        vector_store = Chroma.from_documents(
            documents=chunks,            # The chunks to embed
            embedding=embeddings_model,  # The embedding model to use
            persist_directory=CHROMA_DB_PATH  # The folder to save it to
        )
        print("Vector store created and saved to disk.")
    
    # 5. Return the vector store (either loaded or newly created)
    return vector_store



# --- Main Execution ---
def main():
    """
    Main function   to run the RAG chatbot.
    """
    # --- Ingestion Pipeline ---
    # Only run ingestion if the DB doesn't exist
    if not os.path.exists(CHROMA_DB_PATH):
        print("No existing vector store found. Starting ingestion pipeline...")
        # 1. Load
        documents = load_and_process_data()
        # 2. Chunk
        chunks = chunk_documents(documents)
        # 3. Embed & Store
        vector_store = get_or_create_vector_store_huggingface(chunks)
        if vector_store is None:
            print("Failed to create vector store. Exiting.")
            return # Exit if DB creation failed
    else:
        # Load existing store if DB exists
        vector_store = get_or_create_vector_store_huggingface(None) # Pass None to trigger loading
        if vector_store is None:
             print("Failed to load vector store. Try deleting the chroma_db_local folder and restarting.")
             return # Exit if DB loading failed

    # --- Create RAG Chain ---
    rag_chain = create_rag_chain(vector_store)
    if rag_chain is None:
        print("Failed to create RAG chain. Exiting.")
        return # Exit if chain creation failed

    # --- Start Chat Loop ---
    print("\n--- RAG Chatbot is Ready! ---")
    print("Using local embeddings and Ollama (phi3:mini).")
    print("Ask questions about the loaded documents. (Type 'exit' to quit)")

    while True:
        question = input("\nQuestion: ")
        if question.lower().strip() == 'exit':
            print("Goodbye! 👋")
            break
        
        # Invoke the chain
        print("Thinking... 🤔")
        try:
            answer = rag_chain.invoke(question)
            print(f"\nAnswer: {answer}")
        except Exception as e:
            print(f"An error occurred during generation: {e}")
            print("Please ensure Ollama is still running.")

# --- Start Button ---
if __name__ == "__main__":
    main()