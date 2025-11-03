import os
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

# AI/ML Libraries
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import ElasticsearchStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA

# For R2 document download
import boto3
from botocore.config import Config
import io
from pypdf import PdfReader # For reading PDFs

# --- Load Environment Variables ---
load_dotenv()

# --- Configuration ---
# R2
R2_BUCKET_NAME = os.getenv("R2_BUCKET_NAME")
R2_ACCOUNT_ID = os.getenv("R2_ACCOUNT_ID")
R2_ACCESS_KEY_ID = os.getenv("R2_ACCESS_KEY_ID")
R2_SECRET_ACCESS_KEY = os.getenv("R2_SECRET_ACCESS_KEY")
R2_ENDPOINT = f"https://{R2_ACCOUNT_ID}.r2.cloudflarestorage.com" # Dynamic endpoint

# Elasticsearch
ELASTIC_HOST = os.getenv("ELASTIC_HOST", "http://localhost:9200")
# For local dev with security disabled, no auth is needed directly in client init
# For production, you'd use ELASTIC_USERNAME, ELASTIC_PASSWORD, or API Key

# Gemini
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in environment variables.")

# --- Initialize Clients ---
# R2 Client
r2_client = boto3.client(
    "s3",
    endpoint_url=R2_ENDPOINT,
    aws_access_key_id=R2_ACCESS_KEY_ID,
    aws_secret_access_key=R2_SECRET_ACCESS_KEY,
    config=Config(signature_version="s3v4")
)

# Elasticsearch Client (LangChain uses this under the hood)
# We define default index name for our chatbot's knowledge
ELASTIC_INDEX_NAME = "public_health_knowledge"

# Embedding Model (Sentence Transformers for creating vector embeddings)
# This model runs locally and is downloaded on first use
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# LLM (Google Gemini Pro)
llm = ChatGoogleGenerativeAI(model="gemini-pro", google_api_key=GOOGLE_API_KEY, temperature=0.7)

# --- LangChain Components ---
# Text Splitter for breaking documents into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False,
)

# --- FastAPI App Setup ---
app = FastAPI(
    title="Public Health Chatbot AI Engine",
    description="Processes documents and answers queries using RAG with Google Gemini Pro and Elasticsearch.",
    version="0.1.0"
)

class DocumentProcessRequest(BaseModel):
    bucket: str
    key: str

class ChatRequest(BaseModel):
    query: str

# --- Utility Functions ---

async def get_vector_store():
    """Initializes or connects to the Elasticsearch vector store."""
    # Ensure Elasticsearch is running and reachable
    try:
        # This is a bit of a hacky check, but good enough for local dev
        from elasticsearch import Elasticsearch
        es_client = Elasticsearch(
            hosts=[ELASTIC_HOST],
            verify_certs=False # Only for local dev with security disabled
        )
        es_client.ping()
        print(f"Connected to Elasticsearch at {ELASTIC_HOST}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not connect to Elasticsearch: {e}")

    # LangChain's ElasticsearchStore will create the index if it doesn't exist
    # and handle connection details. For local with security disabled,
    # you often don't pass username/password directly to the constructor unless
    # you want to override default behavior.
    # It's crucial that the 'index_name' matches for ingestion and retrieval.
    return ElasticsearchStore(
        es_url=ELASTIC_HOST,
        index_name=ELASTIC_INDEX_NAME,
        embedding=embeddings,
        # auth_scheme=..., # Add these for production with security
        # es_user=...,
        # es_password=...,
    )


# --- API Endpoints ---

@app.post("/process-document")
async def process_document_endpoint(request: DocumentProcessRequest):
    """
    Downloads a document from R2, processes it (chunks, embeds),
    and stores it in Elasticsearch.
    """
    print(f"Received request to process document: {request.bucket}/{request.key}")
    try:
        # 1. Download document from R2
        obj = r2_client.get_object(Bucket=request.bucket, Key=request.key)
        file_content = obj['Body'].read()
        print(f"Downloaded {request.key} from R2.")

        # Assume it's a PDF for now. Extend with logic for other types later.
        pdf_reader = PdfReader(io.BytesIO(file_content))
        raw_text = ''
        for page in pdf_reader.pages:
            raw_text += page.extract_text() or '' # Ensure no NoneType

        if not raw_text.strip():
            raise ValueError("PDF document is empty or text extraction failed.")

        # 2. Split document into chunks
        texts = text_splitter.split_text(raw_text)
        print(f"Split document into {len(texts)} chunks.")

        # 3. Get or connect to Elasticsearch vector store
        vector_store = await get_vector_store()

        # 4. Embed chunks and store in Elasticsearch
        # This will automatically embed and store the documents
        # LangChain's ElasticsearchStore.add_texts expects just texts and metadata
        await vector_store.aadd_texts(
            texts=texts,
            metadatas=[{"source": request.key, "chunk_index": i} for i in range(len(texts))]
        )
        print(f"Embedded and stored {len(texts)} chunks in Elasticsearch index '{ELASTIC_INDEX_NAME}'.")

        return {"message": "Document processed and stored successfully", "file_key": request.key, "chunks_processed": len(texts)}

    except Exception as e:
        print(f"Error processing document {request.key}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process document: {e}")


@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """
    Answers a user query using RAG with Elasticsearch and Google Gemini Pro.
    """
    print(f"Received chat query: '{request.query}'")
    try:
        vector_store = await get_vector_store()

        # Create a retriever from the vector store
        retriever = vector_store.as_retriever(search_kwargs={"k": 3}) # Retrieve top 3 relevant chunks

        # Create the RAG chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff", # 'stuff' means stuff all retrieved docs into the prompt
            retriever=retriever,
            return_source_documents=True # Crucial for citing sources
        )

        # Invoke the chain
        result = await qa_chain.ainvoke({"query": request.query})

        answer = result["result"]
        source_documents = result["source_documents"]

        # Extract unique sources to cite
        sources = list(set([doc.metadata.get("source", "N/A") for doc in source_documents]))

        print(f"Generated answer: {answer}")
        print(f"Sources: {sources}")

        return {"response": answer, "source": sources}

    except Exception as e:
        print(f"Error processing chat query '{request.query}': {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get chat response: {e}")


if __name__ == "__main__":
    # Ensure Elasticsearch is running before starting the AI engine
    print("Initializing AI Engine. Checking Elasticsearch connection...")
    try:
        from elasticsearch import Elasticsearch
        es_client = Elasticsearch(hosts=[ELASTIC_HOST], verify_certs=False)
        if not es_client.ping():
             raise ConnectionError(f"Could not ping Elasticsearch at {ELASTIC_HOST}")
        print("Elasticsearch connection confirmed!")
    except Exception as e:
        print(f"FATAL: Elasticsearch is not reachable. Please ensure Docker container is running. Error: {e}")
        exit(1)

    print("Starting FastAPI AI Engine...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)