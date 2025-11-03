# C:\Users\rajan\public-health-chatbot\ai-engine\document_processor.py - V2 with Supabase/R2 integration

import os
import io
import glob
import hashlib
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from elasticsearch.helpers import bulk
from datetime import datetime

from elasticsearch_client import get_es_client, KNOWLEDGE_INDEX_NAME
from supabase_client import get_supabase_client # New import
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# R2 Configuration (for uploading raw documents)
R2_BUCKET_NAME = os.getenv("R2_BUCKET_NAME")
R2_ACCOUNT_ID = os.getenv("R2_ACCOUNT_ID")
R2_ACCESS_KEY_ID = os.getenv("R2_ACCESS_KEY_ID")
R2_SECRET_ACCESS_KEY = os.getenv("R2_SECRET_ACCESS_KEY")
R2_ENDPOINT = os.getenv("R2_ENDPOINT") # e.g., https://<account_id>.r2.cloudflarestorage.com

# Initialize S3 client for R2 (uses boto3)
s3_client = None
if all([R2_BUCKET_NAME, R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_ENDPOINT]):
    try:
        import boto3 # Ensure boto3 is installed: pip install boto3
        s3_client = boto3.client(
            service_name='s3',
            endpoint_url=R2_ENDPOINT,
            aws_access_key_id=R2_ACCESS_KEY_ID,
            aws_secret_access_key=R2_SECRET_ACCESS_KEY
        )
        print("✅ Cloudflare R2 S3 client initialized.")
    except ImportError:
        print("⚠️ boto3 not installed. R2 upload functionality will be skipped. Install with 'pip install boto3'.")
    except Exception as e:
        print(f"❌ Error initializing R2 S3 client: {e}")
else:
    print("⚠️ R2 environment variables not fully set. R2 upload functionality will be skipped.")

# --- Embedding Model Setup ---
try:
    print(f"🔄 Loading Sentence Transformer model: all-MiniLM-L6-v2...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    EMBEDDING_DIMENSION = embedding_model.get_sentence_embedding_dimension()
    print("✅ Embedding model loaded.")
except Exception as e:
    print(f"❌ Error loading embedding model: {e}")
    embedding_model = None

# --- Text Splitter Setup ---
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    add_start_index=True
)

def calculate_file_hash(file_path):
    """Calculates SHA256 hash of a file's content."""
    hasher = hashlib.sha256()
    with open(file_path, 'rb') as f:
        while chunk := f.read(8192): # Read in 8KB chunks
            hasher.update(chunk)
    return hasher.hexdigest()

def upload_to_r2(file_path, r2_key):
    """Uploads a local file to Cloudflare R2."""
    if not s3_client:
        print(f"❌ R2 client not available. Skipping upload for {file_path}")
        return False
    try:
        with open(file_path, 'rb') as f:
            s3_client.upload_fileobj(f, R2_BUCKET_NAME, r2_key)
        print(f"✅ Uploaded '{file_path}' to R2 at '{r2_key}'.")
        return True
    except Exception as e:
        print(f"❌ Failed to upload '{file_path}' to R2: {e}")
        return False

def process_pdf_document(file_content, source_name="unknown"):
    """
    Processes a PDF file's content: extracts text, splits it into chunks,
    generates embeddings, and prepares for Elasticsearch.
    """
    if not embedding_model:
        print("❌ Embedding model not loaded. Cannot process document.")
        return []

    pdf_file = io.BytesIO(file_content)
    try:
        reader = PdfReader(pdf_file)
    except Exception as e:
        print(f"❌ Error reading PDF file '{source_name}': {e}. Is it a valid PDF?")
        return []

    full_text = ""
    for page_num, page in enumerate(reader.pages):
        full_text += f"--- Page {page_num + 1} ---\n"
        full_text += page.extract_text() or ""
        full_text += "\n\n"

    print(f"🔄 Extracted text from PDF '{source_name}'. Total characters: {len(full_text)}")

    chunks = text_splitter.create_documents([full_text])
    print(f"🔄 Split text into {len(chunks)} chunks.")

    chunk_texts = [c.page_content for c in chunks]
    embeddings = embedding_model.encode(chunk_texts, show_progress_bar=True)
    print(f"✅ Generated {len(embeddings)} embeddings.")

    es_documents = []
    for i, chunk in enumerate(chunks):
        doc_id = f"{source_name.replace(' ', '_').replace('.pdf', '')}_{i}"
        
        es_document = {
            "_index": KNOWLEDGE_INDEX_NAME,
            "_id": doc_id,
            "text_content": chunk.page_content,
            "embedding": embeddings[i].tolist(),
            "metadata": {
                "source": source_name,
                "chunk_id": i,
                "start_index": chunk.metadata.get("start_index"),
                "r2_key": f"raw_documents/{source_name}" # Store R2 key in ES metadata
            }
        }
        es_documents.append(es_document)
    
    return es_documents

def index_documents_to_elasticsearch(documents):
    """Indexes a list of documents into Elasticsearch using bulk API."""
    es_client = get_es_client()
    if not es_client:
        print("❌ Elasticsearch client not available. Cannot index documents.")
        return False
    
    # Ensure the index exists with the correct mapping
    if not es_client.indices.exists(index=KNOWLEDGE_INDEX_NAME):
        print(f"🔄 Creating Elasticsearch index: {KNOWLEDGE_INDEX_NAME}...")
        try:
            es_client.indices.create(index=KNOWLEDGE_INDEX_NAME, body={
                "settings": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0
                },
                "mappings": {
                    "properties": {
                        "text_content": {"type": "text"},
                        "embedding": {"type": "dense_vector", "dims": EMBEDDING_DIMENSION},
                        "metadata": {"type": "object"}
                    }
                }
            })
            print(f"✅ Index {KNOWLEDGE_INDEX_NAME} created.")
        except Exception as e:
            print(f"❌ Error creating Elasticsearch index '{KNOWLEDGE_INDEX_NAME}': {e}")
            return False
    
    try:
        success, failed = bulk(es_client, documents, refresh=True)
        print(f"✅ Successfully indexed {success} chunks. Failed: {len(failed)}")
        if failed:
            print(f"❌ Failed chunks: {failed}")
        return True
    except Exception as e:
        print(f"❌ Error during bulk indexing: {e}")
        return False

def main():
    """
    Main function to find, process, and index all PDFs from the local 'documents' folder
    conditionally using Supabase metadata and uploading to R2.
    """
    if not embedding_model:
        print("Embedding model failed to load. Aborting.")
        return

    supabase = get_supabase_client()
    if not supabase:
        print("Supabase client not available. Cannot manage document metadata. Exiting.")
        return

    script_dir = os.path.dirname(__file__)
    documents_dir = os.path.join(script_dir, 'documents')
    
    print(f"--- Starting Dynamic Document Ingestion ---")
    print(f"Scanning for PDFs in: {documents_dir}")

    local_pdf_files = glob.glob(os.path.join(documents_dir, "*.pdf"))

    if not local_pdf_files:
        print("❌ No PDF files found in the 'documents' folder.")
        return

    print(f"Found {len(local_pdf_files)} local PDF file(s).")

    # Get existing document metadata from Supabase
    try:
        response = supabase.from_('document_metadata').select('*').execute()
        existing_metadata = {item['filename']: item for item in response.data}
        print(f"🔄 Retrieved {len(existing_metadata)} existing document metadata records from Supabase.")
    except Exception as e:
        print(f"❌ Error fetching document metadata from Supabase: {e}")
        existing_metadata = {} # Proceed with empty metadata if fetch fails

    total_files_processed = 0
    total_chunks_indexed = 0

    for file_path in local_pdf_files:
        source_name = os.path.basename(file_path)
        r2_key = f"raw_documents/{source_name}"
        local_hash = calculate_file_hash(file_path)

        metadata_record = existing_metadata.get(source_name)
        
        should_process = False
        if not metadata_record:
            print(f"\n--- NEW DOCUMENT: {source_name} ---")
            should_process = True
        elif metadata_record['local_file_hash'] != local_hash:
            print(f"\n--- UPDATED DOCUMENT: {source_name} (Hash changed) ---")
            should_process = True
        elif metadata_record['ingestion_status'] != 'indexed':
            print(f"\n--- PENDING/FAILED DOCUMENT: {source_name} (Status: {metadata_record['ingestion_status']}) ---")
            should_process = True
        else:
            print(f"\n--- SKIPPING: {source_name} (Already indexed and unchanged) ---")

        if should_process:
            try:
                # Update status in Supabase to 'pending' or 'uploading'
                if not metadata_record:
                    supabase.from_('document_metadata').insert({
                        'filename': source_name,
                        'r2_key': r2_key,
                        'local_file_hash': local_hash,
                        'ingestion_status': 'pending',
                        'last_ingested_at': datetime.now().isoformat()
                    }).execute()
                else:
                    supabase.from_('document_metadata').update({
                        'local_file_hash': local_hash,
                        'ingestion_status': 'pending',
                        'last_ingested_at': datetime.now().isoformat(),
                        'error_message': None
                    }).eq('filename', source_name).execute()
                
                # 1. Upload to R2
                if upload_to_r2(file_path, r2_key):
                    # 2. Read the local file content
                    with open(file_path, 'rb') as f:
                        file_content = f.read()
                    
                    # 3. Process the PDF content (extract, chunk, embed)
                    es_documents = process_pdf_document(file_content, source_name=source_name)
                    
                    if not es_documents:
                        raise Exception(f"No text extracted from PDF '{source_name}'.")

                    # 4. Index the documents into Elasticsearch
                    if not index_documents_to_elasticsearch(es_documents):
                        raise Exception(f"Failed to index documents for '{source_name}'.")
                    
                    total_chunks_indexed += len(es_documents)
                    total_files_processed += 1
                    print(f"🎉 Successfully ingested '{source_name}' into Elasticsearch and R2.")

                    # Update status in Supabase to 'indexed'
                    supabase.from_('document_metadata').update({
                        'ingestion_status': 'indexed',
                        'last_ingested_at': datetime.now().isoformat()
                    }).eq('filename', source_name).execute()

                else:
                    raise Exception(f"R2 upload failed for '{source_name}'.")

            except Exception as e:
                print(f"❌ An error occurred while processing '{source_name}': {e}")
                # Update status in Supabase to 'failed'
                error_msg = str(e)
                supabase.from_('document_metadata').update({
                    'ingestion_status': 'failed',
                    'error_message': error_msg,
                    'last_ingested_at': datetime.now().isoformat()
                }).eq('filename', source_name).execute()
    
    print(f"\n--- Dynamic Ingestion Complete ---")
    print(f"Total files processed (new/updated/re-attempted): {total_files_processed}")
    print(f"Total chunks indexed (this run): {total_chunks_indexed}")

# This ensures the main() function is called
if __name__ == "__main__":
    main()