# C:\Users\rajan\public-health-chatbot\ai-engine\elasticsearch_client.py

import os
from dotenv import load_dotenv
from elasticsearch import Elasticsearch, ConnectionError, TransportError # Import specific error types

# Load environment variables from .env file
load_dotenv()

# --- Elasticsearch Configuration ---
ELASTIC_HOST = os.getenv("ELASTIC_HOST", "http://localhost:9200")
ELASTIC_CLOUD_ID = os.getenv("ELASTIC_CLOUD_ID")
ELASTIC_API_KEY = os.getenv("ELASTIC_API_KEY")
ELASTIC_USERNAME = os.getenv("ELASTIC_USERNAME", "elastic") # From .env
ELASTIC_PASSWORD = os.getenv("ELASTIC_PASSWORD", "changeme") # From .env

# --- Initialize Elasticsearch Client ---
es_client = None 
try:
    if ELASTIC_CLOUD_ID and ELASTIC_API_KEY:
        # Connect to Elasticsearch Cloud
        es_client = Elasticsearch(
            cloud_id=ELASTIC_CLOUD_ID,
            api_key=ELASTIC_API_KEY
        )
        print("✅ Elasticsearch client initialized for Cloud deployment.")
    else:
        # Connect to local Elasticsearch (Docker)
        # THIS IS THE CRUCIAL FIX for the 'media_type_header_exception'
        es_client = Elasticsearch(
            hosts=[ELASTIC_HOST],
            verify_certs=False, 
            basic_auth=(ELASTIC_USERNAME, ELASTIC_PASSWORD) 
        )
        print(f"✅ Elasticsearch client initialized for local host: {ELASTIC_HOST}")

    # Verify connection
    if not es_client.ping():
        try:
            es_client.info() 
        except (ConnectionError, TransportError) as ping_err:
            raise ValueError(f"Connection to Elasticsearch failed: {ping_err}")
        except Exception as generic_err:
            raise ValueError(f"Connection to Elasticsearch failed during ping/info: {generic_err}")
    print("✅ Successfully connected to Elasticsearch!")

except Exception as e:
    print(f"❌ Error initializing or connecting to Elasticsearch: {e}")
    es_client = None 

# --- Export Client ---
def get_es_client():
    return es_client

KNOWLEDGE_INDEX_NAME = "public_health_knowledge"