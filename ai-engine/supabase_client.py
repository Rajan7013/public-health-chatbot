# C:\Users\rajan\public-health-chatbot\ai-engine\supabase_client.py

import os
from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY") # Use the service_role key for backend access

_supabase_client: Client = None

def get_supabase_client() -> Client:
    """Initializes and returns a Supabase client."""
    global _supabase_client
    if _supabase_client is None:
        if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
            print("❌ Supabase credentials not found in .env. Cannot connect to Supabase.")
            return None
        try:
            _supabase_client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
            print("✅ Successfully connected to Supabase!")
        except Exception as e:
            print(f"❌ Error connecting to Supabase: {e}")
            _supabase_client = None
    return _supabase_client

# Example usage (for testing)
if __name__ == "__main__":
    supabase = get_supabase_client()
    if supabase:
        print("Supabase client is ready.")
        # You could add a test query here, e.g.:
        # response = supabase.from_('document_metadata').select('*').limit(1).execute()
        # print(response.data)