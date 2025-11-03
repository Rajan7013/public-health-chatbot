# ai_api_server.py
# C:\Users\rajan\public-health-chatbot\ai-engine\ai_api_server.py
# ADVANCED DYNAMIC RAG (V6) - Intent Detection, V3 Formatting, and gemini-2.5-flash

import os
import sys
import traceback
from typing import List, Tuple, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

import google.generativeai as genai

from elasticsearch_client import get_es_client, KNOWLEDGE_INDEX_NAME
from document_processor import embedding_model

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file. Please add it to your .env")

app = FastAPI(
    title="Public Health Chatbot AI Engine",
    description="API for querying the RAG pipeline (Elasticsearch + Gemini) with advanced intent detection and V3 formatting.",
    version="1.0.0",
)

# Configure Gemini client
try:
    genai.configure(api_key=GOOGLE_API_KEY)
    gemini_model = genai.GenerativeModel("gemini-2.5-flash") # Using gemini-2.5-flash as requested
    print("✅ Google Gemini (gemini-2.5-flash) model configured.")
except Exception as e:
    gemini_model = None
    print(f"❌ Error configuring Google Gemini: {e}")

# Ensure Elasticsearch client exists
es_client = get_es_client()
if not es_client:
    print("❌ Critical Error: Elasticsearch client is not available. API cannot start.")
    sys.exit(1)


# ---- Pydantic Models ----
class QueryRequest(BaseModel):
    question: str
    user_id: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    source: str
    success: bool


# ---- Utility: Intent detection (simple rule-based classifier) ----
# Re-using the robust intent detection from the previous version
def detect_intent(user_input: str) -> str:
    """
    Lightweight intent detector. Returns one of:
    - symptom_report: User is describing personal symptoms or asking for diagnosis.
    - disease_info: User is asking for factual information about a disease.
    - prevention_control: User is asking about prevention or control measures.
    - emergency: User is describing an urgent, life-threatening situation.
    - general_query: Catch-all for other public health related queries.
    """
    text = (user_input or "").lower()

    # Emergency first (high priority)
    emergency_triggers = [
        "can't breathe", "cannot breathe", "chest pain", "severe bleeding", 
        "unconscious", "passing out", "seizure", "emergency", "collapse",
        "stroke", "heart attack", "choking", "poison", "critical", "urgent",
        "immediately", "ambulance", "help me"
    ]
    for t in emergency_triggers:
        if t in text:
            return "emergency"

    # Strict symptom report (personal)
    personal_pronouns = ["i am", "i'm", "my body", "i have", "i've had", "i feel", "i'm feeling", "i got"]
    symptom_keywords = ["tired", "pain", "fever", "sore", "nausea", "vomit", "dizzy", "headache", "cough", "rash", "stomach ache", "weakness", "aches"]
    if any(p in text for p in personal_pronouns) and any(s in text for s in symptom_keywords):
        return "symptom_report"

    # Prevention/Control
    prevention_triggers = ["prevent", "avoid", "stop", "protection", "how to prevent", "control measures", "vaccine", "immunize", "preventative", "screening"]
    if any(t in text for t in prevention_triggers):
        return "prevention_control"

    # Disease Info
    info_triggers = ["what is", "what are", "explain", "describe", "definition", "tell me about", "info on"]
    if any(t in text for t in info_triggers) or (len(text.split()) < 6 and any(s in text for s in ["hiv", "cancer", "asthma", "hepatitis", "tuberculosis", "malaria", "dengue"])):
        return "disease_info"
    
    # Default fallback
    return "general_query"


# ---- Utility: Retrieve relevant context chunks from Elasticsearch ----
def retrieve_relevant_chunks(question_text: str) -> Tuple[Optional[str], List[str]]:
    """
    1. Embed the user's question.
    2. Query Elasticsearch using vector search (kNN) to find relevant chunks.
    """
    if not embedding_model:
        raise HTTPException(status_code=500, detail="Embedding model not loaded.")
    
    question_embedding = embedding_model.encode(question_text).tolist()
    
    knn_query = {
        "field": "embedding",
        "query_vector": question_embedding,
        "k": 5, # Fetch top 5 chunks
        "num_candidates": 20 # Consider 20 candidates for better recall
    }
    
    try:
        response = es_client.search(
            index=KNOWLEDGE_INDEX_NAME,
            knn=knn_query,
            _source=["text_content", "metadata.source"]
        )
        
        contexts = []
        sources = set()
        for hit in response['hits']['hits']:
            contexts.append(hit['_source']['text_content'])
            sources.add(hit['_source']['metadata']['source'])
            
        return "\n\n".join(contexts), list(sources)
        
    except Exception as e:
        print(f"❌ Error during Elasticsearch kNN search: {e}")
        return None, []

# --- Custom generate_answer_with_llm function based on V3 formatting and new intent detection ---
def generate_answer_with_llm(question: str, context: Optional[str], sources: List[str]) -> Tuple[str, str]:
    """
    Use Gemini to generate an answer based on prompt assembled from question, context, and intent.
    Returns (answer_text, source_label)
    """
    if not gemini_model:
        raise HTTPException(status_code=500, detail="Gemini model not configured.")

    # Detect intent first
    intent = detect_intent(question)

    # Base medical disclaimer (matching your V3 formatting)
    medical_disclaimer_full = (
        "**Important Disclaimer:** I am an AI assistant and cannot provide medical advice or diagnosis. "
        "The information provided is for general knowledge only and should not replace professional medical consultation. "
        "If you are experiencing symptoms or have health concerns, please consult a qualified healthcare professional."
    )

    # --- ADVANCED HYBRID PROMPT (V3 structure with intent-based logic) ---
    prompt_parts = []
    prompt_parts.append("You are an expert Public Health AI Assistant, a helpful, professional, and empathetic guide for public health information.")
    prompt_parts.append("Your goal is to provide accurate, relevant, and safe information based on the user's query.")
    prompt_parts.append(f"The user's intent has been identified as: **{intent}**.") # Inform the LLM about the intent


    prompt_parts.append("\n**Instructions for Response Generation:**")

    # 1. Disclaimer Strategy based on Intent
    if intent == "emergency":
        prompt_parts.append(f"**URGENT: IMMEDIATE MEDICAL ATTENTION REQUIRED!**\n\n**Please call emergency services immediately (e.g., 911 or your local emergency number). This situation requires urgent medical attention. Do not rely on this chat for diagnosis or treatment.**")
        prompt_parts.append(f"\n{medical_disclaimer_full}\n") # Still include full disclaimer for context
        prompt_parts.append("I will provide some immediate general guidance, but your priority should be contacting emergency services.")
    elif intent == "symptom_report":
        prompt_parts.append(f"\n{medical_disclaimer_full}\n")
        prompt_parts.append("Based on your description, I can provide general public health information related to common symptoms. I cannot offer a personal diagnosis or treatment plan for your specific condition.")
    else: # For disease_info, prevention_control, general_query
        prompt_parts.append(f"**Do NOT** include the full '**Important Disclaimer:**' at the beginning.")
        prompt_parts.append(f"Instead, subtly integrate a reminder about consulting a healthcare professional where appropriate, for example, when discussing symptoms or treatments. You can phrase it like: 'For a personalized diagnosis or treatment plan, always consult a healthcare professional.'")
        prompt_parts.append(f"Prioritize providing the requested information directly and clearly.")


    # 2. Information Sourcing Hierarchy
    prompt_parts.append("\n**Information Sourcing Hierarchy:**")
    prompt_parts.append("* **First Priority: Context from Verified Documents:** If the 'Context from verified documents' below is clearly relevant and directly answers the question, use it to formulate your answer.")
    prompt_parts.append("* **Second Priority: General Public Health Knowledge:** If the provided context is irrelevant, insufficient, or of poor quality, gracefully set it aside and use your **general public health knowledge** to answer the factual question.")

    # 3. Prevention and Control Measures
    prompt_parts.append("\n**Prevention and Control Measures:**")
    prompt_parts.append("* **Always try to include relevant general prevention strategies and control measures** if the query is about a disease, condition, or health topic where such information is applicable and can be found in the context or your general knowledge. Present this clearly, perhaps in a bulleted list.")

    # 4. Handling Other Factors
    prompt_parts.append("\n**Handling Other Factors:**")
    prompt_parts.append("* **Spelling/Punctuation:** Gently correct minor errors and answer the intended question.")
    prompt_parts.append("* **Unknowns:** If, after considering both the context and your general knowledge, you genuinely cannot answer the question (e.g., a very niche or non-existent disease, or completely outside public health), then (and only then) state: 'I'm sorry, I don't have enough information from my verified sources or general knowledge to answer that question.'")

    # 5. Source Attribution
    prompt_parts.append("\n**Source Attribution:**")
    prompt_parts.append("* If you primarily use the provided 'Context from verified documents,' cite the specific document sources (e.g., 'Source: Asthma.pdf, WHO Report').")
    prompt_parts.append("* If you primarily use your general public health knowledge, state 'Source: General Public Health Information'.")
    prompt_parts.append("* If you combine both significant sources, list both (e.g., 'Source: Asthma.pdf, General Public Health Information').")


    # 6. Formatting Rules (Strictly Adhere - based on your V3 rules)
    prompt_parts.append("\n**Formatting Rules (Strictly Adhere):**")
    prompt_parts.append("- Do NOT use markdown headers (`#`, `##`, `###`, etc.).")
    prompt_parts.append("- Use bold text (`**text**`) for emphasis on key terms.")
    prompt_parts.append("- Use bulleted lists (`* list item`) for symptoms, recommendations, or steps.")
    prompt_parts.append("- Write in clear, easy-to-understand paragraphs.")
    prompt_parts.append("- Ensure the response flows naturally and professionally.")

    prompt_parts.append("\n---\n**Context from verified documents:**")
    prompt_parts.append(context or "No specific context found from documents.")
    prompt_parts.append("---\n")

    prompt_parts.append(f"**User's Question:** {question}\n")
    prompt_parts.append("**Your Professional Answer:**")
    
    prompt = "\n".join(prompt_parts) # Join with single newline for cleaner prompt
    
    try:
        response = gemini_model.generate_content(prompt)
        answer = response.text.strip()
        
        # Post-processing to determine the source more accurately
        final_source = "General Public Health Information" 

        # Attempt to find source mentioned by the LLM in its response
        if "Source:" in answer:
            source_marker_index = answer.rfind("Source:")
            if source_marker_index != -1:
                extracted_source = answer[source_marker_index:].strip()
                answer = answer[:source_marker_index].strip() # Remove source from answer text
                final_source = extracted_source.replace("Source:", "").strip()
        elif sources: # Fallback: if context was provided and LLM didn't explicitly state general knowledge, assume context was used
             # Check if full disclaimer isn't at the start, implying it wasn't a strict symptom query where LLM might ignore context
            if not answer.startswith(medical_disclaimer_full.split('.')[0]): 
                final_source = ", ".join(sources)
        
        return answer, final_source
        
    except Exception as e:
        print(f"❌ Error generating content with Gemini: {e}")
        # Capture full traceback for better debugging
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {e}")

# --- (handle_query function remains the same as previous steps, but for completeness) ---

@app.post("/api/query", response_model=QueryResponse)
async def handle_query(request: QueryRequest):
    try:
        if not request.question or not request.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")

        question_text = request.question.strip()
        print(f"🔄 Received query: {question_text}")
        
        context, sources = retrieve_relevant_chunks(question_text)
        
        if context:
            print(f"✅ Retrieved context from sources: {sources}")
        else:
            print(f"⚠️ No relevant context found in Elasticsearch. LLM will use general knowledge if appropriate.")

        answer, final_source = generate_answer_with_llm(question_text, context, sources)
        
        print(f"✅ Generated answer: {answer}")
        
        return QueryResponse(
            answer=answer,
            source=final_source,
            success=True
        )
        
    except HTTPException as http_err:
        raise http_err
    except Exception as e:
        print(f"❌ An unexpected error occurred in /api/query: {e}")
        traceback.print_exc() # Print traceback for unexpected errors
        raise HTTPException(status_code=500, detail="An internal server error occurred.")

if __name__ == "__main__":
    print("Starting AI API server on http://localhost:8000...")
    uvicorn.run(app, host="0.0.0.0", port=8000)