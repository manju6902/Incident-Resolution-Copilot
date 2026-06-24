"""
rag/retriever.py
================
RAG Pipeline:
  1. Embed query with Sentence Transformers
  2. Retrieve top-K similar incidents from FAISS
  3. Build LangChain prompt with retrieved context
  4. Call Azure OpenAI (gpt-35-turbo) for grounded answer

Used by: api/main.py
"""

import os, pickle
from typing import Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

BASE    = os.path.dirname(os.path.abspath(__file__))
IDX_DIR = os.path.join(BASE, "faiss_index")

EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K       = 5


class IncidentCopilot:
    """
    Main RAG pipeline class.
    Loads FAISS index + documents, handles query → retrieval → LLM answer.
    """

    def __init__(self):
        print("Loading Sentence Transformer model...")
        self.embedder = SentenceTransformer(EMBED_MODEL)

        print("Loading FAISS index...")
        self.index = faiss.read_index(os.path.join(IDX_DIR, "incidents.index"))

        print("Loading document store...")
        with open(os.path.join(BASE, "documents.pkl"), "rb") as f:
            self.documents = pickle.load(f)

        print("Initialising Azure OpenAI...")
        self.llm = AzureChatOpenAI(
            azure_endpoint   = os.getenv("AZURE_OPENAI_ENDPOINT", "https://YOUR_RESOURCE.openai.azure.com/"),
            azure_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-35-turbo"),
            api_key          = os.getenv("AZURE_OPENAI_API_KEY", "YOUR_API_KEY_HERE"),
            api_version      = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
            temperature      = 0.2,
            max_tokens       = 800,
        )

        self.prompt = ChatPromptTemplate.from_template("""
You are an expert IT Incident Resolution Copilot with deep knowledge of IT operations, ITSM, and incident management.

A new incident has been raised. Using the similar past incidents and SOPs provided below, give a clear, actionable resolution recommendation.

## NEW INCIDENT
{query}

## SIMILAR PAST INCIDENTS & RESOLUTIONS
{context}

## YOUR TASK
Based on the similar incidents above, provide:

1. **Most Likely Root Cause** — What is probably causing this incident?
2. **Immediate Actions** — What should the engineer do RIGHT NOW (step by step)?
3. **SOP to Follow** — Which SOP applies and key steps from it?
4. **Escalation Guidance** — Should this be escalated? To which team?
5. **Prevention** — How to prevent recurrence?

Be specific, concise, and actionable. Use bullet points. Prioritise speed of resolution.
""")

        self.chain = self.prompt | self.llm | StrOutputParser()
        print("✅  Copilot ready")

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a query string and return normalised vector."""
        vec = self.embedder.encode([text], normalize_embeddings=True)
        return vec.astype(np.float32)

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        """Retrieve top-K most similar documents from FAISS."""
        vec              = self.embed_query(query)
        scores, indices  = self.index.search(vec, top_k * 2)  # over-fetch, filter below

        results = []
        seen_ids = set()
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            doc = self.documents[idx]
            # Deduplicate and prioritise incident docs over SOPs
            doc_id = doc.get("ticket_id", doc.get("sop_id", str(idx)))
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            results.append({**doc, "similarity_score": float(score)})
            if len(results) >= top_k:
                break

        return results

    def build_context(self, retrieved: list[dict]) -> str:
        """Format retrieved documents into prompt context."""
        parts = []
        for i, doc in enumerate(retrieved, 1):
            score = doc.get("similarity_score", 0)
            if doc.get("type") == "sop":
                parts.append(
                    f"[{i}] SOP DOCUMENT (similarity: {score:.2f})\n"
                    f"Category: {doc.get('category','')}\n"
                    f"SOP: {doc.get('sop_text','')}\n"
                )
            else:
                parts.append(
                    f"[{i}] PAST INCIDENT: {doc.get('ticket_id','')} "
                    f"(similarity: {score:.2f})\n"
                    f"Priority: {doc.get('priority','')} | "
                    f"Category: {doc.get('category','')} | "
                    f"Root Cause: {doc.get('root_cause','')}\n"
                    f"Incident: {doc.get('incident_text','')}\n"
                    f"Resolution: {doc.get('resolution_note','')}\n"
                    f"SOP Used: {doc.get('sop_reference','')}\n"
                    f"Resolution Time: {doc.get('resolution_time_min','')} min\n"
                )
        return "\n---\n".join(parts)

    def search(self, query: str, top_k: int = TOP_K) -> dict:
        """
        Full RAG pipeline:
          query → retrieve → build context → LLM → answer
        """
        retrieved = self.retrieve(query, top_k=top_k)
        context   = self.build_context(retrieved)

        # Call Azure OpenAI
        try:
            answer = self.chain.invoke({"query": query, "context": context})
        except Exception as e:
            answer = f"⚠️ LLM unavailable: {str(e)}\n\nTop similar incidents retrieved — see results below for manual resolution guidance."

        # Return structured response
        return {
            "query":     query,
            "answer":    answer,
            "retrieved": [
                {
                    "rank":             i + 1,
                    "ticket_id":        doc.get("ticket_id", doc.get("sop_id", "")),
                    "type":             doc.get("type", "incident"),
                    "category":         doc.get("category", ""),
                    "priority":         doc.get("priority", ""),
                    "root_cause":       doc.get("root_cause", ""),
                    "similarity_score": round(doc.get("similarity_score", 0), 4),
                    "incident_text":    doc.get("incident_text", doc.get("sop_text", "")),
                    "resolution_note":  doc.get("resolution_note", ""),
                    "sop_reference":    doc.get("sop_reference", ""),
                    "resolution_time_min": doc.get("resolution_time_min", ""),
                    "environment":      doc.get("environment", ""),
                    "assigned_team":    doc.get("assigned_team", ""),
                    "created_at":       doc.get("created_at", ""),
                }
                for i, doc in enumerate(retrieved)
            ],
        }


# ── Singleton — loaded once when FastAPI starts ────────────────────────────────
_copilot: Optional[IncidentCopilot] = None

def get_copilot() -> IncidentCopilot:
    global _copilot
    if _copilot is None:
        _copilot = IncidentCopilot()
    return _copilot
