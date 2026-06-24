"""
api/main.py
===========
FastAPI backend for the Incident Resolution Copilot.

Routes:
  GET  /health            → health check + index stats
  POST /search            → RAG query → similar incidents + LLM answer
  GET  /incident/{id}     → full detail for one incident

Run:
  uvicorn api.main:app --reload --port 8000
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import pandas as pd

from rag.retriever import get_copilot

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Incident Resolution Copilot API",
    description = "RAG-powered API: finds similar past incidents and generates resolution guidance using Azure OpenAI",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# Load data for /incident/{id} lookups
ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "incidents.csv")
_df: Optional[pd.DataFrame] = None

def get_df():
    global _df
    if _df is None:
        _df = pd.read_csv(DATA_PATH)
    return _df


# ── Schemas ────────────────────────────────────────────────────────────────────
class SearchRequest(BaseModel):
    query:   str           = Field(..., min_length=10, description="Incident description to search")
    top_k:   int           = Field(5,  ge=1, le=10,   description="Number of similar incidents to retrieve")
    use_llm: bool          = Field(True,               description="Whether to call Azure OpenAI for answer")


class SearchResponse(BaseModel):
    query:     str
    answer:    str
    retrieved: list
    total_docs: int


# ══════════════════════════════════════════════════════════════════════════════
# Route 1 — Health Check
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/health", tags=["System"])
def health():
    try:
        copilot = get_copilot()
        return {
            "status":       "ok",
            "index_size":   copilot.index.ntotal,
            "embed_model":  "all-MiniLM-L6-v2",
            "llm":          "Azure OpenAI gpt-35-turbo",
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


# ══════════════════════════════════════════════════════════════════════════════
# Route 2 — Search (RAG pipeline)
# ══════════════════════════════════════════════════════════════════════════════
@app.post("/search", response_model=SearchResponse, tags=["Copilot"])
def search(req: SearchRequest):
    """
    Main RAG endpoint:
    1. Embed the query with Sentence Transformers
    2. Retrieve top-K similar incidents from FAISS
    3. Build context from retrieved incidents + SOPs
    4. Call Azure OpenAI for grounded resolution answer
    """
    try:
        copilot = get_copilot()

        if req.use_llm:
            result = copilot.search(req.query, top_k=req.top_k)
        else:
            # Retrieval only — no LLM call
            retrieved = copilot.retrieve(req.query, top_k=req.top_k)
            result = {
                "query":     req.query,
                "answer":    "LLM disabled — showing retrieved incidents only.",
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

        return {**result, "total_docs": get_copilot().index.ntotal}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════════════════════════════════════
# Route 3 — Incident Detail
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/incident/{ticket_id}", tags=["Incidents"])
def get_incident(ticket_id: str):
    """Return full details for a specific incident by ID."""
    df  = get_df()
    row = df[df["ticket_id"] == ticket_id.upper()]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Incident {ticket_id} not found")
    return row.iloc[0].to_dict()


# ── Dev run ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print("\nStarting FastAPI server...")
    print("API docs: http://127.0.0.1:8000/docs\n")
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
