"""
rag/build_index.py
==================
Builds the FAISS vector index from incident data + SOPs using
Sentence Transformers (all-MiniLM-L6-v2).

Each document in the index contains:
  - incident_text + resolution_note + sop_reference (combined)

Output:
  rag/faiss_index/         ← FAISS index files
  rag/documents.pkl        ← Original records mapped to index positions

Run:
  python rag/build_index.py
"""

import os, pickle, time
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

BASE    = os.path.dirname(os.path.abspath(__file__))
ROOT    = os.path.dirname(BASE)
DATA    = os.path.join(ROOT, "data")
IDX_DIR = os.path.join(BASE, "faiss_index")
os.makedirs(IDX_DIR, exist_ok=True)

EMBED_MODEL = "all-MiniLM-L6-v2"   # 384-dim, fast, good quality


def build_document_text(row: pd.Series) -> str:
    """
    Combine incident fields into a single rich text document
    for embedding. The richer the text, the better the retrieval.
    """
    return (
        f"INCIDENT: {row['incident_text']} "
        f"CATEGORY: {row['category']} "
        f"PRIORITY: {row['priority']} "
        f"ROOT CAUSE: {row['root_cause']} "
        f"RESOLUTION: {row['resolution_note']} "
        f"SOP: {row['sop_reference']}"
    )


if __name__ == "__main__":
    print("=" * 55)
    print("  BUILDING RAG INDEX")
    print("=" * 55)

    # ── Load data ──────────────────────────────────────────────
    print("\n[1/4] Loading incident data...")
    incidents = pd.read_csv(os.path.join(DATA, "incidents.csv"))
    sops      = pd.read_csv(os.path.join(DATA, "sops.csv"))
    print(f"  Incidents : {len(incidents):,}")
    print(f"  SOPs      : {len(sops)}")

    # ── Build document corpus ──────────────────────────────────
    print("\n[2/4] Building document corpus...")
    docs = []
    for _, row in incidents.iterrows():
        docs.append({
            "doc_id":            row["ticket_id"],
            "type":              "incident",
            "text":              build_document_text(row),
            "ticket_id":         row["ticket_id"],
            "category":          row["category"],
            "priority":          row["priority"],
            "service":           row["service"],
            "environment":       row["environment"],
            "assigned_team":     row["assigned_team"],
            "root_cause":        row["root_cause"],
            "resolution_time_min": row["resolution_time_min"],
            "sla_breach":        row["sla_breach"],
            "incident_text":     row["incident_text"],
            "resolution_note":   row["resolution_note"],
            "sop_reference":     row["sop_reference"],
            "created_at":        row["created_at"],
        })

    # Add SOPs as separate documents
    for _, row in sops.iterrows():
        docs.append({
            "doc_id":    row["sop_id"],
            "type":      "sop",
            "text":      f"SOP DOCUMENT — {row['category']}: {row['sop_text']}",
            "category":  row["category"],
            "sop_id":    row["sop_id"],
            "sop_text":  row["sop_text"],
        })

    print(f"  Total documents: {len(docs):,}")

    # ── Generate embeddings ────────────────────────────────────
    print(f"\n[3/4] Generating embeddings with {EMBED_MODEL}...")
    print("  (First run downloads the model ~90MB — takes 1-2 min)")
    t0 = time.time()

    model  = SentenceTransformer(EMBED_MODEL)
    texts  = [d["text"] for d in docs]

    # Batch encode
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # cosine similarity via dot product
    )

    print(f"  Embeddings shape : {embeddings.shape}")
    print(f"  Time taken       : {time.time()-t0:.1f}s")

    # ── Build FAISS index ──────────────────────────────────────
    print("\n[4/4] Building FAISS index...")
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # Inner Product = cosine sim (after normalisation)
    index.add(embeddings.astype(np.float32))

    # Save index
    faiss.write_index(index, os.path.join(IDX_DIR, "incidents.index"))

    # Save documents metadata
    with open(os.path.join(BASE, "documents.pkl"), "wb") as f:
        pickle.dump(docs, f)

    print(f"  FAISS index size : {index.ntotal:,} vectors")
    print(f"  Dimension        : {dim}")
    print(f"\n✅  rag/faiss_index/incidents.index")
    print(f"✅  rag/documents.pkl")
    print(f"\n{'='*55}")
    print(f"  Index built successfully — {len(docs):,} documents")
    print(f"{'='*55}\n")
