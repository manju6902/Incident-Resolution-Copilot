# 🤖 Incident Resolution Copilot

> **RAG-powered AI assistant that finds similar past incidents and generates actionable resolution guidance — built with Sentence Transformers, FAISS, LangChain, Azure OpenAI, FastAPI, and Flask.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![Flask](https://img.shields.io/badge/Flask-3.0-black?style=flat&logo=flask)](https://flask.palletsprojects.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-1C3C3C?style=flat)](https://langchain.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat)](LICENSE)

---

## 📌 Overview

When a P1 incident hits at 2am, engineers waste critical minutes searching through past tickets manually. This copilot solves that:

1. Engineer types the incident description
2. System finds the **5 most similar past incidents** using semantic search (Sentence Transformers + FAISS)
3. **Azure OpenAI generates a grounded resolution recommendation** based on what worked before
4. Engineer gets: root cause, immediate actions, SOP reference, escalation guidance — in seconds

> Built by someone who has actually managed P1 incidents. The features, SOPs, and resolution notes reflect real ITSM domain knowledge.

---

## 🏗️ Architecture

```
Flask UI  (port 5000)
     │
     │  HTTP POST /search
     ▼
FastAPI  (port 8000)
     │
     ▼
RAG Pipeline (LangChain)
     ├── Sentence Transformers (all-MiniLM-L6-v2)
     │        ↓ 384-dim embeddings
     ├── FAISS Index (5,008 documents)
     │        ↓ cosine similarity retrieval
     ├── Top-5 similar incidents + SOPs
     │        ↓ context window
     └── Azure OpenAI (gpt-35-turbo)
              ↓
         Grounded resolution answer
```

---

## 📁 Project Structure

```
incident-resolution-copilot/
│
├── data/
│   ├── generate_dataset.py    ← 5,000 incidents with resolution notes + SOPs
│   ├── incidents.csv
│   └── sops.csv               ← 8 category-specific SOPs
│
├── rag/
│   ├── build_index.py         ← Sentence Transformers → FAISS index
│   ├── retriever.py           ← RAG pipeline (retrieval + LLM chain)
│   ├── faiss_index/           ← Generated FAISS index files
│   └── documents.pkl          ← Document metadata store
│
├── api/
│   └── main.py                ← FastAPI (3 routes)
│
├── app/
│   ├── app.py                 ← Flask frontend
│   └── templates/
│       └── index.html         ← Copilot dashboard UI
│
├── .env                       ← Azure OpenAI credentials (never commit)
├── .vscode/
│   ├── settings.json
│   └── launch.json            ← F5 to run any step
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🌐 API Routes

| Method | Route | Description |
|--------|-------|-------------|
| `GET` | `/health` | Health check + index stats |
| `POST` | `/search` | RAG query → similar incidents + LLM answer |
| `GET` | `/incident/{id}` | Full detail for one incident by ID |

### Sample `/search` request
```json
POST http://localhost:8000/search
{
  "query": "Network connectivity lost between HYD-DC1 and BLR-DR. VPN tunnel dropped for 200 users.",
  "top_k": 5,
  "use_llm": true
}
```

### Sample response
```json
{
  "query": "...",
  "answer": "**Most Likely Root Cause**: Failed uplink port or VPN certificate expiry...\n**Immediate Actions**:\n1. Check core switch uplink status...",
  "retrieved": [
    {
      "rank": 1,
      "ticket_id": "INC000142",
      "priority": "P1",
      "category": "Network",
      "similarity_score": 0.9234,
      "resolution_note": "Replaced SFP module on core switch. BGP routes stabilised.",
      "resolution_time_min": 45
    }
  ],
  "total_docs": 5008
}
```

---

## 🚀 Setup & Run

### 1. Clone & install
```bash
git clone https://github.com/YOUR_USERNAME/incident-resolution-copilot.git
cd incident-resolution-copilot

python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 2. Add Azure OpenAI credentials
Edit `.env`:
```
AZURE_OPENAI_ENDPOINT=https://YOUR-RESOURCE.openai.azure.com/
AZURE_OPENAI_API_KEY=your-key-here
AZURE_OPENAI_DEPLOYMENT=gpt-35-turbo
AZURE_OPENAI_API_VERSION=2024-02-01
```

### 3. Generate dataset
```bash
python data/generate_dataset.py
```

### 4. Build FAISS index
```bash
python rag/build_index.py
```
First run downloads `all-MiniLM-L6-v2` (~90MB). Takes 2–3 minutes.

### 5. Start FastAPI (Terminal 1)
```bash
uvicorn api.main:app --reload --port 8000
# API docs: http://localhost:8000/docs
```

### 6. Start Flask UI (Terminal 2)
```bash
python app/app.py
# Dashboard: http://localhost:5000
```

### VS Code
Open folder → **F5** → select step from launch menu.

---

## 🔧 Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Flask 3.0 + Jinja2 |
| API | FastAPI + Uvicorn |
| RAG Orchestration | LangChain |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Store | FAISS (IndexFlatIP — cosine similarity) |
| LLM | Azure OpenAI (`gpt-35-turbo`) |
| Data | pandas, numpy |
| Config | python-dotenv |

---

## 💡 Key Design Decisions

| Decision | Reason |
|----------|--------|
| `all-MiniLM-L6-v2` | Fast, lightweight, good semantic quality — runs on CPU |
| `IndexFlatIP` + normalized embeddings | Exact cosine similarity — no approximation needed at 5K docs |
| Separate FastAPI + Flask | API-first design — can swap UI or add mobile client without touching RAG logic |
| `use_llm` toggle | Works without Azure credentials — shows retrieved incidents even if LLM is unavailable |
| SOPs in the index | LLM can cite specific SOPs in its answer — grounded in your actual runbooks |

---

## 📈 Future Work

- [ ] Add real-time SLA breach prediction alongside similarity search
- [ ] Connect to live ServiceNow via REST API (replace CSV data)
- [ ] Add user feedback loop (thumbs up/down) to improve retrieval
- [ ] Containerise with Docker + docker-compose
- [ ] Deploy to Azure App Service

---

## 👤 Author

**Manjula** — IT Incident Management Analyst → AIOps / ML Engineer  
*Domain expertise: P1–P4 triage, ServiceNow, Slack bridges, SLA management, ITSM SOPs*

📬 [LinkedIn](#) · 🌐 [GitHub](#)

---

## 📄 License
MIT — free to use, fork, and build on.
