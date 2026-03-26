# Research Assistant — RAG Application

An AI-powered research assistant built with **FastAPI**, **LangGraph**, **ChromaDB**, and **Groq LLM**. Upload documents (PDF, DOCX, TXT), ask research questions, and get accurate answers grounded in your uploaded content — with self-correction and source verification built in.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit Frontend                    │
│              Upload Documents · Ask Questions            │
└────────────────────────┬────────────────────────────────┘
                         │ HTTP (localhost:8000)
┌────────────────────────▼────────────────────────────────┐
│                   FastAPI Backend                        │
│  /api/upload  /api/query  /api/documents  /api/health   │
└──────┬──────────────┬──────────────┬───────────────────┘
       │              │              │
  ┌────▼────┐   ┌─────▼─────┐  ┌───▼────────┐
  │   AWS   │   │ LangGraph  │  │  ChromaDB  │
  │   S3    │   │   Agent    │  │  + BM25    │
  │DynamoDB │   │  (Groq     │  │  Hybrid    │
  │CloudWtch│   │   LLM)     │  │  Retrieval │
  └─────────┘   └─────┬─────┘  └────────────┘
                       │
              ┌────────▼────────┐
              │  Self-Correction │
              │  & Verification  │
              │  (up to 3 revs) │
              └─────────────────┘
```

---

## Features

- **Document Ingestion** — Upload PDF, DOCX, or TXT files; text is extracted, chunked, and embedded automatically
- **Hybrid Retrieval** — Combines vector search (ChromaDB + `all-MiniLM-L6-v2`) with BM25 keyword search for better recall
- **Agentic RAG** — LangGraph orchestrates a multi-step research agent with self-correction (up to 3 revision cycles)
- **AWS Integration** — Files stored in S3, metadata in DynamoDB, logs and metrics in CloudWatch
- **Processing Pipeline** — Real-time status tracking: `UPLOADED → EXTRACTING → CHUNKING → EMBEDDING → READY`

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI + Uvicorn |
| LLM | Groq (`llama-3.3-70b-versatile`) |
| Orchestration | LangGraph |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | ChromaDB |
| Keyword Search | BM25 (rank-bm25) |
| File Storage | AWS S3 |
| Metadata DB | AWS DynamoDB |
| Logging & Metrics | AWS CloudWatch |

---

## Getting Started

### Prerequisites

- Python 3.10+
- AWS account with IAM credentials
- Groq API key ([console.groq.com](https://console.groq.com))

### 1. Clone the repo

```bash
git clone https://github.com/Sandeep45-cyber/Research-Assistant.git
cd Research-Assistant
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example and fill in your values:

```bash
cp .env.example .env
```

```env
# AWS Credentials (IAM user with S3, DynamoDB, CloudWatch permissions)
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_REGION=us-east-2

# AWS Resources (auto-created on first run)
S3_BUCKET_NAME=ragapp-research-assistant
DYNAMODB_TABLE_NAME=ragapp-documents
CLOUDWATCH_LOG_GROUP=ragapp-research-assistant
CLOUDWATCH_LOG_STREAM=api-logs

# Groq LLM
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL_NAME=llama-3.3-70b-versatile

# Embedding Model (local, no API key needed)
EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2

# ChromaDB (local vector store)
CHROMA_PERSIST_DIR=./chroma_db

# App Settings
MAX_REVISIONS=3
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
RETRIEVAL_TOP_K=5
```

> **AWS Resources** — DynamoDB table, CloudWatch log group/stream are created automatically on first startup. Only the S3 bucket and IAM credentials need to be set up manually.

### 5. Run the backend

```bash
uvicorn app.main:app --reload --port 8000
```

### 6. Run the frontend (new terminal)

```bash
source venv/bin/activate
streamlit run frontend/app.py
```

Open your browser at **http://localhost:8501**

---

## Docker (Recommended)

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) and [Docker Compose](https://docs.docker.com/compose/install/)

### 1. Configure environment variables

```bash
cp .env.example .env
# Edit .env with your AWS credentials and Groq API key
```

### 2. Build and run

```bash
docker-compose up --build
```

This starts two containers:

| Service | URL | Description |
|---------|-----|-------------|
| **Backend** | `http://localhost:8000` | FastAPI API |
| **Frontend** | `http://localhost:8501` | Streamlit UI |

### 3. Stop

```bash
docker-compose down          # stop containers (data persists)
docker-compose down -v       # stop containers AND delete ChromaDB data
```

> **Note:** ChromaDB data is stored in a named Docker volume (`ragapp-chroma-data`) and persists across restarts.

---

## AWS IAM Permissions Required

Create an IAM user with the following managed policies:

- `AmazonS3FullAccess`
- `AmazonDynamoDBFullAccess`
- `CloudWatchLogsFullAccess`

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/upload` | Upload a document |
| `POST` | `/api/query` | Ask a research question |
| `GET` | `/api/documents` | List all uploaded documents |
| `GET` | `/api/documents/{id}` | Get document details |
| `DELETE` | `/api/documents/{id}` | Delete a document |
| `GET` | `/api/health` | Health check |

---

## Project Structure

```
ragapp/
├── app/
│   ├── main.py                  # FastAPI entry point
│   ├── config.py                # Settings and env loading
│   ├── models.py                # Pydantic schemas
│   ├── agents/
│   │   ├── graph.py             # LangGraph workflow
│   │   ├── research_agent.py    # Research agent logic
│   │   ├── verification_agent.py
│   │   ├── self_correction.py
│   │   └── state.py
│   ├── processing/
│   │   ├── text_extractor.py    # PDF/DOCX/TXT extraction
│   │   ├── chunker.py           # Text chunking
│   │   └── embedder.py          # Embedding generation
│   ├── retrieval/
│   │   ├── vector_store.py      # ChromaDB integration
│   │   ├── bm25_retriever.py    # BM25 keyword search
│   │   └── hybrid_retriever.py  # Combined retrieval
│   ├── routes/
│   │   ├── upload.py
│   │   ├── documents.py
│   │   └── query.py
│   └── services/
│       ├── s3_service.py        # AWS S3
│       ├── dynamodb_service.py  # AWS DynamoDB
│       └── cloudwatch_service.py# AWS CloudWatch
└── frontend/
    └── app.py                   # Streamlit UI
```

---

## Author

**Rama Venkata Sandeep Chinta**
[GitHub](https://github.com/Sandeep45-cyber) · [LinkedIn](https://www.linkedin.com/in/chinta-sandeep-80927130b/)
