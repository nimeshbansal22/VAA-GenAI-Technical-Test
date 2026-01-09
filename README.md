[CandidateREADME.md](https://github.com/user-attachments/files/24526262/CandidateREADME.md)
# VAA GenAI Technical Test – RAG Help Assistant

A **Retrieval Augmented Generation (RAG)** system for answering customer support queries about airline policies. Built with FastAPI, ChromaDB, OpenAI GPT-3.5, and comprehensive quality evaluation metrics.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109.0-green.svg)](https://fastapi.tiangolo.com/)

---

## Overview

This system retrieves relevant information from airline help documentation and generates accurate, context-aware responses using a RAG pipeline. It features:

- **Dual Endpoints**: Fast production endpoint (`/help-assistant`) and detailed evaluation endpoint (`/evaluate`)
- **Quality Metrics**: 5-metric evaluation system for response quality assessment
- **Vector Search**: Semantic similarity search using ChromaDB and sentence-transformers
- **Production-Ready**: Comprehensive error handling, logging, validation, and testing

---

## Features

### Core Capabilities
- 🔍 **Semantic Search**: Vector-based document retrieval using sentence-transformers embeddings
- 🤖 **RAG Pipeline**: Context-aware response generation with OpenAI GPT-3.5-turbo
- 📊 **Quality Evaluation**: Multi-metric assessment (groundedness, relevance, citation accuracy, completeness)
- 🎯 **Source Attribution**: Automatic citation of source documents with confidence scores
- ⚡ **Dual Endpoints**: Optimized production endpoint + comprehensive evaluation endpoint

### Technical Features
- 🔧 **Clean Architecture**: Service-oriented design with clear separation of concerns
- 🧪 **Comprehensive Testing**: Unit, integration, and end-to-end tests coverage
- 📝 **Auto-Generated Docs**: Interactive OpenAPI/Swagger documentation
- 🏥 **Health Monitoring**: Health check and statistics endpoints
- 🔐 **Input Validation**: Pydantic-based request/response validation
- 📦 **Smart Chunking**: Configurable overlap-based document chunking for better context

---

## 🏗️ Architecture

### High-Level Architecture

```
┌─────────────┐
│   Client    │
└──────┬──────┘
       │
       ▼
┌──────────────────────────────────┐
│    FastAPI Application           │
│  - /help-assistant (Fast)        │
│  - /evaluate (With Metrics)      │
│  - /health, /stats               │
└──────┬───────────────────────────┘
       │
       ▼
┌──────────────────────────────────┐
│      RAG Service Layer           │
│  Query → Retrieve → Generate     │
│  → Optional Evaluation           │
└──────┬───────────────────────────┘
       │
   ┌───┴───┬──────────┬───────────┐
   ▼       ▼          ▼           ▼
┌────┐ ┌─────┐ ┌────────┐ ┌──────────┐
│Vec │ │ LLM │ │Prompt  │ │Evaluator │
│Stor│ │ Svc │ │Service │ │          │
└──┬─┘ └──┬──┘ └────────┘ └──────────┘
   │      │
   ▼      ▼
[ChromaDB][OpenAI]
```

### RAG Pipeline Flow

1. **Query Embedding**: Convert user query to vector using sentence-transformers
2. **Vector Search**: Find top-K most similar documents in ChromaDB
3. **Context Assembly**: Combine retrieved documents with metadata
4. **Prompt Engineering**: Create context-aware prompt with instructions
5. **LLM Generation**: Generate response using OpenAI GPT-3.5-turbo
6. **Optional Evaluation**: Calculate quality metrics (if using `/evaluate` endpoint)

---

## 📁 Project Structure

```
vaa-genai-technical-test-master/
|
|
app/
├── evaluation/
│   └── evaluator.py          # Quality scoring system
├── scripts/
│   └── run_evaluation.py     # Demo script to see it in action
├── seed_data/
│   └── help_content.json     # The airline help docs
├── services/
│   ├── chunking.py           # Splits docs into digestible chunks
│   ├── embedding_service.py  # Converts text to vectors
│   ├── llm_service.py        # Talks to OpenAI
│   ├── rag_service.py        # Orchestrates everything
│   └── vector_store.py       # Manages the search database
├── utils/
│   ├── exceptions.py         # Custom error types
│   └── logger.py             # Logging setup
├── config.py                 # All the settings
├── data.py                   # Loads the help content  
├── main.py                   # FastAPI app (where the magic happens)
├── prompt.py                 # Crafts prompts for ChatGPT
├── schemas.py                # API request/response models
└── vector_store.py           # Another vector store file
tests/
├── evaluate_endpoint.py      # Tests for the /evaluate endpoint
├── test_api.py              # Tests for API endpoints
├── test_evaluation.py        # Tests for quality metrics
├── test_integration.py       # End-to-end tests
└── test_services.py          # Tests for individual services
.env                          # Your secrets (API keys, etc.)
requirements.txt              # All the Python packages needed
```

---

## Getting Started

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)
- OpenAI API Key ([Get one here](https://platform.openai.com/api-keys))

### Installation

**1. Clone the repository**
```bash
git clone https://github.com/yourusername/vaa-genai-technical-test.git
cd vaa-genai-technical-test-master
```

**2. Create and activate virtual environment**
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

In `.env` file:
```env
OPENAI_API_KEY=sk-proj-your-actual-key-here
```

### Running the Application

**Start the server:**
using uvicorn:
```bash
uvicorn app.main:app --reload --host localhost --port 8000
```

**Access the application:**
- API: http://localhost:8000
- Interactive Docs: http://localhost:8000/docs
- Health Check: http://localhost:8000/health

---

## 🔌 API Endpoints

### 1. `/help-assistant` - Production Endpoint
Fast endpoint optimized for production use. **Does not include evaluation metrics.**

**Request:**
```bash
curl -X POST "http://localhost:8000/help-assistant" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the baggage allowance?"}'
```

**Response:**
```json
{
  "answer": "Economy passengers are allowed one checked bag up to 23kg...",
  "sources": ["baggage_001"],
  "confidence": 0.87,
  "retrieved_chunks": 2
}
```

---

### 2. `/evaluate` - Evaluation Endpoint
Comprehensive endpoint with detailed quality metrics. **Use for testing and quality monitoring.**

**Request:**
```bash
curl -X POST "http://localhost:8000/evaluate" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the baggage allowance?"}'
```

**Response:**
```json
{
  "query": "What is the baggage allowance?",
  "answer": "Economy passengers are allowed one checked bag up to 23kg...",
  "sources": ["baggage_001"],
  "confidence": 0.87,
  "retrieved_chunks": 2,
  "evaluation_metrics": {
    "groundedness": 0.90,
    "relevance": 0.92,
    "citation_accuracy": 0.80,
    "completeness": 0.88,
    "overall_score": 0.89
  }
}
```

---

### 3. Other Endpoints
- **`GET /health`**: Health check
- **`GET /stats`**: System statistics
- **`GET /`**: API information

---

## 📊 Evaluation Metrics

The system evaluates response quality across 5 dimensions:

| Metric | Weight | Description |
|--------|--------|-------------|
| **Groundedness** | 30% | Prevents hallucination - checks if answer is based on retrieved context |
| **Relevance** | 30% | Measures if answer addresses the user's question |
| **Citation Accuracy** | 20% | Checks if sources are properly referenced |
| **Completeness** | 20% | Evaluates if answer is well-formed and complete |
| **Overall Score** | - | Weighted average of all metrics |

**Score Interpretation:**
- **0.8-1.0**: Excellent ✅
- **0.6-0.8**: Good ✅
- **0.4-0.6**: Acceptable ⚠️
- **0.0-0.4**: Poor ❌

---

## 🧪 Testing

### Run All Tests
```bash
python -m pytest tests -v
```

### Run Specific Tests
```bash
# Service layer tests
python -m pytest tests/test_services.py -v

# API endpoint tests
python -m pytest tests/test_api.py -v

# Integration tests
python -m pytest tests/test_integration.py -v

# Evaluation tests
python -m pytest tests/test_evaluation.py -v
python -m pytest tests/test_evaluate_endpoint.py -v

```

### Run Evaluation Demo
```bash
python -m app.scripts.run_evaluation
```

---

## 💡 Usage Examples

### Python Client Example

```python
import requests

BASE_URL = "http://localhost:8000"

# Production query (fast, no metrics)
response = requests.post(
    f"{BASE_URL}/help-assistant",
    json={"query": "What is the baggage allowance?"}
)
print(response.json()["answer"])

# Evaluation query (includes metrics)
response = requests.post(
    f"{BASE_URL}/evaluate",
    json={"query": "What is the baggage allowance?"}
)

data = response.json()
print(f"Answer: {data['answer']}")
print(f"Overall Score: {data['evaluation_metrics']['overall_score']:.2f}")
```

### Batch Quality Monitoring

```python
test_queries = [
    "What is the baggage allowance?",
    "How much does excess baggage cost?",
    "Can I change my flight?",
]

for query in test_queries:
    response = requests.post(f"{BASE_URL}/evaluate", json={"query": query})
    score = response.json()["evaluation_metrics"]["overall_score"]
    print(f"Query: {query}")
    print(f"Score: {score:.3f}\n")
```

---

## ⚙️ Configuration

Key configuration options in `.env`:

```env
# Required
OPENAI_API_KEY=your_key_here

# Optional (defaults provided)
CHUNK_SIZE=500              # Document chunk size
CHUNK_OVERLAP=50            # Overlap between chunks
TOP_K_RESULTS=3             # Number of documents to retrieve
CONFIDENCE_THRESHOLD=0.5    # Minimum confidence threshold
MAX_TOKENS=250              # Max tokens in response
TEMPERATURE=0.3             # LLM temperature (0-1)
```

---

## 🔧 Troubleshooting

### Common Issues

**1. OpenAI API Key Error**
```
ValidationError: openai_api_key Field required
```
Solution: Ensure `.env` file exists in project root with `OPENAI_API_KEY=your_key`

**2. Module Import Error**
```
ModuleNotFoundError: No module named 'app'
```
Solution: Run from project root directory and activate virtual environment

**3. Port Already in Use**
```
Error: Address already in use
```
Solution: Use different port `uvicorn app.main:app --port 8001`

**4. ChromaDB Permission Error**
Solution: Check write permissions for `./data/chroma_db` or delete and restart

---

## 📚 Documentation

- **Interactive API Docs**: http://localhost:8000/docs (Swagger UI)
- **Alternative Docs**: http://localhost:8000/redoc
- **Evaluation Details**: See `/evaluate` endpoint for metric explanations

---

## 📝 Technical Notes

### Technologies Used
- **FastAPI**: Modern web framework for building APIs
- **ChromaDB**: Vector database for similarity search
- **Sentence-Transformers**: Embedding generation (all-MiniLM-L6-v2)
- **OpenAI**: GPT-3.5-turbo for response generation
- **Pydantic**: Data validation and settings management
- **Pytest**: Testing framework

### Design Decisions
- **Separate endpoints** for production speed vs. evaluation depth
- **Service-oriented architecture** for maintainability
- **Chunking with overlap** for better context preservation
- **Multi-metric evaluation** for comprehensive quality assessment
- **ChromaDB** for simplicity and local development

### Performance
- Average response time: 2-3 seconds (includes LLM call)
- Vector search: <100ms
- Evaluation overhead: ~500ms additional
- Recommended: Use `/help-assistant` for production, `/evaluate` for monitoring

---

## 📄 License

This project is a technical assessment for VAA.

---

## 👤 Author

Technical assessment submission for AI Software Developer position at VAA.

---
