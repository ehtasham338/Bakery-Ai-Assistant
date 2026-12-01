# 🥐 Bakery AI Assistant

### Agentic AI | Multi-Agent Architecture | RAG | MCP | FastAPI

An AI-powered assistant for a Bakery Management System, built with Python, FastAPI, LangGraph, Groq, and Model Context Protocol (MCP).

The system uses a multi-agent architecture to understand user queries, route them to specialized agents, retrieve real-time inventory information through external tools, and generate context-grounded answers from bakery knowledge documents using Retrieval-Augmented Generation (RAG).

---

## 📌 Project Overview

The Bakery AI Assistant is designed to make bakery management information accessible through natural language conversations.

Instead of relying on a single general-purpose chatbot, the application uses a Supervisor-based multi-agent workflow. The Supervisor analyzes incoming questions and routes them to the appropriate specialized agent.

The system combines two important approaches:

- **Agentic AI:** Specialized agents handle different business responsibilities and interact with external tools.
- **Retrieval-Augmented Generation (RAG):** Relevant information is retrieved from business documents before generating knowledge-based answers.

For example:

| User Query | Processing Approach |
|---|---|
| How many Cookies are currently in stock? | Inventory Agent + MCP |
| What is the price of Chocolate Fudge Cake? | Knowledge Agent + RAG |
| What are the ingredients of Milk Bread? | Knowledge Agent + RAG |
| What allergens are present in Chicken Patty? | Knowledge Agent + RAG |
| What is the purchase approval policy? | Knowledge Agent + RAG |

**Key architectural decision:** Frequently changing inventory information is retrieved from the existing bakery management API, while fixed product information, recipes, allergens, and business policies are retrieved from PDF knowledge sources.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User] --> B[FastAPI Chat API]
    B --> C[LangGraph Workflow]
    C --> D[Supervisor Agent]

    D --> E[Inventory Agent]
    D --> F[Knowledge Agent]
    D --> G[Order Agent]
    D --> H[Report Agent]

    E --> I[MCP Client]
    I --> J[MCP Server]
    J --> K[Existing .NET Bakery API]

    F --> L[RAG Pipeline]
    L --> M[Hierarchical Retrieval]
    M --> N[Cross-Encoder Reranker]
    N --> O[Context Builder]
    O --> P[LLM Answer Generator]
    P --> Q[Source Attribution]

    Q --> R[Final Response]
    K --> R
```

### Main Components

| Component | Responsibility |
|---|---|
| FastAPI | Exposes the chatbot REST API |
| LangGraph | Orchestrates the multi-agent workflow |
| Supervisor Agent | Determines which agent should handle a query |
| Inventory Agent | Retrieves inventory information |
| Knowledge Agent | Handles knowledge queries through RAG |
| Order Agent | Handles order-related routing and workflows |
| Report Agent | Handles reporting-related routing and workflows |
| MCP | Provides a standardized interface for external tools |
| RAG Pipeline | Retrieves relevant business knowledge and generates grounded answers |

---

## 🧠 Multi-Agent System

The application uses LangGraph to organize specialized agents into a workflow.

### 1. Supervisor Agent

Analyzes user messages and selects the appropriate processing route.

Supported routes:

- `inventory`
- `order`
- `report`
- `knowledge`

### 2. Inventory Agent

Connects with the MCP tool interface to retrieve inventory information from the existing .NET Bakery Management API.

Example:

**Question:**

```text
How many Cookies are currently in stock?
```

**Response:**

```text
The bakery currently has 6 Cookies in stock.
```

### 3. Knowledge Agent

Uses the RAG pipeline to answer questions about:

- Product catalogs
- Product prices
- Recipes and ingredients
- Allergen information
- Business policies
- Administrative documentation

Simple greetings are handled separately, while other knowledge queries are processed through RAG.

### 4. Order Agent

A dedicated agent node for order-related operations and workflows.

### 5. Report Agent

A dedicated agent node for business reporting queries and workflows.

> Note: Order and Report agents are part of the multi-agent architecture; their complete end-to-end business integrations are still under development.

---

## 🔌 Model Context Protocol (MCP)

The project uses Model Context Protocol to connect AI agents with external business tools.

MCP separates the agent's reasoning from the implementation details of the external system.

### MCP Integration Flow

```text
Inventory Agent
      |
      v
   MCP Client
      |
      v
   MCP Server
      |
      v
 get_inventory Tool
      |
      v
Existing .NET Bakery API
      |
      v
Inventory Information
```

The MCP integration supports tool discovery, tool execution, and client lifecycle management.

---

## 📚 Retrieval-Augmented Generation (RAG)

The project implements a document-based RAG pipeline to provide accurate, context-grounded answers from bakery business documentation.

### Knowledge Sources

The system currently uses two PDF documents:

**1. Product Catalog, Recipes & Allergen Guide**

`02_Product_Catalog_Recipes_Allergen_Guide.pdf`

Contains:

- Product catalog information
- Product prices and sizes
- Ingredients and recipes
- Allergen information

**2. Business Policies & Admin Panel Guide**

`03_Business_Policies_Admin_Panel_Guide.pdf`

Contains:

- Business policies
- Purchase approval rules
- Administrative panel documentation

### RAG Processing Pipeline

```text
PDF Documents
      |
      v
Document Loading
      |
      v
Document Processing
      |
      v
Heading Detection
      |
      v
Text Chunking
      |
      v
Embeddings Generation
      |
      v
Vector Storage + BM25 Index
      |
      v
Hybrid / Hierarchical Retrieval
      |
      v
Cross-Encoder Reranking
      |
      v
Context Building
      |
      v
LLM Answer Generation
      |
      v
Source Attribution
      |
      v
Grounded Answer
```

### RAG Components

| Component | Technology / Approach |
|---|---|
| PDF Processing | PyMuPDF |
| Text Embeddings | Sentence Transformers |
| Embedding Model | `all-MiniLM-L6-v2` |
| Embedding Dimensions | 384 |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Hybrid Retrieval | Vector Search + BM25 |
| Result Fusion | Reciprocal Rank Fusion (RRF) |
| Hierarchical Retrieval | Document, section, page, and table-level records |
| Reranking | Cross-Encoder |
| Reranking Model | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Answer Generation | Groq through LiteLLM |
| Source Attribution | Document and page references |

### Retrieval Design

The system combines semantic retrieval and keyword-based retrieval to improve the discovery of relevant document content.

Hierarchical retrieval preserves document structure and supports retrieval from pages, tables, table rows, and complete recipe tables.

A Cross-Encoder reranks retrieved candidates based on their relevance to the user's question before context construction.

The final answer generator uses the selected context and includes document source references where available.

### Grounding Strategy

The system distinguishes between static business knowledge and dynamic operational data.

- Current inventory information comes from the live inventory integration.
- Fixed catalog information and business policies come from the PDF knowledge base.
- The answer generator is instructed not to invent unsupported prices, ingredients, allergens, stock values, or policies.

---

## 🛠️ Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.12+ |
| API Framework | FastAPI |
| ASGI Server | Uvicorn |
| Agent Orchestration | LangGraph |
| LLM Integration | LiteLLM |
| LLM Provider | Groq |
| Configured LLM Model | `groq/openai/gpt-oss-120b` |
| Agent Tool Integration | Model Context Protocol (MCP) |
| Existing Backend | ASP.NET / .NET Web API |
| PDF Processing | PyMuPDF |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Reranking | Cross-Encoder |
| Data Validation | Pydantic |
| Logging | Python Logging |
| Package Management | uv |

---

## 📂 Project Structure

```text
bakery-ai-service/
│
├── app/
│   ├── main.py
│   │
│   ├── api/
│   │   └── chat.py
│   │
│   ├── gateway/
│   │   └── llm_client.py
│   │
│   ├── graph/
│   │   ├── state.py
│   │   ├── supervisor.py
│   │   ├── workflow.py
│   │   └── agents/
│   │       ├── inventory_agent.py
│   │       ├── order_agent.py
│   │       ├── report_agent.py
│   │       └── knowledge_agent.py
│   │
│   ├── mcp_client/
│   │   └── client.py
│   │
│   ├── rag/
│   │   ├── document_loader.py
│   │   ├── document_processor.py
│   │   ├── heading_detector.py
│   │   ├── chunking.py
│   │   ├── embeddings.py
│   │   ├── vector_store.py
│   │   ├── bm25_retriever.py
│   │   ├── hybrid_retriever.py
│   │   ├── document_tree.py
│   │   ├── hierarchical_retriever.py
│   │   ├── reranker.py
│   │   ├── context_builder.py
│   │   ├── source_attribution.py
│   │   ├── answer_generator.py
│   │   └── rag_pipeline.py
│   │
│   ├── guardrails/
│   │   ├── input_guard.py
│   │   └── output_guard.py
│   │
│   └── observability/
│       └── tracing.py
│
├── mcp_server/
│   └── bakery_tools.py
│
├── data/
│   ├── documents/
│   └── document_tree.json
│
├── logs/
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## ⚙️ Getting Started

### Prerequisites

Make sure the following are installed:

- Python 3.12 or later
- Git
- uv package manager
- Access to a Groq API key
- Existing Bakery Management .NET API

### 1. Clone the Repository

```bash
git clone https://github.com/ehtasham338/Bakery-Ai-Assistant.git

cd Bakery-Ai-Assistant
```

### 2. Install Dependencies

```bash
uv sync
```

### 3. Configure Environment Variables

Create a `.env` file in the project root.

Use `.env.example` as a reference.

Configure the required environment variables, including:

```env
GROQ_API_KEY=your_groq_api_key
BAKERY_API_BASE_URL=https://localhost:7157
```

Configure any additional authentication and application settings required by your environment.

**Security:** Never commit your actual `.env` file or API credentials to GitHub.

### 4. Configure the Bakery Management API

Make sure your existing .NET Bakery Management API is running and accessible.

Update `BAKERY_API_BASE_URL` to match your local or deployed API address.

### 5. Start the AI Service

```bash
uv run uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

### 6. Open API Documentation

FastAPI Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

---

## 🔗 API Usage

### Chat Endpoint

**Method:** `POST`

**Endpoint:**

```text
/v1/chat
```

### Request Body

```json
{
  "message": "What is the price of Chocolate Fudge Cake?",
  "session_id": "demo-session-001"
}
```

### Example Response — Knowledge Agent

```json
{
  "reply": "The Chocolate Fudge Cake (Code CK-001) is priced at PKR 1,650 for the 1 lb size. [SOURCE 1]",
  "route": "knowledge"
}
```

### Example Response — Inventory Agent

```json
{
  "reply": "The bakery currently has 6 Cookies in stock.",
  "route": "inventory"
}
```

The chat endpoint uses API-key authentication configured by the application.

---

## 🛡️ Guardrails and Logging

The application includes basic input and output validation.

### Input Guardrails

- Input type validation
- Empty message validation
- Maximum message length
- Control-character checks
- Basic suspicious prompt-injection pattern detection

### Output Guardrails

- Empty response validation
- Output length validation
- Credential and secret pattern detection
- Internal error pattern detection
- Basic PII pattern detection

### Logging

The application uses Python's logging framework with console and rotating file handlers.

Logs are written to the local `logs/` directory.

---

## 🧪 Implementation and Testing Status

The following functionality has been implemented and tested at different stages:

| Feature | Status |
|---|---|
| FastAPI chat endpoint | Tested |
| LangGraph workflow | Integrated |
| Supervisor routing | Tested for knowledge and inventory queries |
| Inventory Agent with MCP | End-to-end tested |
| Knowledge Agent with RAG | End-to-end tested |
| PDF loading and processing | Validated |
| Text chunking and embeddings | Validated |
| ChromaDB vector storage | Implemented |
| BM25 and hybrid retrieval | Validated |
| Hierarchical retrieval | Validated |
| Cross-Encoder reranking | Integration tested |
| Context construction | Implemented |
| Grounded answer generation | Tested |
| PDF source attribution | End-to-end tested |
| Input/output guardrails | Implemented |

Order and Report agent business integrations, automated evaluation, and production deployment are planned for subsequent development phases.

---

## 🚀 Future Improvements

- Complete end-to-end Order Agent integration.
- Complete Report Agent integration.
- Build an automated RAG evaluation framework.
- Evaluate retrieval relevance and answer faithfulness.
- Add comprehensive agent-routing evaluation.
- Introduce persistent conversation storage.
- Improve observability and distributed tracing.
- Add streaming responses.
- Strengthen authentication and authorization.
- Containerize services with Docker.
- Prepare production deployment and monitoring.

---

## 🔐 Security Notes

- Store API keys and credentials in environment variables.
- Never commit `.env` files.
- Keep authentication secrets private.
- Validate incoming user messages and generated responses.
- Configure API access according to your deployment environment.

---

## 👨‍💻 Author

**Ehtasham Anwar**

Software Engineer | .NET Developer | Agentic AI & RAG

GitHub: [@ehtasham338](https://github.com/ehtasham338)

---

## 📄 License

A license has not yet been specified for this project. All rights remain with the respective owner unless a license is added.
