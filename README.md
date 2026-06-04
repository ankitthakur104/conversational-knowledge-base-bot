# Conversational Knowledge Base Bot

  A multi-turn conversational AI system built by Ankit Kumar — AI/GenAI Engineer with 3+ years of experience shipping production LLM and RAG applications.

  ## Overview
  Context-aware chatbot that maintains conversation history, retrieves relevant knowledge base content via RAG, and delivers accurate, grounded responses across sessions.

  ## Features
  - Multi-turn conversation with persistent memory
  - RAG-backed knowledge retrieval (Pinecone + OpenAI embeddings)
  - Context window management for long conversations
  - Intent routing: FAQ / troubleshooting / escalation
  - Confidence thresholding with human handoff triggers
  - FastAPI backend + WebSocket support
  - Session management and conversation logging

  ## Architecture
  ```
  User → Session Manager → Context Builder → RAG Retriever → GPT-4o → Response
  ```

  ## Tech Stack
  Python · LangChain · OpenAI · Pinecone · FastAPI · Redis · WebSockets

  ## Setup
  ```bash
  pip install -r requirements.txt
  cp .env.example .env
  uvicorn main:app --reload
  ```

  ## Metrics
  | Metric | Value |
  |--------|-------|
  | Intent Accuracy | 89% |
  | First-Contact Resolution | 78% |
  | Avg Response Time | <1.5s |

  ## Contact
  **Ankit Kumar** · ankitthakur104@gmail.com · [GitHub](https://github.com/ankitthakur104)
  