# AI Chatbot with RAG 🤖

A simple **Retrieval-Augmented Generation (RAG)** chatbot in Python. It answers
questions from a text knowledge base instead of guessing — the core idea behind
modern LLM chatbots that answer from your own documents.

Built by **Banoth Shashikanth**, 2nd year CSE student at IIT BHU, while learning
AI/ML, LLMs, Agentic AI and RAG.

## How it works (architecture)

```
data/knowledge.txt
        │
        ▼
  Chunking            split documents into small overlapping chunks
        │
        ▼
  TF-IDF retrieval    score chunks against the question, take top 3
        │             (scikit-learn if installed, else pure Python)
        ▼
  Generation          answer grounded in the retrieved context
                      • OPENAI_API_KEY set → LLM generates the answer
                      • no key → extractive answer from the best chunk
```

This retrieve-then-generate loop is the foundation of RAG. An **AI agent**
extends the same idea: the LLM plans steps, calls tools (like this retriever),
and loops until the goal is done — the Agentic AI pattern this project is a
first step towards.

## Features

- 📄 Answers only from `data/knowledge.txt` — edit that file to teach it anything
- 🔍 TF-IDF retrieval with cosine similarity (embeddings-lite)
- 🧩 Overlapping document chunking
- 🔑 Optional LLM generation via `OPENAI_API_KEY` (OpenAI-compatible API)
- 🐍 Runs with **zero dependencies** and no internet by default
- 🙅 Says "I don't have information about that" instead of hallucinating

## How to run

```bash
# Interactive chat
python main.py

# Ask one question
python main.py "What is RAG?"
python main.py "Where does Shashikanth study?"

# Optional: scikit-learn backend
pip install -r requirements.txt

# Optional: LLM-generated answers
export OPENAI_API_KEY="your-key"
python main.py "What skills is Shashikanth learning?"
```

## Example

```
Loaded 6 chunks | Retriever: pure-python TF-IDF

You: What is RAG?
Bot: What is RAG?
RAG stands for Retrieval-Augmented Generation. In a RAG system, documents
are split into small chunks and stored in a knowledge base. When a user
asks a question, the system first retrieves the most relevant chunks,
then generates an answer using only that retrieved context...
```

## Skills practised

- **AI / ML** — TF-IDF, cosine similarity, text vectorisation
- **LLMs** — prompt construction with retrieved context, API integration
- **RAG** — chunking, retrieval, grounded generation
- **Agentic AI / AI Agents** — the retrieve → reason → answer loop agents build on
- **Python** — clean, dependency-free code with graceful fallbacks

## Project structure

```
ai-chatbot-rag/
├── main.py               # chunking + retriever + answer generation + CLI
├── data/
│   └── knowledge.txt     # the knowledge base (edit me!)
├── requirements.txt      # optional scikit-learn
└── README.md
```

## Next steps I want to try

- Replace TF-IDF with real embeddings (sentence-transformers) + a vector store
- Add a web UI with Flask
- Turn the retriever into a tool inside an AI agent loop
