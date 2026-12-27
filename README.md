# AI Chatbot with RAG 🤖

A simple **Retrieval-Augmented Generation (RAG)** chatbot. It answers
questions from a text knowledge base instead of guessing — the core idea behind
modern LLM chatbots that answer from your own documents.

Built by **Banoth Shashikanth**, 2nd year CSE student at IIT BHU, while learning
AI/ML, LLMs, Agentic AI and RAG.

## 🌐 Live website

**👉 https://shashibanoth868-dot.github.io/ai-chatbot-rag/**

Open it in Chrome on phone or laptop — no install, no API key. The live site
runs the whole RAG pipeline in your browser:

- 💬 Chat UI with suggested questions
- 🔍 Real TF-IDF retrieval with cosine similarity in JavaScript
- 📚 Every answer shows the **retrieved sources with relevance scores**
- 📄 Upload your own **.txt** file or paste text, then ask questions from it
  (it stays in your browser — nothing is uploaded to a server)
- 🙅 Says "I don't have information about that" instead of hallucinating

> **Honest limits:** the live site is extractive TF-IDF RAG with **no API key
> and no LLM**, so answers are quoted from the knowledge base rather than
> rewritten by a language model. The Python version below optionally supports
> LLM-generated answers when a key is set.

## How it works (architecture)

```
data/knowledge.txt
        │
        ▼
  Chunking            split documents into small overlapping chunks
        │
        ▼
  TF-IDF retrieval    score chunks against the question, take top 3
        │             (browser: pure JavaScript · Python: scikit-learn
        │              if installed, else pure Python)
        ▼
  Generation          answer grounded in the retrieved context
                      • live site → extractive answer + sources shown
                      • Python + OPENAI_API_KEY → LLM generates the answer
                      • Python, no key → extractive answer from best chunk
```

This retrieve-then-generate loop is the foundation of RAG. An **AI agent**
extends the same idea: the LLM plans steps, calls tools (like this retriever),
and loops until the goal is done — the Agentic AI pattern this project is a
first step towards.

## Features

- 📄 Answers only from the knowledge base — edit `data/knowledge.txt`, or
  upload/paste your own text on the live site, to teach it anything
- 🔍 TF-IDF retrieval with cosine similarity (embeddings-lite)
- 🧩 Overlapping document chunking
- 📚 Retrieved sources with relevance scores shown for every answer
- 🔑 Optional LLM generation in the Python version via `OPENAI_API_KEY`
  (OpenAI-compatible API)
- 🐍 Python version runs with **zero dependencies** and no internet by default
- 🙅 Says "I don't have information about that" instead of hallucinating

## How to run

### Live website (easiest)

Open https://shashibanoth868-dot.github.io/ai-chatbot-rag/ — or open
`index.html` from this repo in Chrome. When served, the page loads
`data/knowledge.txt`; opened locally it falls back to an embedded copy.

### Python CLI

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

On Windows PowerShell, set the key with `$env:OPENAI_API_KEY="your-key"`.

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
- **Web development** — responsive HTML/CSS/JavaScript chat UI, GitHub Pages

## Project structure

```
ai-chatbot-rag/
├── index.html            # live website (GitHub Pages)
├── style.css             # warm charcoal + amber theme, responsive
├── script.js             # browser TF-IDF RAG + chat UI
├── main.py               # Python CLI: chunking + retriever + generation
├── data/
│   └── knowledge.txt     # the knowledge base (edit me!)
├── requirements.txt      # optional scikit-learn for the Python version
└── README.md
```

## Next steps I want to try

- Replace TF-IDF with real embeddings (sentence-transformers) + a vector store
- Turn the retriever into a tool inside an AI agent loop
