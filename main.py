"""
AI Chatbot with RAG (Retrieval-Augmented Generation)

A simple, beginner-friendly RAG chatbot:
1. Loads a text knowledge base (data/knowledge.txt)
2. Splits it into chunks
3. Retrieves the most relevant chunks for a question using TF-IDF
   (scikit-learn if installed, otherwise a pure-Python TF-IDF)
4. Generates an answer from the retrieved context:
   - If an LLM API key is set in the environment (OPENAI_API_KEY),
     the retrieved context + question are sent to the LLM.
   - Otherwise, an extractive answer is built from the top chunks,
     so the project runs with no API key and no internet.

Usage:
    python main.py                      # interactive chat
    python main.py "What is RAG?"       # ask one question
"""

import math
import os
import re
import sys
from collections import Counter

KNOWLEDGE_PATH = os.path.join(os.path.dirname(__file__), "data", "knowledge.txt")
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "who", "where",
    "when", "why", "how", "do", "does", "did", "in", "on", "of", "to",
    "and", "or", "for", "with", "about", "tell", "me", "please",
}


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def chunk_documents(text, chunk_size=60, overlap=15):
    """Split text into overlapping word chunks, keeping paragraphs together."""
    chunks = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        words = paragraph.split()
        if not words:
            continue
        if len(words) <= chunk_size:
            chunks.append(paragraph.strip())
            continue
        step = chunk_size - overlap
        for start in range(0, len(words), step):
            chunks.append(" ".join(words[start:start + chunk_size]))
    return chunks


class TfidfRetriever:
    """TF-IDF retriever. Uses scikit-learn when available, else pure Python."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.backend = "pure-python TF-IDF"
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            self._cosine = cosine_similarity
            self._vectorizer = TfidfVectorizer(stop_words="english")
            self._matrix = self._vectorizer.fit_transform(chunks)
            self.backend = "scikit-learn TF-IDF"
        except ImportError:
            self._build_pure_python()

    def _build_pure_python(self):
        self._docs = [Counter(tokenize(c)) for c in self.chunks]
        n = len(self.chunks)
        df = Counter()
        for doc in self._docs:
            df.update(doc.keys())
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        self._vectors = [self._vectorize(doc) for doc in self._docs]

    def _vectorize(self, counts):
        vec = {t: (1 + math.log(c)) * self._idf.get(t, 0.0)
               for t, c in counts.items() if t in self._idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def retrieve(self, question, top_k=3):
        """Return [(chunk, score), ...] sorted by relevance."""
        if self.backend.startswith("scikit"):
            q = self._vectorizer.transform([question])
            scores = self._cosine(q, self._matrix)[0]
            ranked = sorted(range(len(self.chunks)),
                            key=lambda i: scores[i], reverse=True)
            return [(self.chunks[i], float(scores[i]))
                    for i in ranked[:top_k] if scores[i] > 0]
        q_vec = self._vectorize(Counter(tokenize(question)))
        scored = []
        for chunk, vec in zip(self.chunks, self._vectors):
            score = sum(q_vec[t] * vec.get(t, 0.0) for t in q_vec)
            if score > 0:
                scored.append((chunk, score))
        return sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]


def generate_answer(question, retrieved):
    """Generate an answer grounded in the retrieved chunks.

    Uses an LLM API only if OPENAI_API_KEY is set; otherwise extractive.
    """
    if not retrieved:
        return "I don't have information about that in my knowledge base yet."
    context = "\n\n".join(chunk for chunk, _ in retrieved)

    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        try:
            return _llm_answer(question, context, api_key)
        except Exception as exc:  # fall back to extractive on any API error
            print(f"[LLM call failed ({exc}); using extractive answer]")

    # Extractive answer: the single most relevant chunk, with sources noted.
    best_chunk, best_score = retrieved[0]
    lines = [best_chunk, "", f"(Retrieved {len(retrieved)} chunk(s), "
             f"top relevance score {best_score:.2f}. "
             "Set OPENAI_API_KEY for LLM-generated answers.)"]
    return "\n".join(lines)


def _llm_answer(question, context, api_key):
    """Optional LLM generation (OpenAI-compatible chat API via stdlib only)."""
    import json
    import urllib.request

    payload = json.dumps({
        "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "messages": [
            {"role": "system",
             "content": "Answer using only the provided context. "
                        "If the context has no answer, say so."},
            {"role": "user",
             "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    }).encode()
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)
    return data["choices"][0]["message"]["content"].strip()


def main():
    with open(KNOWLEDGE_PATH, encoding="utf-8") as f:
        chunks = chunk_documents(f.read())
    retriever = TfidfRetriever(chunks)
    print(f"Loaded {len(chunks)} chunks | Retriever: {retriever.backend}")

    def ask(question):
        print(f"\nYou: {question}")
        print(f"Bot: {generate_answer(question, retriever.retrieve(question))}")

    if len(sys.argv) > 1:  # one-shot mode: python main.py "question"
        ask(" ".join(sys.argv[1:]))
        return
    print("Ask me anything about the knowledge base. Type 'exit' to quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit", ""}:
            break
        print(f"Bot: {generate_answer(question, retriever.retrieve(question))}")


if __name__ == "__main__":
    main()
