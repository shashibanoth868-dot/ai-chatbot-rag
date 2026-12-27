"use strict";
/*
 * AI Chatbot with RAG — browser version
 *
 * Real browser-side RAG, same idea as main.py:
 *   1. Chunk the knowledge base into small overlapping chunks
 *   2. TF-IDF retrieval with cosine similarity (pure JavaScript)
 *   3. Extractive answer from the best chunk, with retrieved sources
 *
 * Honest limits: no API key and no LLM on this live site, so answers are
 * quoted from the knowledge base. The Python version optionally supports
 * LLM-generated answers when OPENAI_API_KEY is set.
 */

const STOPWORDS = new Set([
  "the", "a", "an", "is", "are", "was", "were", "what", "who", "where",
  "when", "why", "how", "do", "does", "did", "in", "on", "of", "to",
  "and", "or", "for", "with", "about", "tell", "me", "please", "he", "she",
  "it", "its", "this", "that", "i", "you", "my", "your"
]);

// Embedded fallback copy of data/knowledge.txt, so the page also works
// when opened locally (file://) where fetch() cannot read the file.
const DEFAULT_KNOWLEDGE = `About Banoth Shashikanth
Banoth Shashikanth is a 2nd year CSE student at IIT BHU, Varanasi. He is originally from Hyderabad and currently lives in a hostel at IIT BHU. He is learning web development and preparing for internship opportunities.

Skills and interests
Shashikanth is learning HTML, CSS and JavaScript for web development. He is also exploring AI and ML, large language models (LLMs), Agentic AI, AI agents, and RAG (Retrieval-Augmented Generation).

What is RAG?
RAG stands for Retrieval-Augmented Generation. In a RAG system, documents are split into small chunks and stored in a knowledge base. When a user asks a question, the system first retrieves the most relevant chunks, then generates an answer using only that retrieved context. This reduces hallucination because the answer is grounded in real documents.

What is an AI agent?
An AI agent is a program that can plan steps, use tools, and take actions to complete a goal, instead of only replying with text. Agentic AI systems combine an LLM with memory, tools and a planning loop.

Projects
Shashikanth has built a personal portfolio website with HTML, CSS and JavaScript, and a weather app that uses the Open-Meteo API to show live weather and a 5-day forecast for any city. This AI chatbot project demonstrates RAG: it answers questions from this knowledge base file.

Internship goal
Shashikanth is preparing for web developer and AI-related internship opportunities. He is practising spoken English daily and building small projects on GitHub to show what he is learning.`;

function tokenize(text) {
  return (String(text).toLowerCase().match(/[a-z0-9]+/g) || [])
    .filter((w) => !STOPWORDS.has(w));
}

function chunkDocuments(text, chunkSize = 60, overlap = 15) {
  const chunks = [];
  for (const paragraph of String(text).trim().split(/\n\s*\n/)) {
    const words = paragraph.trim().split(/\s+/).filter(Boolean);
    if (!words.length) continue;
    if (words.length <= chunkSize) {
      chunks.push(paragraph.trim());
      continue;
    }
    const step = chunkSize - overlap;
    for (let start = 0; start < words.length; start += step) {
      chunks.push(words.slice(start, start + chunkSize).join(" "));
      if (start + chunkSize >= words.length) break;
    }
  }
  return chunks;
}

class TfidfRetriever {
  constructor(chunks) {
    this.chunks = chunks;
    const docs = chunks.map((c) => {
      const counts = new Map();
      for (const t of tokenize(c)) counts.set(t, (counts.get(t) || 0) + 1);
      return counts;
    });
    const df = new Map();
    for (const doc of docs) {
      for (const term of doc.keys()) df.set(term, (df.get(term) || 0) + 1);
    }
    const n = chunks.length;
    this.idf = new Map();
    for (const [term, count] of df) {
      this.idf.set(term, Math.log((1 + n) / (1 + count)) + 1);
    }
    this.vectors = docs.map((doc) => this.vectorize(doc));
  }

  vectorize(counts) {
    const vec = new Map();
    let norm = 0;
    for (const [term, count] of counts) {
      if (!this.idf.has(term)) continue;
      const value = (1 + Math.log(count)) * this.idf.get(term);
      vec.set(term, value);
      norm += value * value;
    }
    norm = Math.sqrt(norm) || 1;
    for (const [term, value] of vec) vec.set(term, value / norm);
    return vec;
  }

  retrieve(question, topK = 3) {
    const qCounts = new Map();
    for (const t of tokenize(question)) qCounts.set(t, (qCounts.get(t) || 0) + 1);
    const qVec = this.vectorize(qCounts);
    if (!qVec.size) return [];
    const scored = [];
    this.chunks.forEach((chunk, i) => {
      let score = 0;
      for (const [term, value] of qVec) {
        score += value * (this.vectors[i].get(term) || 0);
      }
      if (score > 0) scored.push({ chunk, score, index: i });
    });
    return scored.sort((a, b) => b.score - a.score).slice(0, topK);
  }
}

// Below this cosine score the match is too weak to trust as an answer.
const MIN_SCORE = 0.05;

function answerQuestion(retriever, question) {
  const retrieved = retriever.retrieve(question)
    .filter((r) => r.score >= MIN_SCORE);
  if (!retrieved.length) {
    return {
      found: false,
      answer: "I don't have information about that in my knowledge base yet. " +
        "Try asking about RAG, AI agents, or Shashikanth — or add your own " +
        "text below and ask from that.",
      sources: []
    };
  }
  const best = retrieved[0].chunk;
  // Drop a short heading line (no full stop) so the answer reads cleanly.
  const lines = best.split("\n");
  const body = (lines.length > 1 && lines[0].length <= 60 && !lines[0].includes("."))
    ? lines.slice(1).join("\n").trim()
    : best;
  return { found: true, answer: body, sources: retrieved };
}

/* ---------------- Browser UI (skipped when tested in Node) ---------------- */

if (typeof document !== "undefined") {
  const messagesEl = document.getElementById("messages");
  const composer = document.getElementById("composer");
  const input = document.getElementById("questionInput");
  const sendBtn = document.getElementById("sendBtn");
  const kbStatus = document.getElementById("kbStatus");
  const kbMessage = document.getElementById("kbMessage");
  const fileInput = document.getElementById("fileInput");
  const pasteInput = document.getElementById("pasteInput");

  let retriever = null;
  let kbName = "default knowledge base";

  function setKnowledgeBase(text, name) {
    const chunks = chunkDocuments(text);
    retriever = new TfidfRetriever(chunks);
    kbName = name;
    kbStatus.textContent = `Knowledge base: ${name} · ${chunks.length} chunk${chunks.length === 1 ? "" : "s"}`;
    return chunks.length;
  }

  function addMessage(text, kind, sources) {
    const div = document.createElement("div");
    div.className = `msg msg-${kind}`;
    const p = document.createElement("p");
    p.textContent = text;
    div.appendChild(p);
    if (sources && sources.length) {
      const box = document.createElement("div");
      box.className = "sources";
      const heading = document.createElement("h3");
      heading.textContent = "Retrieved sources";
      box.appendChild(heading);
      sources.forEach((s, i) => {
        const item = document.createElement("div");
        item.className = "source";
        const head = document.createElement("div");
        head.className = "source-head";
        const label = document.createElement("span");
        label.textContent = `Source ${i + 1}`;
        const score = document.createElement("span");
        score.textContent = `relevance ${Math.round(s.score * 100)}%`;
        head.append(label, score);
        const body = document.createElement("p");
        body.textContent = s.chunk;
        item.append(head, body);
        box.appendChild(item);
      });
      div.appendChild(box);
    }
    messagesEl.appendChild(div);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return div;
  }

  function showWelcome() {
    addMessage(
      "Hi! Ask me anything about the knowledge base — try a suggested " +
      "question below, or add your own text and ask from that. " +
      "Every answer shows the sources it came from.",
      "welcome"
    );
  }

  function ask(question) {
    const q = question.trim();
    if (!q || !retriever) return;
    addMessage(q, "user");
    input.value = "";
    sendBtn.disabled = true;
    const typing = document.createElement("div");
    typing.className = "msg msg-bot";
    typing.innerHTML = '<span class="typing" aria-label="Searching the knowledge base"><span></span><span></span><span></span></span>';
    messagesEl.appendChild(typing);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    // Brief pause so the retrieval step is visible, then answer.
    setTimeout(() => {
      typing.remove();
      const result = answerQuestion(retriever, q);
      addMessage(result.answer, "bot", result.sources);
      sendBtn.disabled = false;
      input.focus();
    }, 450);
  }

  composer.addEventListener("submit", (e) => {
    e.preventDefault();
    ask(input.value);
  });

  document.querySelectorAll("[data-question]").forEach((btn) => {
    btn.addEventListener("click", () => ask(btn.dataset.question));
  });

  document.getElementById("clearChat").addEventListener("click", () => {
    messagesEl.innerHTML = "";
    showWelcome();
    input.focus();
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    if (file.size > 2 * 1024 * 1024) {
      kbMessage.textContent = "That file is over 2 MB — please use a smaller .txt file.";
      fileInput.value = "";
      return;
    }
    file.text().then((text) => {
      if (!text.trim()) {
        kbMessage.textContent = "That file looks empty — knowledge base not changed.";
        return;
      }
      const count = setKnowledgeBase(text, file.name);
      kbMessage.textContent = `Now answering from “${file.name}” (${count} chunks). Ask a question above.`;
      addMessage(`Knowledge base changed to your file “${file.name}”. Ask me anything from it.`, "welcome");
    }).catch(() => {
      kbMessage.textContent = "Could not read that file — knowledge base not changed.";
    });
    fileInput.value = "";
  });

  document.getElementById("usePasted").addEventListener("click", () => {
    const text = pasteInput.value;
    if (!text.trim()) {
      kbMessage.textContent = "Paste some text first, then press “Use this text”.";
      pasteInput.focus();
      return;
    }
    const count = setKnowledgeBase(text, "your pasted text");
    kbMessage.textContent = `Now answering from your pasted text (${count} chunks). Ask a question above.`;
    addMessage("Knowledge base changed to your pasted text. Ask me anything from it.", "welcome");
  });

  document.getElementById("resetKb").addEventListener("click", () => {
    loadDefaultKnowledge();
    pasteInput.value = "";
    kbMessage.textContent = "Back to the default knowledge base.";
    addMessage("Knowledge base reset to the default. Ask me about RAG, AI agents, or Shashikanth.", "welcome");
  });

  function loadDefaultKnowledge() {
    // Served (GitHub Pages / local server): read the real file.
    // Opened locally (file://): fetch fails, use the embedded copy.
    fetch("data/knowledge.txt", { cache: "no-cache" })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.text();
      })
      .then((text) => setKnowledgeBase(text, "default knowledge base"))
      .catch(() => setKnowledgeBase(DEFAULT_KNOWLEDGE, "default knowledge base"));
  }

  setKnowledgeBase(DEFAULT_KNOWLEDGE, "default knowledge base");
  loadDefaultKnowledge();
  showWelcome();
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    tokenize, chunkDocuments, TfidfRetriever, answerQuestion, DEFAULT_KNOWLEDGE
  };
}
