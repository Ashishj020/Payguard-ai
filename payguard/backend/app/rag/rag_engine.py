from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.app.core.config import get_settings
from backend.app.core.security import build_safe_prompt, sanitize_untrusted_text

logger = logging.getLogger(__name__)

KB_DIR = Path(__file__).resolve().parent / "knowledge_base"

# Evaluation benchmark with curated queries and expected source documents
RAG_EVAL_BENCHMARK: List[Dict[str, Any]] = [
    {
        "query": "rapid small dollar authorizations testing stolen card validity",
        "expected_sources": ["01_credit_card_fraud.md", "05_transaction_velocity.md"],
        "topic": "Card Testing",
    },
    {
        "query": "account takeover from unseen device and impossible travel distance",
        "expected_sources": ["02_account_takeover.md"],
        "topic": "Account Takeover",
    },
    {
        "query": "card not present ecommerce checkout digital goods risk",
        "expected_sources": ["03_card_not_present_fraud.md"],
        "topic": "CNP Fraud",
    },
    {
        "query": "AI must never automatically freeze accounts or block transactions without human review",
        "expected_sources": ["04_payment_security.md", "08_investigation_procedures.md"],
        "topic": "Responsible AI Guardrails",
    },
    {
        "query": "tx_frequency_24h and spending deviation z-score velocity burst",
        "expected_sources": ["05_transaction_velocity.md"],
        "topic": "Velocity Features",
    },
    {
        "query": "multiple customer accounts sharing one device or NAT IP address false positives",
        "expected_sources": ["06_device_and_ip_risk.md"],
        "topic": "Shared Device & IP Risk",
    },
    {
        "query": "collusive merchant cash out ring round dollar spikes crypto gift cards",
        "expected_sources": ["07_suspicious_merchant_patterns.md"],
        "topic": "Merchant Risk",
    },
    {
        "query": "five stage fraud investigation SOP disposition tiers critical high medium low",
        "expected_sources": ["08_investigation_procedures.md"],
        "topic": "Investigation SOP",
    },
    {
        "query": "prompt injection untrusted documents security controls PCI DSS tokenization",
        "expected_sources": ["04_payment_security.md"],
        "topic": "Payment & AI Security",
    },
    {
        "query": "friendly fraud first party chargeback abuse vs third party stolen card",
        "expected_sources": ["01_credit_card_fraud.md"],
        "topic": "Chargeback Typology",
    },
]


def _chunk_markdown(
    text: str,
    source_file: str,
    chunk_size: int = 165,
    overlap: int = 35,
) -> List[Dict[str, Any]]:
    lines = text.splitlines()
    title = source_file
    source_note = "PayGuard AI Curated Knowledge Base"
    current_section = "Overview"
    sections: List[tuple[str, str]] = []
    buf: List[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and title == source_file:
            title = stripped[2:].strip()
            continue
        if stripped.lower().startswith("source:"):
            source_note = stripped[7:].strip()
            continue
        if stripped.startswith("## "):
            if buf:
                sections.append((current_section, "\n".join(buf).strip()))
                buf = []
            current_section = stripped[3:].strip()
            continue
        buf.append(line)
    if buf:
        sections.append((current_section, "\n".join(buf).strip()))

    chunks: List[Dict[str, Any]] = []
    c_idx = 0
    for sec_name, body in sections:
        words = re.split(r"\s+", body.strip())
        words = [w for w in words if w]
        if not words:
            continue
        if len(words) <= chunk_size:
            chunks.append(
                {
                    "chunk_id": f"{source_file}::c{c_idx}",
                    "source_file": source_file,
                    "title": title,
                    "section": sec_name,
                    "source_note": source_note,
                    "text": " ".join(words),
                }
            )
            c_idx += 1
        else:
            step = max(1, chunk_size - overlap)
            for start in range(0, len(words), step):
                part = words[start : start + chunk_size]
                if len(part) < 25 and start > 0:
                    continue
                chunks.append(
                    {
                        "chunk_id": f"{source_file}::c{c_idx}",
                        "source_file": source_file,
                        "title": title,
                        "section": sec_name,
                        "source_note": source_note,
                        "text": " ".join(part),
                    }
                )
                c_idx += 1
    return chunks


class PayGuardRAGEngine:
    """Semantic RAG engine using Sentence Transformers + FAISS (with explicit TF-IDF fallback)."""

    def __init__(self, kb_dir: Optional[Path] = None, index_dir: Optional[Path] = None) -> None:
        settings = get_settings()
        self.kb_dir = kb_dir or KB_DIR
        self.index_dir = index_dir or (settings.data_dir_path / "processed" / "faiss_index")
        self.embedding_model_name = settings.EMBEDDING_MODEL
        self.documents: List[Dict[str, Any]] = []
        self.chunks: List[Dict[str, Any]] = []
        self.backend_mode: str = "uninitialized"
        self.vector_store_type: str = "none"
        self._embedder = None
        self._faiss_index = None
        self._vectors: Optional[np.ndarray] = None
        self._tfidf: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._eval_cache: Optional[Dict[str, Any]] = None
        self.initialize()

    def initialize(self, force_rebuild: bool = False) -> None:
        self.documents = []
        self.chunks = []
        self.index_dir.mkdir(parents=True, exist_ok=True)

        md_files = sorted(self.kb_dir.glob("*.md"))
        for fp in md_files:
            content = fp.read_text(encoding="utf-8")
            doc_chunks = _chunk_markdown(content, fp.name)
            first_line = content.splitlines()[0].lstrip("# ").strip() if content else fp.name
            self.documents.append(
                {
                    "doc_id": fp.stem,
                    "source_file": fp.name,
                    "title": first_line,
                    "word_count": len(content.split()),
                    "chunk_count": len(doc_chunks),
                    "preview": " ".join(content.split()[:55]) + "...",
                }
            )
            self.chunks.extend(doc_chunks)

        if not self.chunks:
            self.backend_mode = "empty"
            return

        texts = [f"{c['title']} | {c['section']}: {c['text']}" for c in self.chunks]

        # Always fit lightweight TF-IDF backup in case embedding download fails offline
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self._tfidf_matrix = self._tfidf.fit_transform(texts)

        # Try loading Sentence Transformers + FAISS
        vec_cache = self.index_dir / "embeddings.npy"
        meta_cache = self.index_dir / "chunks_meta.json"
        faiss_cache = self.index_dir / "payguard.index"

        try:
            import faiss  # type: ignore

            cache_valid = (
                not force_rebuild
                and vec_cache.exists()
                and meta_cache.exists()
                and faiss_cache.exists()
                and len(json.loads(meta_cache.read_text(encoding="utf-8"))) == len(self.chunks)
            )
            if cache_valid:
                self._faiss_index = faiss.read_index(str(faiss_cache))
                self._vectors = np.load(vec_cache)
                self.backend_mode = f"sentence_transformers_cached ({self.embedding_model_name})"
                self.vector_store_type = "faiss_index_flat_ip"
                logger.info("Loaded cached FAISS index with %d chunks.", len(self.chunks))
                return

            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name)
            embs = self._embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            vecs = np.asarray(embs, dtype=np.float32)
            index = faiss.IndexFlatIP(vecs.shape[1])
            index.add(vecs)

            self._vectors = vecs
            self._faiss_index = index
            faiss.write_index(index, str(faiss_cache))
            np.save(vec_cache, vecs)
            meta_cache.write_text(json.dumps(self.chunks, indent=2), encoding="utf-8")

            self.backend_mode = f"sentence_transformers ({self.embedding_model_name})"
            self.vector_store_type = "faiss_index_flat_ip"
            logger.info("Built FAISS index (%d vectors, dim=%d).", vecs.shape[0], vecs.shape[1])
        except Exception as exc:
            logger.warning(
                "Falling back to TF-IDF cosine retrieval (SentenceTransformers/FAISS unavailable: %s)",
                exc,
            )
            self._faiss_index = None
            self.backend_mode = "tfidf_fallback"
            self.vector_store_type = "in_memory_tfidf_cosine"

    def _ensure_embedder(self):
        if self._embedder is None and "sentence_transformers" in self.backend_mode:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name)

    def search(self, query: str, top_k: int = 4) -> Dict[str, Any]:
        t0 = time.perf_counter()
        safe_q, injection_flagged = sanitize_untrusted_text(query, max_length=600)
        k = max(1, min(int(top_k), len(self.chunks))) if self.chunks else 0
        results: List[Dict[str, Any]] = []

        if k == 0:
            return {
                "query": query,
                "results": [],
                "latency_ms": 0.0,
                "backend_mode": self.backend_mode,
                "vector_store": self.vector_store_type,
                "prompt_injection_sanitized": injection_flagged,
            }

        if self._faiss_index is not None:
            try:
                self._ensure_embedder()
                q_emb = self._embedder.encode([safe_q], normalize_embeddings=True, show_progress_bar=False)
                q_vec = np.asarray(q_emb, dtype=np.float32)
                scores, idxs = self._faiss_index.search(q_vec, k)
                for rank, (score, idx) in enumerate(zip(scores[0], idxs[0], strict=False), start=1):
                    if idx < 0:
                        continue
                    c = self.chunks[int(idx)]
                    results.append(
                        {
                            "rank": rank,
                            "score": round(float(score), 4),
                            "chunk_id": c["chunk_id"],
                            "source_file": c["source_file"],
                            "title": c["title"],
                            "section": c["section"],
                            "citation": f"{c['title']} — {c['section']} ({c['source_file']})",
                            "source_note": c["source_note"],
                            "text": c["text"],
                        }
                    )
            except Exception as exc:
                logger.warning("FAISS query failed, falling back to TF-IDF: %s", exc)

        if not results and self._tfidf is not None and self._tfidf_matrix is not None:
            q_vec = self._tfidf.transform([safe_q])
            sims = (self._tfidf_matrix @ q_vec.T).toarray().ravel()
            top_idxs = np.argsort(sims)[::-1][:k]
            for rank, idx in enumerate(top_idxs, start=1):
                c = self.chunks[int(idx)]
                results.append(
                    {
                        "rank": rank,
                        "score": round(float(sims[int(idx)]), 4),
                        "chunk_id": c["chunk_id"],
                        "source_file": c["source_file"],
                        "title": c["title"],
                        "section": c["section"],
                        "citation": f"{c['title']} — {c['section']} ({c['source_file']})",
                        "source_note": c["source_note"],
                        "text": c["text"],
                    }
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "query": query,
            "sanitized_query": safe_q,
            "prompt_injection_sanitized": injection_flagged,
            "results": results,
            "latency_ms": latency_ms,
            "backend_mode": self.backend_mode,
            "vector_store": self.vector_store_type,
        }

    def synthesize_answer(self, query: str, passages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate grounded answer with citations via Gemini or clearly labeled fallback."""
        settings = get_settings()
        if not passages:
            return {
                "answer": "No relevant knowledge base passages were retrieved for this query.",
                "llm_mode": "deterministic_fallback",
                "citations": [],
            }

        citations = [p["citation"] for p in passages]
        if settings.has_gemini_key:
            try:
                from google import genai

                client = genai.Client(api_key=settings.GEMINI_API_KEY)
                prompt = build_safe_prompt(
                    system_instructions=(
                        "You are PayGuard AI's fraud-policy research assistant. Answer the analyst's "
                        "question using ONLY the retrieved evidence passages. Cite source filenames "
                        "in brackets like [02_account_takeover.md]. Be concise and neutral."
                    ),
                    structured_context={"question": query},
                    untrusted_documents=[f"[{p['source_file']} | {p['section']}] {p['text']}" for p in passages],
                )
                resp = client.models.generate_content(model=settings.GEMINI_MODEL, contents=prompt)
                if resp and getattr(resp, "text", None):
                    return {
                        "answer": resp.text.strip(),
                        "llm_mode": f"gemini ({settings.GEMINI_MODEL})",
                        "citations": citations,
                    }
            except Exception as exc:
                logger.warning("Gemini RAG synthesis failed, using deterministic fallback: %s", exc)

        # Clearly labeled deterministic grounded synthesis
        bullets = []
        for p in passages[:3]:
            snippet = p["text"][:220].rstrip()
            if len(p["text"]) > 220:
                snippet += "..."
            bullets.append(f"- **[{p['source_file']} — {p['section']}]**: {snippet}")
        answer = (
            "*(Deterministic retrieval summary — Gemini API key not configured)*\n\n"
            f"Top grounded evidence retrieved for *\"{query}\"*:\n" + "\n".join(bullets)
        )
        return {
            "answer": answer,
            "llm_mode": "deterministic_fallback",
            "citations": citations,
        }

    def evaluate(self, k: int = 4, force: bool = False) -> Dict[str, Any]:
        if self._eval_cache is not None and not force and self._eval_cache.get("k") == k:
            return self._eval_cache

        recalls, precisions, rrs, latencies = [], [], [], []
        per_query = []

        for item in RAG_EVAL_BENCHMARK:
            res = self.search(item["query"], top_k=k)
            retrieved_sources = [r["source_file"] for r in res["results"]]
            expected = set(item["expected_sources"])
            hits_unique = set(retrieved_sources) & expected
            recall_k = len(hits_unique) / max(len(expected), 1)
            precision_k = sum(1 for s in retrieved_sources if s in expected) / max(len(retrieved_sources), 1)
            rr = 0.0
            for rank, s in enumerate(retrieved_sources, start=1):
                if s in expected:
                    rr = 1.0 / rank
                    break
            recalls.append(recall_k)
            precisions.append(precision_k)
            rrs.append(rr)
            latencies.append(res["latency_ms"])
            per_query.append(
                {
                    "topic": item["topic"],
                    "query": item["query"],
                    "expected_sources": sorted(expected),
                    "retrieved_sources": retrieved_sources,
                    "recall_at_k": round(recall_k, 3),
                    "precision_at_k": round(precision_k, 3),
                    "reciprocal_rank": round(rr, 3),
                    "latency_ms": res["latency_ms"],
                }
            )

        summary = {
            "k": k,
            "num_queries": len(RAG_EVAL_BENCHMARK),
            "num_documents": len(self.documents),
            "num_chunks": len(self.chunks),
            "backend_mode": self.backend_mode,
            "vector_store": self.vector_store_type,
            "recall_at_k": round(float(np.mean(recalls)), 4),
            "precision_at_k": round(float(np.mean(precisions)), 4),
            "mrr": round(float(np.mean(rrs)), 4),
            "avg_latency_ms": round(float(np.mean(latencies)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
            "per_query": per_query,
        }
        self._eval_cache = summary
        return summary

    def list_documents(self) -> List[Dict[str, Any]]:
        return self.documents


_rag_singleton: Optional[PayGuardRAGEngine] = None


def get_rag_engine() -> PayGuardRAGEngine:
    global _rag_singleton
    if _rag_singleton is None:
        _rag_singleton = PayGuardRAGEngine()
    return _rag_singleton
