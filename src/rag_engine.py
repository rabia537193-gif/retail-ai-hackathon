"""Task 2: Policy Knowledge Base RAG Engine.

Pipeline:
1. Load .txt policy documents from Hackathon/Knowledge_Base/
2. Clean whitespace and apply paragraph-aware overlapping chunking
3. Embed chunks using SentenceTransformers (all-MiniLM-L6-v2)
4. Store and query vectors in ChromaDB (persistent local vector store)
5. Return ranked chunks with exact file citations and similarity scores
6. Generate grounded, cited answers via Groq API (with extractive fallback if offline)
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KB_DIR = PROJECT_ROOT / "Hackathon" / "Knowledge_Base"
DEFAULT_PERSIST_DIR = PROJECT_ROOT / "outputs" / "chroma_db"
DEFAULT_COLLECTION_NAME = "retail_policy_kb"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@dataclass
class PolicyChunk:
    """Single chunk of a policy document with citation metadata."""

    chunk_id: str
    source_file: str
    policy_title: str
    chunk_index: int
    text: str
    char_count: int
    topic_tags: str

    def citation_label(self) -> str:
        return f"[{self.source_file} · Chunk {self.chunk_index}]"


@dataclass
class RetrievedChunk:
    """Ranked chunk returned from semantic search."""

    chunk_id: str
    source_file: str
    policy_title: str
    chunk_index: int
    text: str
    similarity_score: float
    topic_tags: str

    @property
    def citation(self) -> str:
        return f"[{self.source_file} · Chunk {self.chunk_index}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "policy_title": self.policy_title,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "similarity_score": round(self.similarity_score, 4),
            "topic_tags": self.topic_tags,
            "citation": self.citation,
        }


def _policy_title_from_filename(filename: str) -> str:
    return Path(filename).stem.replace("_", " ").strip()


def _infer_topic_tags(filename: str, text: str) -> str:
    combined = f"{filename} {text}".lower()
    tags: list[str] = []
    keyword_map = {
        "billing": ["refund", "charge", "duplicate", "billing", "payment", "transaction"],
        "delivery": ["delivery", "courier", "karachi", "lahore", "islamabad", "multan", "peshawar", "delay"],
        "fulfillment": ["missing", "incorrect", "48 hours", "photograph", "fulfillment"],
        "returns": ["return", "unopened", "14 days", "earbuds", "proof of purchase"],
        "warranty": ["warranty", "defect", "replacement", "repair", "seven days", "accidental"],
        "catalog": ["price_pkr", "product_id", "cooling", "kitchen", "audio", "office"],
    }
    for tag, words in keyword_map.items():
        if any(w in combined for w in words):
            tags.append(tag)
    return ", ".join(tags) if tags else "general"


def _clean_policy_text(raw: str, is_catalog: bool = False) -> str:
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    if is_catalog:
        # Preserve tabular lines cleanly while normalizing outer spaces
        lines = [line.strip() for line in raw.split("\n") if line.strip()]
        return "\n".join(lines)

    # Collapse indented wrapped lines inside each paragraph
    paragraphs = re.split(r"\n\s*\n", raw.strip())
    cleaned_paras = []
    for para in paragraphs:
        joined = " ".join(line.strip() for line in para.splitlines() if line.strip())
        if joined:
            cleaned_paras.append(re.sub(r"\s+", " ", joined))
    return "\n\n".join(cleaned_paras)


def load_policy_documents(kb_dir: str | Path = DEFAULT_KB_DIR) -> list[dict[str, str]]:
    """Load all .txt knowledge base policy files cleanly."""
    base = Path(kb_dir)
    if not base.exists():
        raise FileNotFoundError(f"Knowledge Base directory not found: {base}")

    docs: list[dict[str, str]] = []
    for path in sorted(base.glob("*.txt")):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        is_catalog = "catalog" in path.name.lower()
        cleaned = _clean_policy_text(raw, is_catalog=is_catalog)
        docs.append(
            {
                "source_file": path.name,
                "policy_title": _policy_title_from_filename(path.name),
                "raw_text": raw,
                "text": cleaned,
                "file_path": str(path),
            }
        )
    return docs


def chunk_policy_documents(
    docs: list[dict[str, str]],
    chunk_size: int = 320,
    chunk_overlap: int = 50,
) -> list[PolicyChunk]:
    """Paragraph- and section-aware chunking optimized for policy retrieval."""
    chunks: list[PolicyChunk] = []

    for doc in docs:
        source_file = doc["source_file"]
        title = doc["policy_title"]
        text = doc["text"]
        is_catalog = "catalog" in source_file.lower()

        if is_catalog:
            # Separate product table rows from trailing warranty policy sentences
            lines = text.splitlines()
            table_lines = [ln for ln in lines if not ln.lower().endswith("warranty.")]
            note_lines = [ln for ln in lines if ln.lower().endswith("warranty.")]
            segments = []
            if table_lines:
                segments.append(
                    "Product Catalog (ID, Name, Category, Price PKR):\n" + "\n".join(table_lines)
                )
            if note_lines:
                segments.append("Product Category Warranty Rules: " + " ".join(note_lines))
        else:
            # Group short paragraphs together up to chunk_size, otherwise split cleanly
            paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
            segments = []
            for p in paragraphs:
                if len(p) <= chunk_size:
                    segments.append(p)
                else:
                    start = 0
                    while start < len(p):
                        end = min(len(p), start + chunk_size)
                        segments.append(p[start:end].strip())
                        if end >= len(p):
                            break
                        start = max(start + 1, end - chunk_overlap)

        for idx, seg in enumerate(segments, start=1):
            uid_seed = f"{source_file}:{idx}:{seg}"
            cid = f"{Path(source_file).stem}_{idx}_{hashlib.md5(uid_seed.encode()).hexdigest()[:6]}"
            chunks.append(
                PolicyChunk(
                    chunk_id=cid,
                    source_file=source_file,
                    policy_title=title,
                    chunk_index=idx,
                    text=seg,
                    char_count=len(seg),
                    topic_tags=_infer_topic_tags(source_file, seg),
                )
            )
    return chunks


class RetailRAGEngine:
    """Semantic search and grounded policy Q&A powered by SentenceTransformers + ChromaDB."""

    def __init__(
        self,
        kb_dir: str | Path = DEFAULT_KB_DIR,
        persist_dir: str | Path = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model: str | None = None,
        chunk_size: int = 320,
        chunk_overlap: int = 50,
    ) -> None:
        self.kb_dir = Path(kb_dir)
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.embedding_model_name = (
            embedding_model or os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.documents: list[dict[str, str]] = load_policy_documents(self.kb_dir)
        self.chunks: list[PolicyChunk] = chunk_policy_documents(
            self.documents, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )

        self._client = None
        self._collection = None
        self._embedder = None
        self.backend = "uninitialized"
        self.init_error: str | None = None

    def _compute_kb_signature(self) -> str:
        payload = "|".join(f"{c.source_file}:{c.chunk_id}:{c.char_count}" for c in self.chunks)
        return hashlib.sha256(f"{self.embedding_model_name}:{payload}".encode()).hexdigest()[:16]

    def initialize(self, force_rebuild: bool = False) -> None:
        """Build or load the persistent ChromaDB index with SentenceTransformers embeddings."""
        if self.backend == "chromadb" and not force_rebuild:
            return

        try:
            import chromadb
            from sentence_transformers import SentenceTransformer

            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            if self._embedder is None:
                self._embedder = SentenceTransformer(self.embedding_model_name)

            kb_sig = self._compute_kb_signature()
            existing_names = [c.name for c in self._client.list_collections()]
            rebuild = force_rebuild or (self.collection_name not in existing_names)

            if not rebuild:
                col = self._client.get_collection(name=self.collection_name)
                meta = col.metadata or {}
                if meta.get("kb_signature") != kb_sig or col.count() != len(self.chunks):
                    rebuild = True
                else:
                    self._collection = col

            if rebuild:
                if self.collection_name in existing_names:
                    self._client.delete_collection(name=self.collection_name)
                self._collection = self._client.create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine", "kb_signature": kb_sig},
                )
                texts = [c.text for c in self.chunks]
                embeddings = self._embedder.encode(texts, normalize_embeddings=True).tolist()
                self._collection.add(
                    ids=[c.chunk_id for c in self.chunks],
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=[
                        {
                            "source_file": c.source_file,
                            "policy_title": c.policy_title,
                            "chunk_index": c.chunk_index,
                            "char_count": c.char_count,
                            "topic_tags": c.topic_tags,
                        }
                        for c in self.chunks
                    ],
                )

            self.backend = "chromadb"
            self.init_error = None
        except Exception as exc:
            # Graceful lexical fallback so UI never crashes if optional native deps fail
            self.backend = "lexical-fallback"
            self.init_error = str(exc)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        policy_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k most relevant policy chunks with exact citations."""
        if self.backend == "uninitialized":
            self.initialize()

        q = (query or "").strip()
        if not q or not self.chunks:
            return []

        if self.backend == "chromadb" and self._collection is not None and self._embedder is not None:
            q_emb = self._embedder.encode([q], normalize_embeddings=True).tolist()
            where = (
                {"source_file": policy_filter}
                if policy_filter and policy_filter != "All"
                else None
            )
            available_k = min(top_k, len(self.chunks))
            if where:
                matching = sum(1 for c in self.chunks if c.source_file == policy_filter)
                available_k = min(top_k, max(matching, 1))

            res = self._collection.query(
                query_embeddings=q_emb,
                n_results=available_k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
            docs = res.get("documents", [[]])[0]
            metas = res.get("metadatas", [[]])[0]
            dists = res.get("distances", [[]])[0]
            ids = res.get("ids", [[]])[0]

            retrieved: list[RetrievedChunk] = []
            for cid, doc_text, meta, dist in zip(ids, docs, metas, dists):
                sim = max(0.0, min(1.0, 1.0 - float(dist)))
                retrieved.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        source_file=str(meta.get("source_file", "")),
                        policy_title=str(meta.get("policy_title", "")),
                        chunk_index=int(meta.get("chunk_index", 1)),
                        text=str(doc_text),
                        similarity_score=sim,
                        topic_tags=str(meta.get("topic_tags", "")),
                    )
                )
            return retrieved

        # Lexical fallback (keyword overlap scoring)
        q_tokens = set(re.findall(r"[a-z0-9]+", q.lower()))
        scored: list[RetrievedChunk] = []
        for c in self.chunks:
            if policy_filter and policy_filter != "All" and c.source_file != policy_filter:
                continue
            c_tokens = set(re.findall(r"[a-z0-9]+", f"{c.policy_title} {c.topic_tags} {c.text}".lower()))
            overlap = len(q_tokens & c_tokens)
            sim = overlap / max(len(q_tokens), 1)
            scored.append(
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    source_file=c.source_file,
                    policy_title=c.policy_title,
                    chunk_index=c.chunk_index,
                    text=c.text,
                    similarity_score=min(1.0, round(sim, 4)),
                    topic_tags=c.topic_tags,
                )
            )
        scored.sort(key=lambda x: x.similarity_score, reverse=True)
        return scored[:top_k]

    def answer_with_rag(
        self,
        query: str,
        api_key: str | None = None,
        model: str | None = None,
        top_k: int = 4,
        policy_filter: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve relevant policy chunks and return a grounded, cited answer."""
        chunks = self.retrieve(query=query, top_k=top_k, policy_filter=policy_filter)
        citations = sorted(set(c.source_file for c in chunks))
        key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
        chosen_model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

        if not chunks:
            return {
                "answer": "No matching policy sections were found in the Knowledge Base for this query.",
                "chunks": [],
                "citations": [],
                "mode": "empty",
            }

        context_block = "\n\n".join(
            f"{c.citation}\n{c.text}" for c in chunks
        )

        if key:
            try:
                from groq import Groq

                client = Groq(api_key=key)
                response = client.chat.completions.create(
                    model=chosen_model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a precise Retail Policy Knowledge Assistant. "
                                "Answer strictly from the provided policy excerpts. "
                                "ALWAYS include inline citations in square brackets such as "
                                "[Warranty_Policy.txt] or [Delivery_Policy.txt · Chunk 1]. "
                                "If the excerpts do not contain the answer, clearly say so without guessing."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Policy Excerpts:\n{context_block}\n\n"
                                f"Customer / Staff Question: {query}\n\n"
                                "Provide a clear, concise, bullet-formatted answer with inline policy citations."
                            ),
                        },
                    ],
                    temperature=0.1,
                    max_tokens=500,
                )
                return {
                    "answer": response.choices[0].message.content.strip(),
                    "chunks": [c.to_dict() for c in chunks],
                    "citations": citations,
                    "mode": f"groq-llm ({chosen_model})",
                    "backend": self.backend,
                }
            except Exception as exc:
                err_note = f"(Groq API unavailable: {exc} — showing retrieved cited excerpts.)\n\n"
            else:
                err_note = ""
        else:
            err_note = ""

        # Clean extractive grounded answer (works offline without Groq key)
        bullets = [
            f"- **{c.policy_title}** {c.citation} *(score: {c.similarity_score:.2f})*:\n  {c.text}"
            for c in chunks
        ]
        answer = (
            f"{err_note}Based on the **Retail Knowledge Base**, here are the most relevant policy rules "
            f"for *\"{query}\"*:\n\n" + "\n\n".join(bullets)
        )
        return {
            "answer": answer,
            "chunks": [c.to_dict() for c in chunks],
            "citations": citations,
            "mode": "local-extractive-rag",
            "backend": self.backend,
        }

    def get_index_stats(self) -> dict[str, Any]:
        if self.backend == "uninitialized":
            self.initialize()
        return {
            "backend": self.backend,
            "embedding_model": self.embedding_model_name,
            "collection_name": self.collection_name,
            "persist_dir": str(self.persist_dir),
            "num_documents": len(self.documents),
            "num_chunks": len(self.chunks),
            "policy_files": [d["source_file"] for d in self.documents],
            "init_error": self.init_error,
        }


if __name__ == "__main__":
    engine = RetailRAGEngine()
    engine.initialize(force_rebuild=True)
    print("Index Stats:", engine.get_index_stats())
    for q in [
        "Can I return opened earbuds for change of mind?",
        "My fan stopped working after 5 days, what is my warranty?",
        "How long does delivery take to Islamabad and Multan?",
    ]:
        print(f"\nQ: {q}")
        res = engine.answer_with_rag(q, top_k=2)
        for ch in res["chunks"]:
            print(f"  {ch['citation']} ({ch['similarity_score']:.3f}): {ch['text'][:110]}...")
