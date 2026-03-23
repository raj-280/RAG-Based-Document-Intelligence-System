"""
rag_chain.py — Full RAG pipeline: query expansion + hybrid RRF + rerank + small-to-big.

This is the top-level orchestrator for both ingestion and querying.
It wires together every component built in this project into two public methods:
    query()       — the full RAG retrieval + generation pipeline
    ingest_file() — document loading, chunking, embedding, indexing

Pipeline for query():
    1. Query expansion   — LLM generates 2 alternative phrasings (silent fallback).
    2. Multi-embedding   — embed all 3 query variants with BGE.
    3. Hybrid retrieval  — dense (Pinecone) + sparse (BM25) + RRF, for each embedding.
    4. Merge + dedup     — union of all retrieval runs, deduplicated by chunk_id.
    5. Re-apply RRF      — re-score the merged set to produce a global ranking.
    6. Reranking         — BGE cross-encoder selects the most relevant TOP_K_RERANK.
    7. Small-to-big      — expand each L3 chunk to its L1 parent context.
    8. Prompt + generate — build RAG prompt, call LLM, return structured response.

Pipeline for ingest_file():
    1. Load file         — DocumentProcessor → list[Document].
    2. Chunk             — HierarchicalChunker → list[Chunk] (L3 only returned).
    3. Embed             — Embedder.encode_documents() → list[list[float]].
    4. Upsert Pinecone   — PineconeStore.upsert_chunks().
    5. Rebuild BM25      — BM25Store.build_index() + BM25Store.save().
    6. Save chunker      — HierarchicalChunker.save_stores() for parent walk.
    7. Track all_chunks  — self.all_chunks accumulates all L3 chunks in memory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config.settings import settings
from utils.logger import get_logger
from ingestion.document_processor import DocumentProcessor
from ingestion.chunker import HierarchicalChunker, Chunk
from embeddings.embedder import Embedder
from vectorstore.pinecone_store import PineconeStore
from vectorstore.bm25_store import BM25Store
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import Reranker
from generation.llm import LLMClient
from generation.prompt_builder import PromptBuilder

logger = get_logger(__name__)

# Paths for persisted store files
_BM25_STORE_PATH = settings.BM25_INDEX_DIR / "bm25_store.pkl"
_CHUNKER_STORES_PATH = settings.BM25_INDEX_DIR / "chunker_stores.pkl"


class RAGChain:
    """
    End-to-end RAG pipeline: ingestion + querying with full advanced retrieval.

    Techniques applied:
        - Query expansion (3 query variants for better recall)
        - Hybrid search (dense + sparse)
        - RRF fusion (parameter-free rank merging)
        - Cross-encoder reranking (most accurate final selection)
        - Small-to-big retrieval (L3 search → L1 LLM context)

    Usage:
        chain = RAGChain()
        ingest_result = chain.ingest_file(Path("report.pdf"))
        query_result  = chain.query("What are the revenue figures?")

    Input:
        query():       str + optional history + optional source filter.
        ingest_file(): Path to a PDF or Excel file.

    Output:
        query():       dict with answer, sources, chunks_used, retrieval_method.
        ingest_file(): dict with chunks_created, filename, status.
    """

    def __init__(self) -> None:
        """
        Initialise all pipeline components and restore persisted indexes.

        Startup sequence:
            1. Instantiate all components (models load lazily on first use).
            2. Connect to Pinecone (create index if not exists).
            3. Load BM25 index from disk (if exists).
            4. Load chunker stores from disk (if exists) — enables parent walk.
            5. all_chunks is empty; it accumulates during this session's ingest calls.

        Model loading happens in the embedder and reranker constructors when
        their first encode/predict call is made (lazy by SentenceTransformer).
        In production, call chain.ingest_file() with a dummy doc or
        use dependencies.py's get_rag_chain() which pre-warms everything.
        """
        logger.info("RAGChain.__init__: assembling pipeline...")

        # ── Component instantiation ───────────────────────────────────
        self.document_processor = DocumentProcessor()
        self.chunker = HierarchicalChunker()
        self.embedder = Embedder()
        self.pinecone_store = PineconeStore()
        self.bm25_store = BM25Store()
        self.reranker = Reranker()
        self.llm = LLMClient()
        self.prompt_builder = PromptBuilder()

        # ── Connect vector store ──────────────────────────────────────
        try:
            self.pinecone_store.connect()
        except Exception as exc:
            logger.error(
                "RAGChain.__init__: Pinecone connection failed: %s. "
                "Queries requiring dense retrieval will fail.",
                exc,
            )

        # ── Wire retriever ────────────────────────────────────────────
        self.retriever = HybridRetriever(
            pinecone_store=self.pinecone_store,
            bm25_store=self.bm25_store,
        )

        # ── Restore persisted indexes ─────────────────────────────────
        self.bm25_store.load(_BM25_STORE_PATH)
        self.chunker.load_stores(_CHUNKER_STORES_PATH)

        # all_chunks: in-memory list of this session's ingested L3 chunks
        self.all_chunks: list[Chunk] = []

        logger.info("RAGChain.__init__: pipeline ready.")

    # ── Query ─────────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        chat_history: list[dict] | None = None,
        filter_sources: list[str] | None = None,
    ) -> dict:
        """
        Run the full RAG query pipeline and return a structured response.

        Enhanced pipeline with 4 new capabilities:

        0. Conversational detection (NEW):
            If the message is a greeting or casual chat, skip RAG entirely
            and respond conversationally via LLM directly.

        1. Query rewriting (NEW):
            If chat history exists, rewrite the question to be self-contained
            so follow-up questions like "show me the figure of it" become
            "show me the Transformer architecture figure diagram".

        2. Query expansion (existing):
            LLM generates 2 alternative phrasings of the rewritten question.

        3. Hybrid retrieval + RRF + reranking (existing):
            Dense + sparse retrieval, RRF fusion, cross-encoder reranking.

        4. Relevance check + general knowledge fallback (NEW):
            If the top reranked chunk scores below RELEVANCE_THRESHOLD,
            the question is answered from general knowledge and clearly
            labelled as such. User always knows where the answer came from.

        5. Small-to-big expansion + LLM generation (existing).

        Args:
            question       (str):            User's question.
            chat_history   (list[dict]|None): Prior conversation turns.
            filter_sources (list[str]|None):  Restrict retrieval to these files.

        Returns:
            dict:
                answer           (str):       LLM-generated answer.
                sources          (list[str]): "filename (page N)" citations.
                chunks_used      (list[dict]): Final reranked chunks.
                retrieval_method (str):        Description of pipeline path.
                answer_source    (str):        "document", "general", or "conversational"
        """
        from generation.prompt_builder import RELEVANCE_THRESHOLD

        chat_history = chat_history or []
        logger.info("RAGChain.query: question='%s...'", question[:80])

        # ── Step 0: Conversational detection ─────────────────────────
        if self.prompt_builder.is_conversational(question):
            logger.info("RAGChain.query: conversational message — skipping RAG")
            conv_prompt = self.prompt_builder.build_conversational_prompt(
                question=question,
                chat_history=chat_history,
            )
            try:
                answer = self.llm.generate(conv_prompt, max_tokens=300)
            except Exception as exc:
                answer = "Hello! How can I help you with your documents today?"
                logger.error("RAGChain.query: conversational LLM failed: %s", exc)
            return {
                "answer":           answer,
                "sources":          [],
                "chunks_used":      [],
                "retrieval_method": "conversational (RAG skipped)",
                "answer_source":    "conversational",
            }

        # ── Step 1: Query rewriting (if history exists) ───────────────
        retrieval_question = question
        if chat_history:
            try:
                rewrite_prompt = self.prompt_builder.build_query_rewrite_prompt(
                    question=question,
                    chat_history=chat_history,
                )
                rewritten = self.llm.generate(rewrite_prompt, max_tokens=100)
                rewritten = rewritten.strip().strip('"').strip("'")
                if rewritten and len(rewritten) > 5 and rewritten != question:
                    logger.info(
                        "RAGChain.query: rewritten '%s' → '%s'",
                        question[:60], rewritten[:60],
                    )
                    retrieval_question = rewritten
            except Exception as exc:
                logger.warning(
                    "RAGChain.query: query rewrite failed (%s) — using original", exc
                )

        # ── Step 2: Query expansion ───────────────────────────────────
        all_queries = [retrieval_question]
        try:
            expansion_prompt = self.prompt_builder.build_query_expansion_prompt(
                retrieval_question
            )
            expansion_response = self.llm.generate(expansion_prompt, max_tokens=200)
            clean_response = expansion_response.strip().strip("```json").strip("```").strip()
            parsed = json.loads(clean_response)
            alternatives = parsed.get("alternatives", [])
            if isinstance(alternatives, list):
                all_queries += [a for a in alternatives if isinstance(a, str) and a.strip()]
                logger.debug("RAGChain.query: expanded to %d queries", len(all_queries))
        except Exception as exc:
            logger.warning("RAGChain.query: query expansion failed (%s)", exc)

        # ── Step 3: Embed all query variants ─────────────────────────
        query_embeddings: list[list[float]] = []
        for q in all_queries:
            try:
                query_embeddings.append(self.embedder.encode_query(q))
            except Exception as exc:
                logger.error("RAGChain.query: embed failed for '%s': %s", q[:50], exc)

        if not query_embeddings:
            return {
                "answer":           "Embedding failed — cannot retrieve relevant context.",
                "sources":          [],
                "chunks_used":      [],
                "retrieval_method": "error",
                "answer_source":    "error",
            }

        # ── Step 4: Hybrid retrieval ──────────────────────────────────
        all_results: list[dict] = []
        seen_ids: set[str] = set()

        for embedding in query_embeddings:
            try:
                results = self.retriever.retrieve(
                    query=retrieval_question,
                    query_embedding=embedding,
                    filter_sources=filter_sources,
                )
                for r in results:
                    cid = r.get("chunk_id", "")
                    if cid and cid not in seen_ids:
                        all_results.append(r)
                        seen_ids.add(cid)
            except Exception as exc:
                logger.error("RAGChain.query: retrieval failed: %s", exc)

        # ── Step 5: RRF + reranking ───────────────────────────────────
        reranked: list[dict] = []
        if all_results:
            all_results.sort(key=lambda x: x.get("rrf_score", 0), reverse=True)
            top_for_rerank = all_results[: settings.TOP_K_RRF]
            reranked = self.reranker.rerank(
                query=retrieval_question,
                candidates=top_for_rerank,
                top_n=settings.TOP_K_RERANK,
            )

        # ── Step 6: Relevance check — general knowledge fallback ──────
        if not self.prompt_builder.is_relevant(reranked):
            logger.info(
                "RAGChain.query: chunks not relevant (top score=%.4f < %.2f) — "
                "falling back to general knowledge",
                reranked[0].get("rerank_score", 0) if reranked else 0,
                RELEVANCE_THRESHOLD,
            )
            general_prompt = self.prompt_builder.build_general_prompt(
                question=question,
                chat_history=chat_history,
            )
            try:
                answer = self.llm.generate(general_prompt)
            except Exception as exc:
                answer = f"I could not find this in your documents and general knowledge lookup failed: {exc}"
                logger.error("RAGChain.query: general knowledge LLM failed: %s", exc)

            return {
                "answer":           answer,
                "sources":          [],
                "chunks_used":      reranked,
                "retrieval_method": f"general_knowledge (top_score={reranked[0].get('rerank_score', 0):.4f} < threshold={RELEVANCE_THRESHOLD})" if reranked else "general_knowledge (no results)",
                "answer_source":    "general",
            }

        # ── Step 7: Small-to-big expansion ───────────────────────────
        expanded = self.prompt_builder.expand_to_parent_context(
            chunks=reranked,
            chunker=self.chunker,
        )

        # ── Step 8: Build RAG prompt + generate ──────────────────────
        context = self.prompt_builder.build_context_string(expanded)
        prompt  = self.prompt_builder.build_rag_prompt(
            query=question,              # original question for the LLM
            context=context,
            chat_history=chat_history,
        )

        try:
            answer = self.llm.generate(prompt)
        except RuntimeError as exc:
            answer = f"LLM generation failed: {exc}"
            logger.error("RAGChain.query: LLM generate error: %s", exc)

        # ── Step 9: Collect metadata ──────────────────────────────────
        sources = self.prompt_builder.extract_sources(expanded)
        n_dense  = sum(1 for r in all_results if r.get("retrieval_source") == "dense")
        n_sparse = sum(1 for r in all_results if r.get("retrieval_source") == "sparse")
        n_both   = sum(1 for r in all_results if r.get("retrieval_source") == "both")
        retrieval_method = (
            f"hybrid+rrf+rerank "
            f"(queries={len(all_queries)}, "
            f"dense={n_dense}, sparse={n_sparse}, both={n_both}, "
            f"merged={len(all_results)}, reranked→{len(reranked)})"
        )

        logger.info(
            "RAGChain.query: answered from documents. sources=%s", sources
        )

        return {
            "answer":           answer,
            "sources":          sources,
            "chunks_used":      reranked,
            "retrieval_method": retrieval_method,
            "answer_source":    "document",
        }

    # ── Ingestion ─────────────────────────────────────────────────────

    def ingest_file(self, filepath: Path) -> dict:
        """
        Process a document and index it in both Pinecone and BM25.

        Pipeline:
            1. DocumentProcessor.process_file() → list[Document].
            2. HierarchicalChunker.chunk_document() → list[Chunk] (L3 only).
            3. Embedder.encode_documents() → list[list[float]].
            4. PineconeStore.delete_by_source() + upsert_chunks() (idempotent).
            5. BM25Store.delete_by_source() + build_index() + save().
            6. HierarchicalChunker.save_stores() (persist parent walk data).
            7. self.all_chunks += new chunks (in-memory accumulation).

        Idempotency:
            delete_by_source() is called before indexing so re-ingesting a
            file always produces a clean, up-to-date index entry.

        Args:
            filepath (Path): Path to the file to ingest.

        Returns:
            dict:
                chunks_created (int):  Number of L3 chunks indexed.
                filename       (str):  Name of the ingested file.
                status         (str):  "success" or "error".
                message        (str):  Human-readable result.
        """
        filepath = Path(filepath)
        filename = filepath.name
        logger.info("RAGChain.ingest_file: starting '%s'", filename)

        # ── Step 1: Load documents ────────────────────────────────────
        try:
            documents = self.document_processor.process_file(filepath)
        except Exception as exc:
            msg = f"Document loading failed: {exc}"
            logger.error("RAGChain.ingest_file: %s", msg)
            return {"chunks_created": 0, "filename": filename, "status": "error", "message": msg}

        if not documents:
            msg = "No content could be extracted from the document."
            logger.warning("RAGChain.ingest_file: %s", msg)
            return {"chunks_created": 0, "filename": filename, "status": "error", "message": msg}

        logger.info(
            "RAGChain.ingest_file: '%s' → %d documents loaded", filename, len(documents)
        )

        # ── Step 2a: Collect image blocks from PDF loader ─────────────
        # get_image_blocks() returns [] for Excel files automatically.
        image_blocks = self.document_processor.get_image_blocks()
        self.document_processor.reset_image_blocks()

        # Build dedicated image chunks from extracted image blocks
        image_chunks: list[Chunk] = []
        for block in image_blocks:
            chunk_text = "\n\n".join(filter(None, [
                f"[CONTEXT ABOVE IMAGE]\n{block.get('text_above', '')}",
                f"[IMAGE SUMMARY]\n{block.get('summary', '')}",
                f"[IMAGE TEXT]\n{block.get('ocr_text', '')}",
                f"[CONTEXT BELOW IMAGE]\n{block.get('text_below', '')}",
            ]))
            if not chunk_text.strip():
                continue
            img_chunk = Chunk(
                text=chunk_text,
                level=3,
                parent_id=None,
                metadata={
                    "source":        filename,
                    "page_number":   block.get("page_number", 0),
                    "content_type":  "image_summary",
                    "image_id":      block.get("image_id", ""),
                    "image_path":    block.get("image_path", ""),
                    "text_above":    block.get("text_above", ""),
                    "text_below":    block.get("text_below", ""),
                },
            )
            image_chunks.append(img_chunk)

        if image_chunks:
            logger.info(
                "RAGChain.ingest_file: '%s' → %d image chunks created",
                filename, len(image_chunks),
            )

        # ── Step 2: Chunk into L3 leaves ─────────────────────────────
        try:
            l3_chunks = self.chunker.chunk_document(documents, source=filename)
        except Exception as exc:
            msg = f"Chunking failed: {exc}"
            logger.error("RAGChain.ingest_file: %s", msg)
            return {"chunks_created": 0, "filename": filename, "status": "error", "message": msg}

        if not l3_chunks:
            msg = "Chunking produced no output — document may be too short."
            return {"chunks_created": 0, "filename": filename, "status": "error", "message": msg}

        logger.info(
            "RAGChain.ingest_file: '%s' → %d L3 chunks created", filename, len(l3_chunks)
        )

        # Merge image chunks with text chunks before embedding
        all_chunks = l3_chunks + image_chunks

        # ── Step 3: Embed all chunks (text + image) ───────────────────
        try:
            texts = [c.text for c in all_chunks]
            embeddings = self.embedder.encode_documents(texts)
        except Exception as exc:
            msg = f"Embedding failed: {exc}"
            logger.error("RAGChain.ingest_file: %s", msg)
            return {"chunks_created": 0, "filename": filename, "status": "error", "message": msg}

        # ── Step 4: Pinecone — delete old + upsert new ────────────────
        try:
            self.pinecone_store.delete_by_source(filename)
            self.pinecone_store.upsert_chunks(all_chunks, embeddings)
        except Exception as exc:
            msg = f"Pinecone upsert failed: {exc}"
            logger.error("RAGChain.ingest_file: %s", msg)
            return {"chunks_created": 0, "filename": filename, "status": "error", "message": msg}

        # ── Step 5: BM25 — delete old + rebuild + save ────────────────
        try:
            self.bm25_store.delete_by_source(filename)
            self.bm25_store.build_index(all_chunks)
            self.bm25_store.save(_BM25_STORE_PATH)
        except Exception as exc:
            logger.error(
                "RAGChain.ingest_file: BM25 index rebuild failed: %s "
                "(dense retrieval still available)",
                exc,
            )

        # ── Step 6: Save chunker stores ───────────────────────────────
        try:
            self.chunker.save_stores(_CHUNKER_STORES_PATH)
        except Exception as exc:
            logger.error(
                "RAGChain.ingest_file: chunker store save failed: %s "
                "(small-to-big expansion may not work for this session)",
                exc,
            )

        # ── Step 7: Update in-memory chunk list ───────────────────────
        self.all_chunks = [c for c in self.all_chunks if c.metadata.get("source") != filename]
        self.all_chunks.extend(all_chunks)

        msg = (
            f"Successfully ingested '{filename}': "
            f"{len(documents)} pages/sheets → {len(l3_chunks)} text chunks "
            f"+ {len(image_chunks)} image chunks "
            f"= {len(all_chunks)} total."
        )
        logger.info("RAGChain.ingest_file: %s", msg)

        return {
            "chunks_created": len(all_chunks),
            "filename": filename,
            "status": "success",
            "message": msg,
        }
