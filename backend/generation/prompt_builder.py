"""
prompt_builder.py — Prompt construction for the RAG generation pipeline.

Techniques implemented:

1. Small-to-Big Context Expansion:
    The retriever returns Level 3 (small, 150-char) chunks for precision.
    Before building the LLM prompt we walk up to each chunk's Level 1
    parent (1000-char section) via the HierarchicalChunker store.

2. Source-Labeled Context:
    Each context block is labeled "[Source: {file} | Page: {n}]" so the
    LLM cites sources accurately.

3. Query Expansion:
    LLM generates 2 alternative phrasings for better recall.

4. Query Rewriting (NEW):
    When chat history exists, the current question is rewritten to be
    self-contained using the last 2 turns. Fixes follow-up questions like
    "show me the figure of it" where "it" refers to a previous turn.

5. Conversational Detection (NEW):
    Short greetings and non-document messages are detected so RAG
    retrieval is skipped entirely for them.

6. General Knowledge Fallback (NEW):
    When retrieved chunks score too low (below RELEVANCE_THRESHOLD),
    the LLM answers from general knowledge and clearly labels the answer
    as "General Knowledge — not from your documents".

7. RAG Prompt Design:
    System prompt constrains the model to answer from context only.
    General knowledge prompt explicitly permits broader knowledge but
    requires the answer to be clearly labelled.
"""

from __future__ import annotations

import re

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Relevance threshold ────────────────────────────────────────────────────────
# If the top reranked chunk scores below this value the retrieved context
# is considered too weak to answer from — fall back to general knowledge.
RELEVANCE_THRESHOLD: float = 0.15

# ── Greeting / conversational patterns ───────────────────────────────────────
# Messages matching these patterns skip RAG entirely.
_GREETING_PATTERNS = re.compile(
    r"^\s*("
    r"hi+|hello+|hey+|howdy|greetings|good\s*(morning|afternoon|evening|night)|"
    r"what'?s\s*up|sup|hiya|yo|namaste|salut|hola|"
    r"thank(s| you)+|ty|thx|cheers|great|awesome|cool|nice|ok(ay)?|"
    r"bye+|goodbye|see\s*you|cya|later|"
    r"how\s*are\s*(you|u)|how'?s\s*it\s*going|you\s*ok"
    r")\s*[!?.]*\s*$",
    re.IGNORECASE,
)

# ── Prompt templates ──────────────────────────────────────────────────────────

_RAG_SYSTEM_PROMPT = """\
You are a precise, helpful document assistant. Answer questions based ONLY on \
the context passages provided below.

Rules:
1. Base every statement ONLY on the provided context. Never use prior knowledge.
2. If the context does not contain sufficient information to answer, say exactly:
   "I could not find a clear answer in the provided documents."
3. Always cite the source filename and page number when referring to specific information.
4. Do not speculate, infer beyond what is stated, or fill gaps with assumptions.
5. Be concise and direct. One clear paragraph unless a list is more appropriate.
6. At the end of your answer always add: "📷 If a related image is available, it will be shown below." """

_GENERAL_SYSTEM_PROMPT = """\
You are a helpful, knowledgeable assistant. The user's question could not be \
answered from the uploaded documents (either no documents are indexed or the \
relevant content was not found).

Answer from your general knowledge. You MUST start your response with this \
exact label on its own line:
🌐 *General Knowledge — not from your documents*

Then give a clear, accurate answer. Be concise."""

_CONVERSATIONAL_SYSTEM_PROMPT = """\
You are a friendly, helpful assistant. Respond naturally to the user's message. \
Keep your response brief and warm. If they ask something you can help with \
beyond conversation, let them know they can ask about their uploaded documents."""

_QUERY_EXPANSION_TEMPLATE = """\
Generate exactly 2 alternative phrasings of the following question that express \
the same information need using different vocabulary.

Question: {query}

Respond with ONLY a JSON object, no markdown:
{{"alternatives": ["alternative 1", "alternative 2"]}}"""

_QUERY_REWRITE_TEMPLATE = """\
Given the conversation history and a follow-up question, rewrite the follow-up \
question to be completely self-contained so it can be understood without the history.

Conversation history:
{history}

Follow-up question: {question}

Rewrite the question to be self-contained. Return ONLY the rewritten question, \
nothing else. If the question is already self-contained, return it unchanged."""


class PromptBuilder:
    """
    Builds all prompts used in the RAG pipeline.

    Public methods:
        is_conversational(question)                    → bool
        build_conversational_prompt(question, history) → str
        build_query_rewrite_prompt(question, history)  → str
        build_query_expansion_prompt(query)            → str
        expand_to_parent_context(chunks, chunker)      → list[dict]
        build_context_string(chunks)                   → str
        build_rag_prompt(query, context, history)      → str
        build_general_prompt(question, history)        → str
        extract_sources(chunks)                        → list[str]
        is_relevant(reranked_chunks)                   → bool
    """

    # ── Conversational detection ──────────────────────────────────────

    def is_conversational(self, question: str) -> bool:
        """
        Detect whether a question is a greeting or casual message that
        should skip RAG retrieval entirely.

        Detection uses two signals:
            1. Regex match against known greeting/conversational patterns.
            2. Very short message (≤ 12 chars) — likely not a document query.

        Why skip RAG for greetings?
            Running full retrieval + reranking for "hi" wastes 3-5 seconds
            and returns meaningless chunks. A direct LLM response is far better.

        Args:
            question (str): The user's input message.

        Returns:
            bool: True if the message is conversational and RAG should be skipped.
        """
        stripped = question.strip()
        if len(stripped) <= 12:
            return True
        if _GREETING_PATTERNS.match(stripped):
            return True
        return False

    def build_conversational_prompt(
        self,
        question: str,
        chat_history: list[dict] | None = None,
    ) -> str:
        """
        Build a prompt for conversational messages that skip RAG.

        The LLM responds naturally to greetings, thanks, and casual chat.
        It also gently reminds the user that document questions are available.

        Args:
            question     (str):       The conversational message.
            chat_history (list[dict]): Prior turns for context.

        Returns:
            str: Complete prompt string for LLMClient.generate().
        """
        chat_history = chat_history or []
        history_text = self._format_history(chat_history, n_turns=4)

        history_section = ""
        if history_text:
            history_section = f"\n\nConversation so far:\n{history_text}"

        return (
            f"{_CONVERSATIONAL_SYSTEM_PROMPT}"
            f"{history_section}\n\n"
            f"User: {question}\n\n"
            f"Assistant:"
        )

    # ── Query rewriting ───────────────────────────────────────────────

    def build_query_rewrite_prompt(
        self,
        question: str,
        chat_history: list[dict],
    ) -> str:
        """
        Build a prompt that rewrites a follow-up question to be self-contained.

        Technique: Contextual Query Rewriting.
            Follow-up questions often contain unresolved references:
            "show me the figure of it", "what about the second one?", "explain that".
            By rewriting them using the last 2 turns of history, we produce a
            self-contained query that retrieval and query expansion can work with.

        Example:
            History:  Q: "What is the Transformer?"
                      A: "The Transformer is a neural network architecture..."
            Follow-up: "show me the figure of it"
            Rewritten: "Show me the figure of the Transformer architecture"

        Args:
            question     (str):       Current follow-up question.
            chat_history (list[dict]): Full chat history (last 2 turns used).

        Returns:
            str: Prompt that asks the LLM to rewrite the question.
        """
        history_text = self._format_history(chat_history, n_turns=2)
        return _QUERY_REWRITE_TEMPLATE.format(
            history=history_text or "No previous conversation.",
            question=question,
        )

    # ── Query expansion ───────────────────────────────────────────────

    def build_query_expansion_prompt(self, query: str) -> str:
        """
        Build a prompt that asks the LLM to generate 2 alternative query phrasings.

        Technique: Query Expansion (Carpineto & Romano, 2012).
            Generates semantically equivalent phrasings to improve retrieval
            recall for uncommon terminology or indirect phrasing.

        Args:
            query (str): Original (possibly rewritten) user query.

        Returns:
            str: Formatted prompt string.
        """
        return _QUERY_EXPANSION_TEMPLATE.format(query=query)

    # ── Relevance check ───────────────────────────────────────────────

    def is_relevant(self, reranked_chunks: list[dict]) -> bool:
        """
        Check whether the retrieved chunks are relevant enough to answer from.

        Technique: Rerank score threshold.
            The BGE cross-encoder rerank_score is a reliable relevance signal.
            If the top chunk scores below RELEVANCE_THRESHOLD (0.15), the
            retrieved context is considered too weak — likely off-topic chunks
            that happened to share a few keywords with the query.

        Args:
            reranked_chunks (list[dict]): Output of Reranker.rerank().

        Returns:
            bool: True if the top chunk is relevant enough to answer from.
                  False triggers the general knowledge fallback.
        """
        if not reranked_chunks:
            return False
        top_score = reranked_chunks[0].get("rerank_score", 0)
        is_rel = top_score >= RELEVANCE_THRESHOLD
        logger.debug(
            "PromptBuilder.is_relevant: top rerank_score=%.4f threshold=%.2f → %s",
            top_score, RELEVANCE_THRESHOLD, "relevant" if is_rel else "NOT relevant",
        )
        return is_rel

    # ── Context building ──────────────────────────────────────────────

    def expand_to_parent_context(
        self,
        chunks: list[dict],
        chunker,
    ) -> list[dict]:
        """
        Walk each L3 chunk to its L1 parent and deduplicate by parent_id.

        Technique: Small-to-Big Retrieval expansion.
            L3 chunks are retrieved for precision (150 chars). But the LLM
            needs full section context. Walking to L1 gives ≈1000 chars while
            deduplication prevents the same section from appearing twice.

        Image chunks (content_type == "image_summary") have no L1 parent.
        They are passed through unchanged with their own text as context.

        Args:
            chunks  (list[dict]): Reranked chunk dicts from Reranker.
            chunker             : HierarchicalChunker with loaded stores.

        Returns:
            list[dict]: Deduplicated chunk dicts with 'parent_text' field added.
        """
        seen_parent_ids: set[str] = set()
        expanded: list[dict] = []

        for chunk in chunks:
            chunk_id  = chunk.get("chunk_id", "")
            parent_id = chunk.get("parent_id", "")

            # Image chunks have no L1 parent — use their own text
            if chunk.get("content_type") == "image_summary":
                entry = dict(chunk)
                entry["parent_text"] = chunk.get("text", "")
                if chunk_id not in seen_parent_ids:
                    seen_parent_ids.add(chunk_id)
                    expanded.append(entry)
                continue

            # Walk to L1 parent text
            parent_text = chunker.get_level1_context(chunk_id)
            if not parent_text:
                parent_text = chunk.get("text", "")
                logger.debug(
                    "PromptBuilder.expand_to_parent_context: no L1 for '%s' — using chunk text",
                    chunk_id,
                )

            # Deduplicate by L1 parent id
            dedup_key = parent_id or chunk_id
            l2_entry = chunker.level2_store.get(parent_id)
            if l2_entry:
                _, l1_id = l2_entry
                dedup_key = l1_id

            if dedup_key in seen_parent_ids:
                continue

            seen_parent_ids.add(dedup_key)
            entry = dict(chunk)
            entry["parent_text"] = parent_text
            expanded.append(entry)

        logger.debug(
            "PromptBuilder.expand_to_parent_context: %d → %d unique contexts",
            len(chunks), len(expanded),
        )
        return expanded

    def build_context_string(self, chunks: list[dict]) -> str:
        """
        Format expanded chunks into a labeled context block for the LLM prompt.

        Format per chunk:
            [Source: report.pdf | Page: 3]
            {parent_text or text}
            ---

        Truncates at MAX_CONTEXT_CHARS to prevent prompt overflow.

        Args:
            chunks (list[dict]): Expanded chunks from expand_to_parent_context().

        Returns:
            str: Formatted context string.
        """
        if not chunks:
            return "No relevant context found in the indexed documents."

        parts: list[str] = []
        total_chars = 0

        for chunk in chunks:
            source = chunk.get("source", "unknown")
            page   = chunk.get("page_number", "?")
            text   = chunk.get("parent_text") or chunk.get("text", "")

            section     = f"[Source: {source} | Page: {page}]\n{text}\n---"
            section_len = len(section)

            if total_chars + section_len > settings.MAX_CONTEXT_CHARS:
                remaining = settings.MAX_CONTEXT_CHARS - total_chars
                if remaining > 100:
                    truncated = text[: remaining - 80] + "..."
                    parts.append(f"[Source: {source} | Page: {page}]\n{truncated}\n---")
                parts.append(
                    f"\n[Context truncated. {len(chunks) - len(parts)} sections omitted.]"
                )
                break

            parts.append(section)
            total_chars += section_len

        return "\n\n".join(parts)

    # ── Answer prompts ────────────────────────────────────────────────

    def build_rag_prompt(
        self,
        query: str,
        context: str,
        chat_history: list[dict] | None = None,
    ) -> str:
        """
        Assemble the RAG prompt: system + context + history + question.

        The LLM is instructed to answer ONLY from the provided context passages.
        History (last 6 turns) enables multi-turn conversation resolution.

        Args:
            query        (str):         Current user question (possibly rewritten).
            context      (str):         Output of build_context_string().
            chat_history (list[dict]):  Prior turns for reference resolution.

        Returns:
            str: Complete prompt for LLMClient.generate().
        """
        chat_history = chat_history or []
        history_text = self._format_history(chat_history, n_turns=6)

        history_section = ""
        if history_text:
            history_section = (
                "\n\n## Conversation History\n"
                + history_text
            )

        prompt = (
            f"{_RAG_SYSTEM_PROMPT}\n\n"
            f"## Context Passages\n\n"
            f"{context}"
            f"{history_section}\n\n"
            f"## Question\n{query}\n\n"
            f"## Answer:"
        )

        logger.debug("PromptBuilder.build_rag_prompt: %d chars", len(prompt))
        return prompt

    def build_general_prompt(
        self,
        question: str,
        chat_history: list[dict] | None = None,
    ) -> str:
        """
        Build a prompt for answering from general knowledge when no relevant
        document context was found.

        The LLM is instructed to:
            1. Label the answer clearly as general knowledge.
            2. Answer accurately from its training knowledge.
            3. Suggest uploading relevant documents for document-specific answers.

        This prompt is used when is_relevant() returns False — i.e. the
        retrieved chunks scored below RELEVANCE_THRESHOLD and are too weak
        to base a document answer on.

        Args:
            question     (str):         Current user question.
            chat_history (list[dict]):  Prior turns.

        Returns:
            str: Complete prompt for LLMClient.generate().
        """
        chat_history = chat_history or []
        history_text = self._format_history(chat_history, n_turns=4)

        history_section = ""
        if history_text:
            history_section = f"\n\nConversation history:\n{history_text}"

        prompt = (
            f"{_GENERAL_SYSTEM_PROMPT}"
            f"{history_section}\n\n"
            f"## Question\n{question}\n\n"
            f"## Answer:"
        )

        logger.debug("PromptBuilder.build_general_prompt: %d chars", len(prompt))
        return prompt

    # ── Sources ───────────────────────────────────────────────────────

    def extract_sources(self, chunks: list[dict]) -> list[str]:
        """
        Extract unique source citation strings from chunk dicts.

        Format: "{filename} (page {page_number})"

        Args:
            chunks (list[dict]): Chunk dicts with 'source' and 'page_number'.

        Returns:
            list[str]: Sorted unique citation strings.
        """
        citations: set[str] = set()
        for chunk in chunks:
            source = chunk.get("source", "unknown")
            page   = chunk.get("page_number", "?")
            citations.add(f"{source} (page {page})")
        return sorted(citations)

    # ── Internal helpers ──────────────────────────────────────────────

    @staticmethod
    def _format_history(chat_history: list[dict], n_turns: int) -> str:
        """
        Format the last n_turns of chat history as a readable string.

        Args:
            chat_history (list[dict]): Full history list.
            n_turns      (int):        How many turns to include.

        Returns:
            str: Formatted history string, or "" if history is empty.
        """
        if not chat_history:
            return ""
        recent = chat_history[-n_turns:]
        lines: list[str] = []
        for turn in recent:
            role    = "User" if turn.get("role") == "user" else "Assistant"
            content = turn.get("content", "")[:500]   # cap per turn
            lines.append(f"{role}: {content}")
        return "\n".join(lines)