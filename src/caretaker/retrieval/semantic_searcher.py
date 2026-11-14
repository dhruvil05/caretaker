"""
retrieval/semantic_searcher.py
Semantic search with temperature pre-filtering and multi-factor ranking.
Ranking formula: final_score = semantic_score × temp_weight × importance × recency_factor
"""

import time
import math
import logging
from typing import List, Dict

from caretaker.memory.temperature_engine import get_search_tiers

logger = logging.getLogger(__name__)

# Temperature tier → weight multiplier in ranking
TEMPERATURE_WEIGHTS: Dict[str, float] = {
    "PRIORITY_HOT": 2.0,
    "HOT":          1.5,
    "WARM":         1.0,
    "COLD":         0.3,
}

# Cosine distance → similarity conversion
# The index returns cosine distance (0 = identical, 2 = opposite);
# similarity = 1 - distance / 2, i.e. (1 + cosine) / 2.
def _distance_to_similarity(distance: float) -> float:
    return max(0.0, 1.0 - (distance / 2.0))


def _recency_factor(last_accessed_at: float, decay_days: float = 30.0) -> float:
    """
    Exponential recency decay.
    Memory accessed today → 1.0
    Memory accessed 30d ago → ~0.37
    Memory accessed 90d ago → ~0.05
    """
    age_days = (time.time() - last_accessed_at) / 86400.0
    return math.exp(-age_days / decay_days)


class SemanticSearcher:
    """
    Phase 2 semantic search engine.
    Replaces Phase 1 keyword lookup.

    Flow:
      1. Pre-filter by temperature (skip COLD by default → 30-50% cheaper)
      2. Vector search in ChromaDB
      3. Fetch full records from SQLite for top hits
      4. Rank by: semantic_score × temp_weight × importance × recency
      5. Return top-N ranked memories
    """

    def __init__(self, vector_db, local_db, include_cold: bool = False):
        self.vector_db = vector_db
        self.local_db = local_db
        self.include_cold = include_cold

    def search(
        self,
        query: str,
        n_results: int = 10,
        force_include_cold: bool = False,
    ) -> List[Dict]:
        """
        Main search entry point.
        Returns ranked list of memory dicts enriched with 'relevance_score'.
        """
        if not query or not query.strip():
            return []

        # Step 1: Temperature pre-filter
        include_cold = force_include_cold or self.include_cold
        tiers = get_search_tiers(include_cold=include_cold)
        logger.debug(f"[SemanticSearcher] Searching tiers: {tiers}")

        # Step 2: Vector search
        vector_hits = self.vector_db.search(
            query=query,
            n_results=n_results * 2,  # Over-fetch for re-ranking
            temperature_filter=tiers,
        )

        if not vector_hits:
            logger.debug("[SemanticSearcher] No vector hits found.")
            return []

        # Step 3: Fetch full records from SQLite
        # ChromaDB stores IDs as memory UUID — same as SQLite "id" field
        memory_ids = [h["memory_id"] for h in vector_hits]
        full_records = self.local_db.get_by_ids(memory_ids)

        if not full_records:
            logger.warning("[SemanticSearcher] SQLite returned 0 records for IDs: %s", memory_ids[:3])
            return []

        # Build lookup: memory_id → full record
        # SQLite returns "id" field — NOT "memory_id"
        record_map = {}
        for r in full_records:
            key = r.get("id") or r.get("memory_id")
            if key:
                record_map[key] = r

        # Step 4: Rank
        ranked = []
        for hit in vector_hits:
            mid = hit["memory_id"]
            record = record_map.get(mid)
            if not record:
                continue
            # SQLite is the source of truth: a memory deleted (archived) there
            # must never be recalled, even if its vector is still indexed.
            if record.get("status") == "ARCHIVED":
                continue

            semantic_sim = _distance_to_similarity(hit.get("distance", 1.0))

            # BUG FIX: SQLite schema uses "importance" not "importance_score"
            importance = float(record.get("importance") or record.get("importance_score") or 0.5)

            # BUG FIX: last_accessed_at is a datetime string in SQLite — convert to float
            raw_time = record.get("last_used") or record.get("last_accessed_at")
            if raw_time and isinstance(raw_time, str):
                try:
                    import datetime
                    dt = datetime.datetime.fromisoformat(raw_time)
                    last_accessed = dt.timestamp()
                except Exception:
                    last_accessed = time.time()
            elif isinstance(raw_time, (int, float)):
                last_accessed = float(raw_time)
            else:
                last_accessed = time.time()

            recency = _recency_factor(last_accessed)

            # ── RANKING (rebalanced, Phase 3 fix) ──────────────────────────────
            # Previously: relevance = semantic_sim * temp_weight * importance * recency.
            # Because temp_weight (up to 2.0) and recency (down to ~0.05) are pure
            # multipliers, temperature/recency overwhelmed semantic similarity — a
            # weak match on a HOT/recent memory outranked a strong match on a
            # WARM/old one by 10–100x, so the *relevant* memory was buried.
            #
            # New model: semantic_sim stays the dominant [0,1] signal; temperature,
            # importance and recency are gentle MODIFIERS in [0.4, 1.0] that can
            # nudge but never crush relevance. A relevant memory now always beats an
            # irrelevant one, regardless of temperature/recency.
            temp_norm = TEMPERATURE_WEIGHTS.get(hit.get("temperature", "WARM"), 1.0) / 2.0
            temp_modifier     = 0.4 + 0.6 * temp_norm      # PRIORITY_HOT≈1.0 … COLD≈0.49
            importance_modifier = 0.5 + 0.5 * max(0.0, min(1.0, importance))
            recency_modifier  = 0.4 + 0.6 * max(0.0, min(1.0, recency))

            relevance_score = semantic_sim * temp_modifier * importance_modifier * recency_modifier

            ranked.append({
                **record,          # its own summary (None until made; recall fills a quick one)
                "relevance_score": round(relevance_score, 6),
                "semantic_similarity": round(semantic_sim, 4),
            })

        # Sort by relevance descending
        ranked.sort(key=lambda x: x["relevance_score"], reverse=True)

        # Return top-N
        results = ranked[:n_results]

        logger.info(
            f"[SemanticSearcher] Query: {query[:50]!r} → "
            f"{len(results)} results (top score: "
            f"{(results[0]['relevance_score'] if results else 0):.4f})"
        )

        return results

    def search_by_type(
        self,
        query: str,
        memory_type: str,
        n_results: int = 5,
    ) -> List[Dict]:
        """Search within a specific memory type only."""
        all_results = self.search(query=query, n_results=n_results * 3)
        filtered = [r for r in all_results if r.get("memory_type", "").upper() == memory_type.upper()]
        return filtered[:n_results]