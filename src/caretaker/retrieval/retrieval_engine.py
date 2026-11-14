from caretaker.retrieval.keyword_extractor import extract_keywords
from caretaker.retrieval.budget_engine import calculate_budget
from caretaker.storage.local_db import (
    get_recent_memories,
    get_top_memories,
    record_recalls,
    search_fulltext,
)

# Semantic similarity below this is "not really about this message": such
# memories are not injected as relevant and not counted/reheated as recalled.
# Scale: (1 + cosine) / 2, so unrelated text sits around 0.5. Configurable via
# "min_relevance" in config.json.
DEFAULT_MIN_RELEVANCE = 0.6


def _min_relevance() -> float:
    try:
        from caretaker.paths import load_config
        return float(load_config().get("min_relevance", DEFAULT_MIN_RELEVANCE))
    except (TypeError, ValueError):
        return DEFAULT_MIN_RELEVANCE


# ── Phase 1: keyword match scorer (kept as fallback) ──────────────────────────
def _keyword_match_score(memory: dict, keywords: list) -> float:
    mem_keywords = memory.get("keywords") or "[]"
    try:
        import json
        mem_kws = json.loads(mem_keywords)
    except Exception:
        mem_kws = []

    full_text = (memory.get("full") or "").lower()
    hits = sum(1 for kw in keywords if kw in full_text or kw in mem_kws)

    return hits / max(len(keywords), 1)


def _fill_missing_summaries(memories: list) -> list:
    """Memories whose summary isn't made yet get a quick one for this recall, so
    the budget can still pick the short form and cold memories aren't dropped.
    Also exposes `full` as `full_text`, the name the memory selector reads (it
    never saw full texts before, so hot memories were always sent short)."""
    from caretaker.compression.local_compressor import quick_summary
    for mem in memories:
        full = mem.get("full") or mem.get("full_text") or ""
        mem.setdefault("full_text", full)
        if not str(mem.get("short") or "").strip() and full.strip():
            mem["short"] = quick_summary(full)
            mem["_quick_summary"] = True
    return memories


MAX_RELEVANT = 20   # candidates considered from each search
RECALL_LIMIT = 10   # memories given to the AI (keyword search has always returned up to 10)
_RRF_K = 60     # the usual reciprocal-rank-fusion constant


def _fuse(by_meaning: list, by_keywords: list, limit: int = MAX_RELEVANT) -> list:
    """Merge the semantic and keyword results by rank (reciprocal rank fusion):
    a memory near the top of either list ranks high, one found by both ranks
    highest. Keyword search catches exact names; semantic search catches the same
    idea in other words — neither alone does both. `relevance_score` stays on the
    0–1 scale the budget expects: 1.0 = first in both lists, ~0.5 = first in one."""
    best = 2.0 / (_RRF_K + 1)
    score, merged, found = {}, {}, {}
    for source, hits in (("meaning", by_meaning), ("keywords", by_keywords)):
        for rank, mem in enumerate(hits):
            mid = mem["id"]
            score[mid] = score.get(mid, 0.0) + 1.0 / (_RRF_K + rank + 1)
            merged[mid] = {**mem, **merged.get(mid, {})}      # keep what the first list knew
            found.setdefault(mid, []).append(source)
    order = sorted(score, key=score.get, reverse=True)[:limit]
    return [{**merged[mid], "relevance_score": round(score[mid] / best, 4), "_found_by": found[mid]}
            for mid in order]


def retrieve_context(
    message: str,
    agent_id: str = "claude",
    semantic_searcher=None,   # optional SemanticSearcher: adds matches by meaning
    memory_selector=None,     # optional memory_selector module: short/full per memory
    project: str = "",        # '' = all memories; else that project + global
    dry_run: bool = False,    # preview only — don't count recalls
    record: bool = True,      # False: return them in context["recalls"] for the caller to save
) -> dict:
    in_scope = (lambda m: (m.get("project") or "") in (project, "")) if project else (lambda m: True)
    scope = project or None
    keywords = extract_keywords(message)

    # Keyword search: ranked full-text (BM25) with the extracted keywords AND the
    # message's own words — the extractor can drop rare names ("Zylo003"), which
    # are exactly the words that identify a memory. Cold memories excluded.
    by_keywords = search_fulltext(
        [*keywords, message], limit=RECALL_LIMIT,
        temperatures=("PRIORITY_HOT", "HOT", "WARM"),
        project=scope,
    )

    # Semantic search: cold memories included on purpose (a relevant fact that
    # cooled down should still be found); only real matches (min_relevance).
    by_meaning = []
    if semantic_searcher:
        hits = semantic_searcher.search(query=message, n_results=40 if project else 20, force_include_cold=True)
        threshold = _min_relevance()
        by_meaning = [m for m in hits if in_scope(m) and m.get("semantic_similarity", 1.0) >= threshold]
        by_meaning = by_meaning[:MAX_RELEVANT]

    relevant = _fuse(by_meaning, by_keywords) if by_meaning else by_keywords

    # Count what was recalled; memories that matched by meaning also warm up.
    from caretaker.memory.temperature_engine import reheat
    meaning_ids = {m["id"] for m in by_meaning}
    recalls = []
    for mem in relevant:
        new_temp = None
        if mem["id"] in meaning_ids:
            warmer = reheat(mem.get("temperature", "WARM"))
            if warmer != mem.get("temperature"):
                mem["temperature"] = new_temp = warmer
        recalls.append((mem["id"], new_temp))
    if recalls and not dry_run and record:
        record_recalls(recalls)

    if not relevant:
        # Nothing matched: give general background, but don't count it as recalled.
        relevant = [{**m, "_reason": "background"} for m in get_top_memories(limit=5, project=scope)]

    _fill_missing_summaries(relevant)
    budget_info = calculate_budget(message, relevant)
    if memory_selector and by_meaning:
        # The selector picks full or short text within the token budget. A memory
        # that doesn't fit still goes out short: dropping it would recall less
        # than keyword search alone does.
        chosen, _ = memory_selector.select_memory_forms(memories=relevant, token_budget=budget_info["budget"])
        form = {m["id"]: m["selected_form"] for m in chosen}
        relevant = [{**m, "selected_form": form.get(m["id"], "SHORT")} for m in relevant][:RECALL_LIMIT]

    return {
        "project":    project,
        "relevant":   relevant,
        "recent":     get_recent_memories(limit=3, project=scope),
        "budget":     budget_info["budget"],
        "use_full":   budget_info["use_full"],
        "level":      budget_info["level"],
        "n_results":  budget_info.get("n_results", 10),
        "keywords":   keywords,
        "recalls":    [] if dry_run else recalls,
    }


def match_reason(memory: dict) -> str:
    """How a recalled memory was found: meaning+keywords, meaning, keywords, background."""
    if memory.get("_reason") == "background":
        return "background"
    return "+".join(memory.get("_found_by") or ["keywords"])
