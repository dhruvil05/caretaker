"""
scripts/benchmark.py — how Caretaker behaves as memory grows.

    uv run python scripts/benchmark.py                 # 1,000 and 10,000 memories, keyword search
    uv run python scripts/benchmark.py 1000 50000
    uv run python scripts/benchmark.py 1000 --semantic # also measure semantic search

Runs in a throwaway data folder (never touches your memories).

Measures, per size:
  save        caretaker_save_message (privacy check, classification, duplicate check, insert)
  recall      caretaker_get_context end to end
  context     size of what recall gives the AI, in tokens (about 4 characters each)
  search      caretaker_search_memories
  names       share of 30 planted facts recalled when the question repeats a rare name in them
  meaning     share of 20 planted facts recalled when the question shares almost no words with
              them (e.g. "I'm allergic to peanuts" / "Which foods should I stay away from?")
  scan        privacy scan of every memory (report only)
  dedup       nightly duplicate check — incremental (default) and full sweep

With --semantic (needs semantic search installed), also:
  startup     fresh process: imports, load the model and all stored vectors, first search
  index       indexing time per memory (batched, as the server does in the background)
  recall      caretaker_get_context with semantic search, and both accuracy measures
"""

import asyncio
import json
import os
import random
import statistics
import sys
import tempfile
import time
import uuid
from datetime import datetime, timedelta, timezone

WORDS = ("api cache queue schema index deploy docker router client server token login invoice export "
         "report chart webhook cron backup billing search upload profile admin mobile layout theme "
         "python fastapi react postgres redis kafka celery nginx terraform kubernetes swift kotlin").split()
TYPES = ["PROJECT", "DECISION", "PROBLEM", "LEARNING", "PREFERENCE"]
DATABASES = ["PostgreSQL", "MySQL", "SQLite", "MongoDB", "Redis", "DynamoDB"]


def seed(db, n, rng):
    now = datetime.now(timezone.utc)
    rows = []
    for i in range(n):
        words = rng.sample(WORDS, 6)
        created = (now - timedelta(days=rng.randint(0, 365), minutes=i % 1440)).isoformat()
        rows.append({
            "id": str(uuid.uuid4()), "source_agent": rng.choice(["claude", "cursor", "chatgpt"]),
            "keywords": json.dumps(words[:4]), "short": None,
            "full": f"Working on the {words[0]} {words[1]} with {words[2]} and {words[3]}; next: {words[4]} {words[5]} (#{i})",
            "type": rng.choice(TYPES), "subtype": None, "fact_type": "ADDITIVE", "status": "ACTIVE",
            "superseded_by": None, "importance": round(rng.uniform(0.2, 0.9), 2), "decay_score": 1.0,
            "temperature": rng.choice(["PRIORITY_HOT", "HOT", "WARM", "WARM", "COLD"]), "retrieval_count": 0,
            "created_at": created, "updated_at": created, "last_used": None,
            "project": rng.choice(["", "", "orbit", "crm", "nimbus"]), "sensitivity": "none",
            "privacy_findings": None, "privacy_reviewed": 0,
        })
    cols = list(rows[0])
    with db.get_connection() as conn:
        conn.executemany(
            f"INSERT INTO memories ({', '.join(cols)}) VALUES ({', '.join(':' + c for c in cols)})", rows)


def plant_needles(db, rng, count=30):
    needles = []
    now = datetime.now(timezone.utc).isoformat()
    for i in range(count):
        name = f"Zylo{i:03d}"
        database = rng.choice(DATABASES)
        mid = str(uuid.uuid4())
        db.save_memory({
            "id": mid, "source_agent": "claude", "keywords": json.dumps([name.lower(), database.lower(), "database"]),
            "short": None, "full": f"Project {name} stores its data in {database}", "type": "DECISION",
            "subtype": None, "fact_type": "ADDITIVE", "status": "ACTIVE", "superseded_by": None,
            "importance": 0.5, "decay_score": 1.0, "temperature": "WARM", "retrieval_count": 0,
            "created_at": now, "updated_at": now, "last_used": None,
        })
        needles.append((mid, f"Which database does project {name} use?"))
    return needles


# Facts and questions that share (almost) no words: keyword search can't connect them.
MEANING = [
    ("I am allergic to peanuts and tree nuts", "Which foods should I stay away from?"),
    ("My daughter is called Mira", "What's my kid's name?"),
    ("We moved our office to Lisbon last spring", "Which city is the company based in now?"),
    ("I run five kilometres every morning before work", "What exercise do I do daily?"),
    ("Our team ships releases every second Thursday", "How often do we deploy?"),
    ("I prefer dark roast coffee without sugar", "What hot beverage do I like?"),
    ("The staging server lives on a Hetzner box in Falkenstein", "Where is the test environment hosted?"),
    ("My manager is Priya, she joined in March", "Who is my boss?"),
    ("I am learning Japanese with a tutor on Tuesdays", "Which language am I studying?"),
    ("Invoices must be sent by the fifth of each month", "When is the billing deadline?"),
    ("I drive a blue Tesla Model 3", "What car do I own?"),
    ("Our database backups are kept for ninety days", "How long do we retain snapshots?"),
    ("I cannot eat gluten because of coeliac disease", "What dietary restriction do I have?"),
    ("The design system uses Inter as its typeface", "Which font do we use in the UI?"),
    ("We chose Stripe to handle card payments", "Which payment provider did we pick?"),
    ("I work remotely from home on Fridays", "Which day am I not in the office?"),
    ("The nightly ETL job loads sales data into BigQuery", "Where does our analytics warehouse live?"),
    ("I get migraines if I look at screens too long", "What health issue affects my computer use?"),
    ("Our support inbox is answered within four hours", "How fast do we reply to customers?"),
    ("The marketing site is built with Astro", "What framework powers our landing pages?"),
]


def plant_meaning(db):
    pairs = []
    now = datetime.now(timezone.utc).isoformat()
    for fact, question in MEANING:
        mid = str(uuid.uuid4())
        db.save_memory({
            "id": mid, "source_agent": "claude", "keywords": None, "short": None, "full": fact,
            "type": "PERSONAL", "subtype": None, "fact_type": "ADDITIVE", "status": "ACTIVE",
            "superseded_by": None, "importance": 0.5, "decay_score": 1.0, "temperature": "WARM",
            "retrieval_count": 0, "created_at": now, "updated_at": now, "last_used": None,
        })
        pairs.append((mid, question))
    return pairs


def hit_rate(pairs, retrieve):
    return sum(any(m.get("id") == mid for m in retrieve(q)["relevant"]) for mid, q in pairs) / len(pairs)


MODEL_FOLDER = None   # set in main() for --semantic


def semantic_startup_s(db_path):
    """Cold start in a fresh process, as the MCP server pays it: imports, open
    the database, load the model and every stored vector, first search."""
    import subprocess
    code = ("import sys, time; t = time.perf_counter()\n"
            "from pathlib import Path\n"
            "import caretaker.storage.local_db as db\n"
            "from caretaker.storage.embedder import Embedder\n"
            "from caretaker.storage.vector_db import VectorDB\n"
            "db.DB_PATH = sys.argv[2]; db.run_migrations()\n"
            "v = VectorDB(config={}, embedder=Embedder(Path(sys.argv[1]))); v.initialize()\n"
            "v.search('warm up', n_results=1)\n"
            "print(time.perf_counter() - t)")
    out = subprocess.run([sys.executable, "-c", code, str(MODEL_FOLDER), db_path],
                         capture_output=True, text=True, timeout=600)
    return float(out.stdout.strip().splitlines()[-1])


def build_semantic(db):
    """Index every memory as the server does in the background; returns
    (searcher, ms per memory)."""
    from caretaker.retrieval.semantic_searcher import SemanticSearcher
    from caretaker.storage.embedder import Embedder
    from caretaker.storage.vector_db import VectorDB
    vdb = VectorDB(config={}, embedder=Embedder(MODEL_FOLDER))
    vdb.initialize()
    t = time.perf_counter()
    count = vdb.index_missing()
    index_ms = (time.perf_counter() - t) * 1000 / max(1, count)
    return SemanticSearcher(vector_db=vdb, local_db=db), index_ms


def timed(fn, repeat):
    times = []
    for i in range(repeat):
        t = time.perf_counter()
        fn(i)
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times), max(times)


def run(size, semantic=False):
    from caretaker.mcp_server import tools
    from caretaker.retrieval import memory_selector
    from caretaker.privacy.review import scan_memories
    from caretaker.retrieval.retrieval_engine import retrieve_context
    from caretaker.scheduler.nightly_maintenance import NightlyMaintenance
    import caretaker.storage.local_db as db

    folder = tempfile.mkdtemp(prefix=f"caretaker-bench-{size}-")
    db.DB_PATH = os.path.join(folder, "bench.db")
    db._FTS_CACHE.clear()
    db.run_migrations()
    rng = random.Random(size)

    t = time.perf_counter()
    seed(db, size, rng)
    needles = plant_needles(db, rng)
    meaning = plant_meaning(db)
    seed_s = time.perf_counter() - t

    save_med, save_max = timed(lambda i: tools.save_message(
        f"I decided the {rng.choice(WORDS)} service should use {rng.choice(WORDS)} for the {rng.choice(WORDS)} layer"), 30)
    context_sizes = []

    def recall(i):
        context_sizes.append(len(tools.get_context(f"how does the {rng.choice(WORDS)} {rng.choice(WORDS)} work?")))

    recall_med, recall_max = timed(recall, 30)
    search_med, _ = timed(lambda i: tools.search_memories(rng.choice(WORDS)), 30)

    def keyword(question):
        return retrieve_context(question, dry_run=True)

    names_acc, meaning_acc = hit_rate(needles, keyword), hit_rate(meaning, keyword)

    sem = {}
    if semantic:
        searcher, sem["index_ms"] = build_semantic(db)
        sem["startup_s"] = semantic_startup_s(db.DB_PATH)      # with every memory's vector stored
        sem["recall_ms"], _ = timed(lambda i: tools.get_context(
            f"how does the {rng.choice(WORDS)} {rng.choice(WORDS)} work?",
            semantic_searcher=searcher, memory_selector=memory_selector), 30)

        def by_meaning(question):
            return retrieve_context(question, semantic_searcher=searcher, memory_selector=memory_selector,
                                    dry_run=True)

        sem["names"], sem["meaning"] = hit_rate(needles, by_meaning), hit_rate(meaning, by_meaning)

    t = time.perf_counter()
    scan_memories(apply=False)
    scan_s = time.perf_counter() - t

    maint = NightlyMaintenance(local_db=db, vector_db=None, config={})
    t = time.perf_counter()
    asyncio.run(maint._task_deduplication())
    dedup_inc_s = time.perf_counter() - t
    maint.config = {"dedup_lookback_days": 0}
    t = time.perf_counter()
    asyncio.run(maint._task_deduplication())
    dedup_full_s = time.perf_counter() - t

    return {
        "size": size, "seed_s": seed_s,
        "save_ms": save_med, "save_max_ms": save_max,
        "recall_ms": recall_med, "recall_max_ms": recall_max,
        "context_tokens": statistics.median(context_sizes) / 4,
        "search_ms": search_med, "names": names_acc, "meaning": meaning_acc,
        "scan_s": scan_s, "dedup_incremental_s": dedup_inc_s, "dedup_full_s": dedup_full_s,
        "semantic": sem,
    }


def main():
    args = sys.argv[1:]
    semantic = "--semantic" in args
    sizes = [int(a) for a in args if not a.startswith("--")] or [1000, 10000]
    if semantic:
        # The model from your normal cache (downloaded there once if missing);
        # everything else runs in a throwaway folder.
        global MODEL_FOLDER
        from caretaker.paths import load_config
        from caretaker.storage import embedder
        config = load_config()
        if not embedder.model_ready(config):
            print("Downloading the semantic search model (~90 MB, once)...")
            embedder.download_model(config)
        MODEL_FOLDER = embedder.model_dir(config)
    os.environ.setdefault("CARETAKER_DATA_DIR", tempfile.mkdtemp(prefix="caretaker-bench-data-"))
    import logging
    logging.disable(logging.WARNING)

    results = [run(size, semantic) for size in sizes]

    print("Keyword search (works on every install)")
    print(f"{'memories':>9} | {'save':>8} | {'recall':>8} | {'context':>8} | {'search':>8} | {'names':>6} | "
          f"{'meaning':>7} | {'privacy scan':>12} | {'dedup (incr / full)':>20}")
    print("-" * 115)
    for r in results:
        print(f"{r['size']:>9,} | {r['save_ms']:>6.1f}ms | {r['recall_ms']:>6.1f}ms | {r['context_tokens']:>5.0f} tk | "
              f"{r['search_ms']:>6.1f}ms | "
              f"{r['names']:>6.0%} | {r['meaning']:>7.0%} | {r['scan_s']:>11.1f}s | "
              f"{r['dedup_incremental_s']:>8.2f}s / {r['dedup_full_s']:>7.2f}s")
    if semantic:
        print("\nSemantic search")
        print(f"{'memories':>9} | {'startup':>8} | {'index':>9} | {'recall':>8} | {'names':>6} | {'meaning':>7}")
        print("-" * 62)
        for r in results:
            m = r["semantic"]
            print(f"{r['size']:>9,} | {m['startup_s']:>7.1f}s | {m['index_ms']:>5.1f}ms/m | {m['recall_ms']:>6.1f}ms | "
                  f"{m['names']:>6.0%} | {m['meaning']:>7.0%}")
    print("\nTimes are medians of 30 runs. names / meaning: share of planted facts recalled "
          "(30 by rare name, 20 by meaning only).")


if __name__ == "__main__":
    main()
