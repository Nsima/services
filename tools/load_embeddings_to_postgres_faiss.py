#!/usr/bin/env python3
# load_embeddings_to_postgres_faiss.py. To use
# python load_embeddings_to_postgres_faiss.py \
#   --jsonl tools/ready_for_embedding_<slug>.jsonl \
#   --pastor <slug> \
#   --tools_dir tools \
#   --metric ip \
#   --reindex

import os
import json
import argparse
import logging
from typing import List, Dict, Any, Iterable, Tuple, Set, Optional
from datetime import datetime

import psycopg2
import psycopg2.extras
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# -----------------------
# Helpers
# -----------------------

def setup_logging(log_dir: str, slug: str):
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"embed_{slug}.log")

    logger = logging.getLogger(f"loader.{slug}")
    logger.setLevel(logging.INFO)

    # Console
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch_fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    ch.setFormatter(ch_fmt)

    # File
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(ch_fmt)

    logger.handlers = []  # reset
    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger, log_path


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def chunked(iterable: Iterable[Any], size: int) -> Iterable[List[Any]]:
    buf = []
    for x in iterable:
        buf.append(x)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def ensure_dirs(base_tools: str):
    idx_dir = os.path.join(base_tools, "indexes")
    map_dir = os.path.join(base_tools, "id_maps")
    log_dir = os.path.join(base_tools, "logs")
    os.makedirs(idx_dir, exist_ok=True)
    os.makedirs(map_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    return idx_dir, map_dir, log_dir


def load_or_init_index(index_path: str, dim: int, reindex: bool, metric: str) -> Tuple[faiss.Index, int]:
    """Load an existing FAISS index (any Flat type) or create a new one matching metric/dim."""
    metric = (metric or "l2").lower()
    if metric not in ("l2", "ip"):
        raise ValueError("metric must be 'l2' or 'ip'")

    if reindex and os.path.exists(index_path):
        os.remove(index_path)

    if os.path.exists(index_path):
        index = faiss.read_index(index_path)
        if index.d != dim:
            raise RuntimeError(f"Existing index dim={index.d} mismatches new embeddings dim={dim}.")
        # NOTE: We don't enforce the old index's metric; assume caller knows and matches it.
        return index, index.ntotal
    else:
        if metric == "l2":
            index = faiss.IndexFlatL2(dim)
        else:
            index = faiss.IndexFlatIP(dim)  # cosine when vectors are L2-normalized
        return index, 0


def load_or_init_idmap(map_path: str, reindex: bool) -> Dict[str, str]:
    if reindex and os.path.exists(map_path):
        os.remove(map_path)
    if os.path.exists(map_path):
        with open(map_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return {str(i): v for i, v in enumerate(data)}
            elif isinstance(data, dict):
                return {str(k): v for k, v in data.items()}
            else:
                raise RuntimeError("id_map must be list or dict")
    return {}


def write_atomic_json(path: str, obj: Any):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def coerce_date(d: Optional[str]) -> Optional[str]:
    """
    Expect 'YYYY-MM-DD' or None. Return as ISO date string or None.
    (DB column is TIMESTAMP; Postgres will cast a date string.)
    """
    if not d:
        return None
    d = str(d).strip()
    try:
        # Normalize common forms
        if "_" in d:
            d = d.replace("_", "-")
        if len(d) == 8 and d.isdigit():
            d = f"{d[0:4]}-{d[4:6]}-{d[6:8]}"
        # Validate
        dt = datetime.strptime(d, "%Y-%m-%d")
        return dt.date().isoformat()
    except Exception:
        return None


# -----------------------
# Main loader
# -----------------------

def main():
    parser = argparse.ArgumentParser(description="Load sermon chunks to Postgres and per-pastor FAISS.")
    parser.add_argument("--jsonl", required=True, help="Path to ready_for_embedding_<slug>.jsonl")
    parser.add_argument("--pastor", required=True, help="Pastor slug, e.g. oyedepo, adeboye, adefarasin, ibiyeomie")
    parser.add_argument("--tools_dir", default="tools", help="Base tools directory (default: tools)")
    parser.add_argument("--db_url", default=os.getenv("DATABASE_URL"), help="Postgres DATABASE_URL (preferred)")
    parser.add_argument("--db_name", default=os.getenv("PGDATABASE", "Chatbot"))
    parser.add_argument("--db_user", default=os.getenv("PGUSER", "postgres"))
    parser.add_argument("--db_pass", default=os.getenv("PGPASSWORD", "password"))
    parser.add_argument("--db_host", default=os.getenv("PGHOST", "localhost"))
    parser.add_argument("--db_port", default=int(os.getenv("PGPORT", "5432")))
    parser.add_argument("--batch", type=int, default=128, help="Embedding batch size")

    # Default to BGE base English; override as needed
    parser.add_argument(
        "--model",
        default="BAAI/bge-base-en-v1.5",
        help="SentenceTransformer model name. MUST match FastAPI search model."
    )

    # NEW: choose FAISS metric
    parser.add_argument(
        "--metric",
        default="ip",
        help="FAISS metric: 'ip' (cosine similarity; default) or 'l2' (Euclidean)."
    )

    parser.add_argument("--reindex", action="store_true",
                        help="Rebuild the pastor's FAISS/id_map from scratch (DB left intact).")
    args = parser.parse_args()

    idx_dir, map_dir, log_dir = ensure_dirs(args.tools_dir)
    logger, log_path = setup_logging(log_dir, args.pastor)

    logger.info("Starting embedding loader")
    logger.info(f"JSONL: {args.jsonl}")
    logger.info(f"Pastor slug: {args.pastor}")
    logger.info(f"Logs: {log_path}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Metric: {args.metric}")
    logger.info(f"Reindex: {args.reindex}")

    # ---- DB connect
    if args.db_url:
        conn = psycopg2.connect(args.db_url)
    else:
        conn = psycopg2.connect(
            dbname=args.db_name,
            user=args.db_user,
            password=args.db_pass,
            host=args.db_host,
            port=args.db_port
        )
    cur = conn.cursor()

    # ---- Ensure table (w/ pastor_slug)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS sermon_chunks (
        id SERIAL PRIMARY KEY,
        chunk_id TEXT UNIQUE,
        chunk TEXT,
        title TEXT,
        source_url TEXT,
        transcription_date TIMESTAMP,
        word_count INT,
        char_count INT,
        pastor_slug TEXT
    );
    """)
    conn.commit()

    # ---- Load items
    items = read_jsonl(args.jsonl)
    if not items:
        logger.info("No items found in JSONL. Nothing to do.")
        return

    # Enforce pastor_slug & normalize transcription_date
    for it in items:
        it["pastor_slug"] = args.pastor
        it["transcription_date"] = coerce_date(it.get("transcription_date"))
        it.setdefault("title", None)
        it.setdefault("source_url", None)
        it.setdefault("word_count", len(str(it.get("chunk", "")).split()))
        it.setdefault("char_count", len(str(it.get("chunk", ""))))

    # ---- Determine which chunk_ids already exist in DB
    all_ids = [it["chunk_id"] for it in items]
    existing_ids_db: Set[str] = set()
    for batch_ids in chunked(all_ids, 5000):
        sql = "SELECT chunk_id FROM sermon_chunks WHERE chunk_id = ANY(%s)"
        cur.execute(sql, (batch_ids,))
        existing_ids_db.update([row[0] for row in cur.fetchall()])

    # ---- Upsert rows (fill missing fields only)
    insert_sql = """
        INSERT INTO sermon_chunks (chunk_id, chunk, title, source_url, transcription_date, word_count, char_count, pastor_slug)
        VALUES (%(chunk_id)s, %(chunk)s, %(title)s, %(source_url)s, %(transcription_date)s, %(word_count)s, %(char_count)s, %(pastor_slug)s)
        ON CONFLICT (chunk_id) DO UPDATE
        SET
          pastor_slug = COALESCE(sermon_chunks.pastor_slug, EXCLUDED.pastor_slug),
          title = COALESCE(sermon_chunks.title, EXCLUDED.title),
          source_url = COALESCE(sermon_chunks.source_url, EXCLUDED.source_url),
          transcription_date = COALESCE(sermon_chunks.transcription_date, EXCLUDED.transcription_date),
          word_count = COALESCE(sermon_chunks.word_count, EXCLUDED.word_count),
          char_count = COALESCE(sermon_chunks.char_count, EXCLUDED.char_count)
    """
    psycopg2.extras.execute_batch(cur, insert_sql, items, page_size=1000)
    conn.commit()
    logger.info(f"Upserted rows: {len(items)} (filled missing fields where applicable).")

    # ---- Decide which IDs still need embeddings (idempotent vs FAISS)
    index_path = os.path.join(idx_dir, f"{args.pastor}.faiss")
    map_path = os.path.join(map_dir, f"{args.pastor}.json")

    id_map = load_or_init_idmap(map_path, reindex=args.reindex)
    already_in_index: Set[str] = set(id_map.values())

    ids_to_embed: List[str] = [cid for cid in all_ids if cid not in already_in_index]
    logger.info(f"Total items: {len(items)} | In FAISS: {len(already_in_index)} | To embed now: {len(ids_to_embed)}")

    if not ids_to_embed and not args.reindex:
        logger.info("Nothing new to embed. Done.")
        return

    # ---- Fetch texts for ids_to_embed
    texts: List[str] = []
    meta_ids: List[str] = []
    for batch_ids in chunked(ids_to_embed, 5000):
        cur.execute("SELECT chunk_id, chunk FROM sermon_chunks WHERE chunk_id = ANY(%s)", (batch_ids,))
        for cid, chunk_text in cur.fetchall():
            meta_ids.append(cid)
            texts.append(chunk_text)

    if not texts:
        logger.info("No texts fetched for embedding. Done.")
        return

    # ---- Load embedding model
    logger.info(f"Loading embedding model: {args.model}")
    model = SentenceTransformer(args.model)

    # ---- Compute embeddings in batches
    vecs: List[np.ndarray] = []
    for batch_texts in chunked(texts, args.batch):
        emb = model.encode(
            batch_texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,  # we'll normalize below if metric=ip
        ).astype("float32")
        vecs.append(emb)
    vectors = np.vstack(vecs)
    dim = vectors.shape[1]
    logger.info(f"Computed embeddings: {vectors.shape}")

    # ---- Load or init FAISS with correct dim/metric (apply --reindex if requested)
    index, start_row = load_or_init_index(index_path, dim, reindex=args.reindex, metric=args.metric)
    logger.info(f"Index path: {index_path} | Metric: {args.metric} | Existing rows: {start_row} | Map size: {len(id_map)}")

    # ---- Normalize for cosine (Inner Product in FAISS)
    if args.metric.lower() == "ip":
        faiss.normalize_L2(vectors)

    # ---- Append to FAISS + extend id_map
    index.add(vectors)
    end_row = start_row + vectors.shape[0]

    for i, cid in enumerate(meta_ids):
        rid = start_row + i
        id_map[str(rid)] = cid

    # ---- Write index and map atomically
    faiss.write_index(index, index_path)
    write_atomic_json(map_path, id_map)

    logger.info(f"✅ Appended {vectors.shape[0]} vectors. New total rows: {end_row}.")
    logger.info("Done.")


if __name__ == "__main__":
    main()
