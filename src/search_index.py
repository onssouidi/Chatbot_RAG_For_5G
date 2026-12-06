"""Build a local vector and BM25 index, or search it from the command line."""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
MODEL = "BAAI/bge-small-en-v1.5"


@cache
def load_model():
    from fastembed import TextEmbedding

    return TextEmbedding(MODEL, cache_dir=str(ROOT / "work" / "models"), threads=4)


def build(corpus, index):
    records = [json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines()]
    documents = [
        f"{row['specification']} {row['section']} {row['title']}\n{row['text']}"
        for row in records
    ]
    model = load_model()
    index.parent.mkdir(parents=True, exist_ok=True)
    temporary = index.with_suffix(".building")
    temporary.unlink(missing_ok=True)
    with closing(sqlite3.connect(temporary)) as db, db:
        db.execute("CREATE TABLE metadata (model TEXT NOT NULL)")
        db.execute("INSERT INTO metadata VALUES (?)", (MODEL,))
        db.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, record TEXT, vector BLOB)")
        db.execute("CREATE VIRTUAL TABLE keywords USING fts5(title, body)")
        for position, (record, vector) in enumerate(
            zip(records, model.embed(documents, batch_size=32), strict=True), start=1
        ):
            db.execute(
                "INSERT INTO chunks VALUES (?, ?, ?)",
                (position, json.dumps(record, ensure_ascii=False), vector.astype("<f4").tobytes()),
            )
            db.execute(
                "INSERT INTO keywords(rowid, title, body) VALUES (?, ?, ?)",
                (position, documents[position - 1].split("\n", 1)[0], record["text"]),
            )
            if position % 1000 == 0:
                print(f"Indexed {position:,} chunks", flush=True)
    temporary.replace(index)
    print(f"Indexed {len(records):,} chunks in {index}")


def route(question):
    """Use a single specification for clear domain signals, otherwise search both."""
    explicit = set(re.findall(r"\b(?:23|24)\.501\b", question))
    if explicit:
        return f"TS {next(iter(explicit))}" if len(explicit) == 1 else None
    architecture = re.search(
        r"\b(?:architecture|upf|user plane function|reference point|network slicing|n[2346])\b",
        question, re.IGNORECASE,
    )
    nas = re.search(
        r"\b(?:nas|non-access stratum|5gmm|5gsm|cause code|registration (?:request|accept|reject))\b",
        question, re.IGNORECASE,
    )
    if architecture and not nas:
        return "TS 23.501"
    if nas and not architecture:
        return "TS 24.501"
    return None


def keyword_hits(db, question, specification, limit):
    terms = re.findall(r"[^\W_]+", question.casefold())
    expression = " OR ".join(f'"{term}"' for term in dict.fromkeys(terms))
    if not expression:
        return []
    return [
        (chunk_id, -score, record)
        for chunk_id, score, record in db.execute(
            """
            SELECT chunks.id, bm25(keywords, 2, 1), chunks.record
            FROM keywords JOIN chunks ON chunks.id = keywords.rowid
            WHERE keywords MATCH ?
              AND (? IS NULL OR json_extract(chunks.record, '$.specification') = ?)
            ORDER BY bm25(keywords, 2, 1), chunks.id LIMIT ?
            """,
            (expression, specification, specification, limit),
        )
    ]


def dense_hits(db, question, specification, limit):
    if db.execute("SELECT model FROM metadata").fetchone()[0] != MODEL:
        raise ValueError("The index was built with a different embedding model.")
    rows = db.execute(
        """
        SELECT id, record, vector FROM chunks
        WHERE ? IS NULL OR json_extract(record, '$.specification') = ?
        ORDER BY id
        """,
        (specification, specification),
    ).fetchall()
    if not rows:
        return []
    vectors = np.stack([np.frombuffer(vector, dtype="<f4") for _, _, vector in rows])
    query = next(load_model().query_embed(question))
    similarities = vectors @ query / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query))
    return [
        (rows[i][0], float(similarities[i]), rows[i][1])
        for i in np.argsort(-similarities, kind="stable")[:limit]
    ]


def fuse(rankings):
    """Use reciprocal ranks so cosine similarity and BM25 need no shared scale."""
    scores = {}
    records = {}
    for hits in rankings:
        for rank, (chunk_id, _, record) in enumerate(hits, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (60 + rank)
            records[chunk_id] = record
    order = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [(chunk_id, scores[chunk_id], records[chunk_id]) for chunk_id in order]


@cache
def load_reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(
        "Xenova/ms-marco-MiniLM-L-6-v2",
        cache_dir=str(ROOT / "work" / "models"),
        threads=4,
    )


def search(index, question, mode, limit, *, routing=False, reranking=False):
    if not index.is_file():
        raise FileNotFoundError(f"Build the index first: {index}")
    if mode not in {"keyword", "dense", "hybrid"} or limit < 1:
        raise ValueError("Choose a valid retrieval mode and a positive result limit.")
    if not question.strip():
        return []
    specification = route(question) if routing else None
    depth = max(50, limit)
    with closing(sqlite3.connect(index)) as db:
        if mode == "keyword":
            hits = keyword_hits(db, question, specification, depth)
        elif mode == "dense":
            hits = dense_hits(db, question, specification, depth)
        else:
            hits = fuse([
                dense_hits(db, question, specification, depth),
                keyword_hits(db, question, specification, depth),
            ])

    if reranking and hits:
        candidates = [(json.loads(record), score) for _, score, record in hits[:max(30, limit)]]
        passages = [
            f"{row['specification']} section {row['section']} — {row['title']}\n{row['text']}"
            for row, _ in candidates
        ]
        scores = load_reranker().rerank(question, passages, batch_size=8)
        ranked = [(float(score), row) for (row, _), score in zip(candidates, scores, strict=True)]
        return sorted(ranked, key=lambda hit: hit[0], reverse=True)[:limit]
    return [(score, json.loads(record)) for _, score, record in hits[:limit]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=ARTIFACTS / "search.sqlite")
    commands = parser.add_subparsers(dest="command", required=True)
    build_command = commands.add_parser("build")
    build_command.add_argument("--corpus", type=Path, default=ARTIFACTS / "chunks.jsonl")
    find_command = commands.add_parser("search")
    find_command.add_argument("question")
    find_command.add_argument("--mode", choices=("dense", "keyword", "hybrid"), default="hybrid")
    find_command.add_argument("--top", type=int, default=5)
    find_command.add_argument("--routing", action=argparse.BooleanOptionalAction, default=True)
    find_command.add_argument("--reranking", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if args.command == "build":
        build(args.corpus, args.index)
    else:
        if args.top < 1:
            parser.error("--top must be positive")
        if args.routing:
            print(f"Searching: {route(args.question) or 'both specifications'}")
        results = search(args.index, args.question, args.mode, args.top,
                         routing=args.routing, reranking=args.reranking)
        for rank, (score, row) in enumerate(results, start=1):
            excerpt = " ".join(row["text"].split())[:220]
            print(f"{rank}. {row['specification']} section {row['section']} "
                  f"(chunk {row['section_chunk']}) - {row['title']} [{score:.3f}]")
            print(f"   {excerpt}")


if __name__ == "__main__":
    main()

