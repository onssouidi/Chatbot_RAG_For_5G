"""Run the labeled 5G chatbot evaluation with the existing index and local models."""

import argparse
import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import mean

from answer import FALLBACK, answer
from demo import model_server
from search_index import ARTIFACTS, DATA, dense_hits, fuse, keyword_hits, load_reranker, route


CONFIGS = {
    "full": ("hybrid", True, True),
    "without_hybrid": ("dense", True, True),
    "without_reranking": ("hybrid", True, False),
    "without_routing": ("hybrid", False, True),
    "dense_only": ("dense", False, False),
    "bm25_only": ("keyword", False, False),
}


def load_questions():
    return json.loads((DATA / "evaluation_questions.json").read_text(encoding="utf-8-sig"))


def identity(record):
    return record["specification"], record["section"]


def rankings(db, question):
    """Share first-stage ranks and cross-encoder scores across ablations."""
    scoped = route(question)
    scopes = {None, scoped}
    dense = {scope: dense_hits(db, question, scope, 50) for scope in scopes}
    keyword = {scope: keyword_hits(db, question, scope, 50) for scope in scopes}
    fused = {scope: fuse([dense[scope], keyword[scope]]) for scope in scopes}
    lists = {"dense": dense, "keyword": keyword, "hybrid": fused}

    candidates = {}
    for mode, routing, reranking in CONFIGS.values():
        if reranking:
            for key, _, raw in lists[mode][scoped if routing else None][:30]:
                candidates[key] = json.loads(raw)
    texts = [
        f"{row['specification']} section {row['section']} — {row['title']}\n{row['text']}"
        for row in candidates.values()
    ]
    scores = dict(zip(candidates, load_reranker().rerank(question, texts, batch_size=8), strict=True))
    for name, (mode, routing, reranking) in CONFIGS.items():
        hits = lists[mode][scoped if routing else None]
        if reranking:
            hits = sorted(hits[:30], key=lambda hit: scores[hit[0]], reverse=True)
        yield name, [identity(json.loads(raw)) for _, _, raw in hits]


def retrieval(index, questions, checkpoint, limit):
    labeled = [q for q in questions if q["evidence_groups"]][:limit]
    done = {row["id"] for row in read_records(checkpoint)}
    with closing(sqlite3.connect(index)) as db, checkpoint.open("a", encoding="utf-8") as output:
        for q in labeled:
            if q["id"] in done:
                continue
            expected = [set(map(identity, group)) for group in q["evidence_groups"]]
            per_config = {}
            for name, hits in rankings(db, q["question"]):
                ranks = [next((i for i, pair in enumerate(hits, start=1) if pair in group), None)
                         for group in expected]
                per_config[name] = {
                    "group_ranks": ranks,
                    "top_10": hits[:10],
                }
            output.write(json.dumps({"id": q["id"], "category": q["category"],
                                     "configurations": per_config}) + "\n")
            output.flush()
            print(f"Retrieval {q['id']} complete", flush=True)


def generation(index, questions, checkpoint, limit):
    done = {row["id"] for row in read_records(checkpoint)}
    with model_server(), checkpoint.open("a", encoding="utf-8") as output:
        for q in questions[:limit]:
            if q["id"] in done:
                continue
            result = answer(q["question"], index)
            evidence = []
            for item in result["sources"]:
                row = item["source"]
                evidence.append({"citation": item["citation"], "quote": item["quote"],
                                 "sentence": item["sentence"], "section": row["section"],
                                 "specification": row["specification"]})
            outcome = {"id": q["id"], "category": q["category"],
                       "answer": result["answer"], "fallback": result["answer"] == FALLBACK,
                       "citations": evidence}
            output.write(json.dumps(outcome, ensure_ascii=False) + "\n")
            output.flush()
            print(f"Generation {q['id']} complete", flush=True)


def read_records(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as content:
        return [json.loads(line) for line in content if line.strip()]


def summarize(checkpoint, target):
    records = read_records(checkpoint)
    if not records:
        raise ValueError("Run retrieval before writing the comparison.")
    fields = ["scope", "configuration", "questions", "recall_at_1", "recall_at_5",
              "recall_at_10", "mrr", "mrr_at_10", "all_evidence_at_10"]
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for scope in ("all", "architecture", "nas", "cross-spec"):
            subset = [r for r in records if scope == "all" or r["category"] == scope]
            if not subset:
                continue
            for name in CONFIGS:
                ranks = [r["configurations"][name]["group_ranks"] for r in subset]
                first = [min((i for i in row if i), default=None) for row in ranks]
                row = {"scope": scope, "configuration": name, "questions": len(subset)}
                for k in (1, 5, 10):
                    row[f"recall_at_{k}"] = mean(
                        mean(i is not None and i <= k for i in question) for question in ranks
                    )
                row["mrr"] = mean(1 / i if i else 0 for i in first)
                row["mrr_at_10"] = mean(1 / i if i and i <= 10 else 0 for i in first)
                row["all_evidence_at_10"] = mean(
                    all(i is not None and i <= 10 for i in question) for question in ranks
                )
                writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("retrieval", "generation", "summary"))
    parser.add_argument("--index", type=Path, default=ARTIFACTS / "search.sqlite")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--directory", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    questions = load_questions()
    ranks = args.directory / "evaluation_retrieval.jsonl"
    if args.stage == "retrieval":
        retrieval(args.index, questions, ranks, args.limit)
    elif args.stage == "generation":
        generation(args.index, questions, args.directory / "evaluation_answers.jsonl", args.limit)
    else:
        summarize(ranks, args.directory / "evaluation_retrieval.csv")


if __name__ == "__main__":
    main()

