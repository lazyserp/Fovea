"""TF-IDF cosine similarity clustering for unlabeled failure traces."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "was", "were", "from", "into",
    "not", "did", "does", "have", "has", "had", "are", "but", "our", "your",
    "tool", "trace", "agent", "failed", "error", "returned", "called",
}


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return [w for w in words if len(w) > 2 and w not in STOPWORDS]


def _tfidf_vectors(docs: list[list[str]]) -> list[dict[str, float]]:
    n_docs = len(docs)
    df: Counter[str] = Counter()
    for tokens in docs:
        for tok in set(tokens):
            df[tok] += 1

    vectors: list[dict[str, float]] = []
    for tokens in docs:
        tf = Counter(tokens)
        total = max(len(tokens), 1)
        vec: dict[str, float] = {}
        for tok, count in tf.items():
            idf = math.log((1 + n_docs) / (1 + df[tok])) + 1.0
            vec[tok] = (count / total) * idf
        vectors.append(vec)
    return vectors


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def cluster_failures(
    failure_records: list[dict[str, Any]],
    similarity_threshold: float = 0.25,
) -> list[dict[str, Any]]:
    """Group {"trace_id", "text"} records by TF-IDF cosine similarity."""
    if not failure_records:
        return []

    tokenized = [_tokenize(str(rec.get("text", ""))) for rec in failure_records]
    vectors = _tfidf_vectors(tokenized)

    clusters: list[dict[str, Any]] = []
    for idx, (rec, vec) in enumerate(zip(failure_records, vectors)):
        best_cluster = None
        best_sim = -1.0
        for cl in clusters:
            sim = _cosine(vec, cl["centroid"])
            if sim > best_sim:
                best_sim = sim
                best_cluster = cl

        if best_cluster is not None and best_sim >= similarity_threshold:
            best_cluster["indices"].append(idx)
            for tok, weight in vec.items():
                best_cluster["centroid"][tok] = best_cluster["centroid"].get(tok, 0.0) + weight
        else:
            clusters.append({"indices": [idx], "centroid": dict(vec)})

    results: list[dict[str, Any]] = []
    for cl_idx, cl in enumerate(
        sorted(clusters, key=lambda c: len(c["indices"]), reverse=True), start=1
    ):
        top_terms = [
            term
            for term, _ in sorted(
                cl["centroid"].items(), key=lambda kv: kv[1], reverse=True
            )[:3]
        ]
        label = "_".join(top_terms) if top_terms else f"cluster_{cl_idx}"
        members = [failure_records[i] for i in cl["indices"]]
        results.append(
            {
                "cluster_id": f"CL-{cl_idx:02d}",
                "label": label,
                "count": len(members),
                "trace_ids": [m.get("trace_id", "") for m in members],
                "sample_text": members[0].get("text", ""),
            }
        )
    return results
