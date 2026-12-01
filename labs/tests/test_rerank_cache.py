"""
ABOUTME: Checks the cross-encoder score cache: scores are stored per (query, document) pair, so
ABOUTME: a reordered or partly different candidate list reuses them and only new pairs are scored.

The first part uses a temporary cache and the real cross-encoder on a handful of
pairs. The second part needs the prepared NFCorpus cache (see README) and checks
that every pair Lab 4 could rerank, on any CPU, is already precomputed.
Takes about a minute.
Run with:  python tests/test_rerank_cache.py
"""

import contextlib
import io
import re
import sys
import tempfile
from pathlib import Path

LABS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LABS))

import numpy as np  # noqa: E402

import wslib  # noqa: E402,F401  (sets thread counts before faiss and torch load)
from wslib import corpus as corpus_mod, embed, fusion, indexes, rerank, sparse  # noqa: E402

FAILED = []


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label:<62} {detail}")
    if not ok:
        FAILED.append(label)


def run(reranker, queries, cands, texts, data_dir):
    """rerank_all's result, plus how many pairs it scored live."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = reranker.rerank_all(queries, cands, texts, cache_tag="test", data_dir=data_dir)
    m = re.search(r"scoring ([\d,]+) \(query, document\) pairs", out.getvalue())
    return result, int(m.group(1).replace(",", "")) if m else 0


TEXTS = [
    "Vitamin D deficiency is associated with bone loss in older adults.",
    "Cholecalciferol supplementation raised serum vitamin D levels.",
    "The stock market fell sharply on Tuesday.",
    "Regular exercise improves bone density.",
    "A recipe for tomato soup with basil.",
    "Calcium and vitamin D together reduce fracture risk.",
]
QUERIES = ["does vitamin D help bones", "tomato soup recipe"]
CANDS = [[0, 1, 2, 3, 5], [4, 2, 3]]

reranker = rerank.CrossEncoderReranker()
with tempfile.TemporaryDirectory() as tmp:
    first, live = run(reranker, QUERIES, CANDS, TEXTS, tmp)
    check("first run scores every pair live", live == 8, f"{live} scored")
    direct = [reranker.rerank(q, c, TEXTS) for q, c in zip(QUERIES, CANDS)]
    check("cached ranking equals a direct rerank", first == direct, f"{first} vs {direct}")

    shuffled = [list(reversed(c)) for c in CANDS]
    again, live = run(reranker, QUERIES, shuffled, TEXTS, tmp)
    check("reordered candidates are a full cache hit", live == 0, f"{live} scored")
    check("reordered candidates rank the same", again == first, f"{again} vs {first}")

    grown = [CANDS[0][:3] + [4], CANDS[1]]
    more, live = run(reranker, QUERIES, grown, TEXTS, tmp)
    check("a new candidate scores only the missing pair", live == 1, f"{live} scored")
    check("a new candidate is ranked among the cached ones",
          sorted(more[0]) == sorted(grown[0]), f"{more[0]}")
    _, live = run(reranker, QUERIES, grown, TEXTS, tmp)
    check("the newly scored pair is saved", live == 0, f"{live} scored")

# ── Lab 4: every pair any CPU could ask for is precomputed ─────────────────
# Lab 4 reranks RRF's top 30 from dense top-100 and BM25 top-100. Score ties
# break differently on different CPUs, so the top 30 can differ, but it is
# always drawn from those two lists.
c = corpus_mod.load("nfcorpus")
qids, qvecs = embed.cached_query_embeddings(c)
jq = c.judged_queries()
qtexts = [jq[q] for q in qids]
docs = embed.cached_corpus_embeddings(c)
dense = indexes.ExactIndex(docs)
bm25 = sparse.BM25Index(c.texts)
pools = []
for i in range(len(qids)):
    d_ids = dense.search(qvecs[i][None, :], 100).ids[0]
    b_ids = bm25.search(qtexts[i], 100)[0]
    pools.append(sorted(set(map(int, d_ids)) | set(map(int, b_ids))))
cache = rerank.PairScores.load(rerank.DATA_DIR, "nfcorpus-t1200", reranker.model_name)
missing = sum(1 for q, pool in zip(qtexts, pools) for d in pool if cache.get(q, d) is None)
total = sum(len(p) for p in pools)
check("every dense/BM25 top-100 pair for Lab 4 is precomputed", missing == 0,
      f"{missing:,} of {total:,} missing")

print()
if FAILED:
    print(f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("all rerank cache tests passed")
