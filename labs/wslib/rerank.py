"""
Cross-encoder reranking.

A bi-encoder embeds the query and the document separately, so it can precompute
the whole corpus. A cross-encoder reads the pair *together* with full attention
across both — much better judgement, and nothing cacheable.

That asymmetry is the whole design: retrieve wide and cheap, then re-score a
narrow candidate set expensively. Reranking 50 candidates is affordable;
reranking a million documents is not a thing you do.

Scores are cached per (query, document) pair, so re-running a lab cell is
instant, and a candidate list that comes out in a different order on another
CPU still finds its scores.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ~90 MB, CPU-friendly, the standard MS MARCO cross-encoder.
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _rank(candidate_ids: Sequence[int], scores: np.ndarray) -> List[int]:
    """Candidate ids by score, best first; equal scores fall back to the lower id,
    so the result never depends on the order the candidates arrived in."""
    ids = np.asarray(candidate_ids, dtype=np.int64)
    return [int(ids[i]) for i in np.lexsort((ids, -scores))]


class PairScores:
    """Cross-encoder scores stored per (query, document) pair.

    A pair's score depends only on the model and the two texts. Retrieval score
    ties break differently on different CPUs, which reorders candidate lists, so
    the cache must not depend on the list — only on the pairs in it.
    """

    def __init__(self, path: Path):
        self.path = path
        self._scores: Dict[Tuple[str, int], float] = {}
        self.added = 0

    @classmethod
    def load(cls, data_dir: Path | str, cache_tag: str, model_name: str) -> "PairScores":
        model_hash = hashlib.sha1(model_name.encode()).hexdigest()[:12]
        store = cls(Path(data_dir) / f"rerank_{cache_tag}_{model_hash}.npz")
        if store.path.exists():
            blob = np.load(store.path)
            queries = blob["queries"]
            for qi, doc, score in zip(blob["query_index"], blob["doc"], blob["score"]):
                store._scores[(str(queries[qi]), int(doc))] = float(score)
        return store

    def __len__(self) -> int:
        return len(self._scores)

    def get(self, query: str, doc: int) -> Optional[float]:
        return self._scores.get((query, int(doc)))

    def add(self, query: str, docs: Sequence[int], scores: Sequence[float]) -> None:
        for doc, score in zip(docs, scores):
            self._scores[(query, int(doc))] = float(score)
        self.added += len(docs)

    def save(self) -> None:
        queries = sorted({q for q, _ in self._scores})
        index = {q: i for i, q in enumerate(queries)}
        keys = list(self._scores)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.path,
            queries=np.array(queries, dtype=str),
            query_index=np.array([index[q] for q, _ in keys], dtype=np.int32),
            doc=np.array([d for _, d in keys], dtype=np.int64),
            score=np.array([self._scores[k] for k in keys], dtype=np.float32),
        )


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_RERANKER, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        """Relevance score per (query, text) pair. Higher is better.

        These are logits, not probabilities, and not comparable across queries —
        which is fine, because reranking only ever sorts within one query.
        """
        if not texts:
            return np.zeros(0, dtype=np.float32)
        model = self._load()
        pairs = [(query, t) for t in texts]
        scores = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return np.asarray(scores, dtype=np.float32)

    def rerank(
        self, query: str, candidate_ids: Sequence[int], texts: Sequence[str]
    ) -> List[int]:
        """Reorder candidate ids by cross-encoder score, best first."""
        if len(candidate_ids) == 0:
            return []
        return _rank(candidate_ids, self.score(query, [texts[i] for i in candidate_ids]))

    # ── batch over a whole query set, with a cache ─────────────────────────

    def rerank_all(
        self,
        queries: Sequence[str],
        candidates: Sequence[Sequence[int]],
        texts: Sequence[str],
        cache_tag: Optional[str] = None,
        data_dir: Path | str = DATA_DIR,
        verbose: bool = True,
    ) -> List[List[int]]:
        """Rerank every query's candidate list, scoring only pairs not yet cached.

        `cache_tag` names the scores' provenance — dataset and any text
        truncation — because the cache stores scores, not the texts behind them.
        Without a tag, every pair is scored live.
        """
        store = PairScores.load(data_dir, cache_tag, self.model_name) if cache_tag \
            else PairScores(Path(data_dir) / "unused")
        todo = [[int(d) for d in cand if store.get(q, d) is None]
                for q, cand in zip(queries, candidates)]
        total = sum(len(c) for c in candidates)
        live = sum(len(t) for t in todo)
        if verbose:
            if live:
                print(f"  scoring {live:,} (query, document) pairs on CPU ...")
            else:
                print(f"  reranker cache hit: all {total:,} pairs ({store.path.name})")

        for q, docs in zip(queries, todo):
            if docs:
                store.add(q, docs, self.score(q, [texts[d] for d in docs]))
        if cache_tag and store.added:
            store.save()
            if verbose:
                print(f"  cached {store.added:,} new pairs to {store.path.name}")

        return [_rank(cand, np.array([store.get(q, d) for d in cand], dtype=np.float32))
                for q, cand in zip(queries, candidates)]
