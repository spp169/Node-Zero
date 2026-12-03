"""Point-in-time, auditable semantic retrieval of historical news.
Vector retrieval is not the price predictor: it supplies dated evidence/features.
No dependencies beyond numpy and standard library.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np

@dataclass(frozen=True)
class Article:
    article_id: str
    published_at: datetime
    available_at: datetime
    ticker: str
    headline: str
    embedding: tuple
    source: str = ''


def utc(dt):
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError('Timestamps must include timezone')
    return dt.astimezone(timezone.utc)


def retrieve_asof(articles, query_embedding, cutoff, k=5, ticker=None):
    """Filter before retrieval. Filter against availability, not just publication."""
    cutoff = utc(cutoff)
    if k <= 0:
        raise ValueError('k must be positive')
    candidates = [a for a in articles if utc(a.published_at) <= cutoff
                  and utc(a.available_at) <= cutoff
                  and (ticker is None or a.ticker == ticker)]
    if not candidates:
        return []
    q = np.asarray(query_embedding, dtype=np.float64)
    if q.ndim != 1 or not np.isfinite(q).all() or np.linalg.norm(q)==0:
        raise ValueError('Invalid query embedding')
    ranked=[]
    for a in candidates:
        e = np.asarray(a.embedding, dtype=np.float64)
        if e.shape != q.shape or not np.isfinite(e).all() or np.linalg.norm(e)==0:
            raise ValueError(f'Invalid embedding in article {a.article_id}')
        similarity = float(e @ q/(np.linalg.norm(e)*np.linalg.norm(q)))
        ranked.append((similarity,a))
    ranked.sort(key=lambda x:(-x[0],x[1].article_id))
    return [{'score':s, 'article':a} for s,a in ranked[:k]]
