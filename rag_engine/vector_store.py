import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_PATH = ROOT_DIR / "artifacts" / "rag_index.pkl"


class HybridVectorStore:
    """
    Curriculum-aware Hybrid RAG Retriever combining:
      1. Sublinear TF-IDF (1-2 gram lexical precision for technical terms/acronyms)
      2. TruncatedSVD latent semantic vectors (conceptual similarity)
    Zero external vector DB or C++ compiler dependencies; persists cleanly to disk.
    """

    def __init__(self, index_path: Path = DEFAULT_INDEX_PATH):
        self.index_path = Path(index_path)
        self.chunks: list[dict[str, Any]] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self.svd: TruncatedSVD | None = None
        self.dense_matrix: np.ndarray | None = None

        if self.index_path.exists():
            self.load()

    def _rebuild_index(self) -> None:
        if not self.chunks:
            self.vectorizer = None
            self.tfidf_matrix = None
            self.svd = None
            self.dense_matrix = None
            return

        corpus = [
            f"{c['subject']}. {c['unit']}. {c['topic']}. {c['text']}"
            for c in self.chunks
        ]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            max_features=8000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

        # Build latent semantic vectors when corpus has enough diversity
        n_docs, n_terms = self.tfidf_matrix.shape
        if n_docs >= 4 and n_terms >= 4:
            n_comp = min(64, n_docs - 1, n_terms - 1)
            self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
            raw_dense = self.svd.fit_transform(self.tfidf_matrix)
            self.dense_matrix = normalize(raw_dense).astype(np.float32)
        else:
            self.svd = None
            self.dense_matrix = None

    def rebuild_from_chunks(self, chunks: list[dict[str, Any]]) -> int:
        self.chunks = list(chunks)
        self._rebuild_index()
        self.save()
        return len(self.chunks)

    def add_chunks(self, new_chunks: list[dict[str, Any]]) -> int:
        self.chunks.extend(new_chunks)
        self._rebuild_index()
        self.save()
        return len(self.chunks)

    def remove_document(self, doc_id: int) -> int:
        self.chunks = [c for c in self.chunks if c.get("doc_id") != doc_id]
        self._rebuild_index()
        self.save()
        return len(self.chunks)

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump(
                {
                    "chunks": self.chunks,
                    "vectorizer": self.vectorizer,
                    "tfidf_matrix": self.tfidf_matrix,
                    "svd": self.svd,
                    "dense_matrix": self.dense_matrix,
                },
                f,
            )

    def load(self) -> None:
        with open(self.index_path, "rb") as f:
            state = pickle.load(f)
        self.chunks = state.get("chunks", [])
        self.vectorizer = state.get("vectorizer")
        self.tfidf_matrix = state.get("tfidf_matrix")
        self.svd = state.get("svd")
        self.dense_matrix = state.get("dense_matrix")

    def search(
        self,
        query: str,
        top_k: int = 4,
        subject: str | None = None,
        unit: str | None = None,
        topic: str | None = None,
        min_score: float = 0.05,
    ) -> list[dict[str, Any]]:
        """Retrieves the top-k curriculum-filtered chunks ranked by hybrid lexical + semantic score."""
        if not self.chunks or self.vectorizer is None or not query.strip():
            return []

        q_tfidf = self.vectorizer.transform([query])
        lex_scores = (self.tfidf_matrix @ q_tfidf.T).toarray().ravel()

        if self.svd is not None and self.dense_matrix is not None:
            q_svd = self.svd.transform(q_tfidf)
            q_norm = np.linalg.norm(q_svd)
            if q_norm > 1e-9:
                sem_scores = (self.dense_matrix @ (q_svd / q_norm).T).ravel()
                scores = 0.65 * lex_scores + 0.35 * np.clip(sem_scores, 0.0, 1.0)
            else:
                scores = lex_scores
        else:
            scores = lex_scores

        # Filter indices by curriculum hierarchy if requested
        candidate_indices = []
        for idx, ch in enumerate(self.chunks):
            if subject and ch["subject"].lower() != subject.strip().lower():
                continue
            if unit and ch["unit"].lower() != unit.strip().lower():
                continue
            if topic and ch["topic"].lower() != topic.strip().lower():
                continue
            candidate_indices.append(idx)

        if not candidate_indices:
            return []

        ranked = sorted(candidate_indices, key=lambda i: float(scores[i]), reverse=True)
        results = []
        for idx in ranked[:top_k]:
            sc = float(scores[idx])
            if sc < min_score and results:
                continue
            item = dict(self.chunks[idx])
            item["score"] = round(sc, 4)
            results.append(item)

        return results

    def get_syllabus_tree(self) -> dict[str, Any]:
        """Returns structured Subject -> Unit -> Topics summary for the UI sidebar."""
        tree: dict[str, dict[str, list[str]]] = {}
        for ch in self.chunks:
            subj = ch["subject"]
            unit = ch["unit"]
            topic = ch["topic"]
            tree.setdefault(subj, {}).setdefault(unit, [])
            if topic not in tree[subj][unit]:
                tree[subj][unit].append(topic)
        return tree