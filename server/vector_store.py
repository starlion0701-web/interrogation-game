"""세션별 증거 및 용의자 진술 Chroma DB 벡터 저장·검색 모듈.

GoogleGenerativeAIEmbeddings가 사용 가능하면 Chroma DB로 의미 기반 검색을 수행하고,
오프라인/임베딩 호출 불가 상황에서는 키워드 점수 기반 폴백 검색을 안전하게 제공합니다.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = os.getenv("GOOGLE_EMBEDDING_MODEL", "models/text-embedding-004")
DEFAULT_CHROMA_ROOT = os.getenv("CHROMA_PERSIST_DIR", "./chroma_cases")


class SessionEvidenceStore:
    """단일 수사 세션의 현장 증거와 용의자 진술을 색인·검색하는 저장소."""

    def __init__(self, session_id: str, persist_root: str = DEFAULT_CHROMA_ROOT) -> None:
        self.session_id = session_id
        self.collection_name = f"case_{re.sub(r'[^a-zA-Z0-9_]', '_', session_id)[:40]}"
        self.persist_dir = str(Path(persist_root) / self.collection_name)
        self._records: List[Document] = []
        self._vectorstore = self._init_chroma()

    def _init_chroma(self):
        google_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not google_key:
            return None
        if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
            os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

        try:
            from langchain_chroma import Chroma
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
            embeddings = GoogleGenerativeAIEmbeddings(model=DEFAULT_EMBEDDING_MODEL)
            return Chroma(
                collection_name=self.collection_name,
                embedding_function=embeddings,
                persist_directory=self.persist_dir,
            )
        except Exception as exc:
            logger.warning("Chroma DB 초기화 실패, 인메모리 폴백 사용: %s", exc)
            return None

    def add_record(self, text: str, metadata: Dict[str, Any]) -> None:
        """증거 또는 진술 1건을 저장소에 적재합니다."""
        clean_text = text.strip()
        if not clean_text:
            return
        doc = Document(page_content=clean_text, metadata=metadata)
        self._records.append(doc)

        if self._vectorstore is not None:
            try:
                self._vectorstore.add_documents([doc])
            except Exception as exc:
                logger.warning("Chroma 적재 실패(폴백 유지): %s", exc)

    def search(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        """질의와 가장 관련 높은 증거·진술 상위 k건을 반환합니다."""
        if not self._records:
            return []

        if self._vectorstore is not None:
            try:
                doc_count = self._vectorstore._collection.count()
                if doc_count > 0:
                    retriever = self._vectorstore.as_retriever(
                        search_kwargs={"k": min(k, doc_count)}
                    )
                    docs = retriever.invoke(query)
                    return [
                        {"content": d.page_content, "metadata": d.metadata}
                        for d in docs
                    ]
            except Exception as exc:
                logger.warning("Chroma 검색 실패, 키워드 폴백 사용: %s", exc)

        # 키워드 토큰 매칭 폴백
        tokens = [tok for tok in re.findall(r"[가-힣a-zA-Z0-9#]+", query.lower()) if len(tok) >= 2]
        scored = []
        for idx, doc in enumerate(self._records):
            haystack = (doc.page_content + " " + str(doc.metadata)).lower()
            score = sum(1 for tok in tokens if tok in haystack)
            scored.append((score, idx, doc))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top_docs = [item[2] for item in scored[:k]]
        return [{"content": d.page_content, "metadata": d.metadata} for d in top_docs]


if __name__ == "__main__":
    store = SessionEvidenceStore("selftest")
    store.add_record("박진우는 10시 12분에 발전기실 쪽으로 갔다.", {"source": "한서연 진술"})
    print(store.search("발전기실 박진우", k=2))
