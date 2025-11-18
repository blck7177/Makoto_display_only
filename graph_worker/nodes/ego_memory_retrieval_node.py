"""
Ego Memory Retrieval Node - 向量 + 词法双通道记忆召回

在 v4 时代，该节点负责从本地 FAISS + 简单词法索引中检索与当前
user_input 最相关的人格记忆片段。v5 保留占位后被禁用。

现在恢复完整逻辑，以便 Ego 在思考和回复阶段能引用这些“自我记忆”。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, TypedDict

# LangChain 依赖（在 requirements.txt 中新增）
try:
    from langchain_community.vectorstores import FAISS  # type: ignore
    from langchain_openai.embeddings import OpenAIEmbeddings  # type: ignore

    _EMB_AVAILABLE = True
except ImportError:
    # 允许缺失依赖时降级为纯词法检索
    _EMB_AVAILABLE = False

# ===========================
# State 定义
# ===========================


class Memory(TypedDict):
    """单条记忆项"""

    content: str
    timestamp: str
    relevance_score: float


class MemoryRetrievalNodeOutput(TypedDict):
    """节点输出结构"""

    relevant_memories: List[Memory]
    memory_count: int
    retrieval_time_ms: float


# -------------------------------
# 词法检索的简易倒排索引
# -------------------------------


class _SimpleMemoryStore:
    _records: list[str] = []

    @classmethod
    def add(cls, text: str):
        if text:
            cls._records.append(text)

    @classmethod
    def search(cls, query: str, k: int = 5) -> list[str]:
        """非常简单的 token overlap 排序"""

        import re

        if not cls._records:
            return []

        tokens = set(re.findall(r"\w+", query.lower())) if query else set()

        scored: list[tuple[int, str]] = []
        for doc in cls._records:
            doc_tokens = set(re.findall(r"\w+", doc.lower()))
            overlap = len(tokens & doc_tokens)
            scored.append((overlap, doc))

        scored.sort(key=lambda t: t[0], reverse=True)
        return [d for _s, d in scored[:k]]


# -------------------------------
# 向量检索 helper
# -------------------------------


_VECTOR_STORE_PATH = Path(__file__).resolve().parent.parent.parent / "persona_data" / "memory_vectorstore_segmented"


def _load_vector_store():
    if not _EMB_AVAILABLE:
        return None

    faiss_idx = _VECTOR_STORE_PATH / "index.faiss"
    if not faiss_idx.exists():
        print("ℹ️  FAISS index not found, vector search disabled")
        return None

    try:
        embeddings = OpenAIEmbeddings()
        store = FAISS.load_local(
            str(_VECTOR_STORE_PATH), embeddings, allow_dangerous_deserialization=True
        )
        return store
    except Exception as exc:  # noqa: BLE001
        print(f"⚠️  Failed to load vector store: {exc}")
        return None


# 缓存避免重复加载
_VECTOR_STORE = _load_vector_store()


# ===========================
# 节点实现
# ===========================


async def ego_memory_retrieval_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """向量 + 词法召回，返回 recall_memories 列表"""

    start_ts = datetime.now()

    user_input = state.get("user_input", "")
    chat_history = state.get("chat_history", "")

    # ---------- 向量检索 ----------
    vector_hits: list[str] = []
    if user_input and _VECTOR_STORE is not None:
        try:
            docs = _VECTOR_STORE.similarity_search(user_input, k=3)  # type: ignore[attr-defined]  # limit to top 3
            vector_hits = [d.page_content for d in docs]
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️  Vector search failed: {exc}")

    # ---------- 词法检索 ----------
    lexical_hits = _SimpleMemoryStore.search(user_input, k=5)

    # ---------- 合并去重 ----------
    merged: list[str] = []
    for m in vector_hits + lexical_hits:
        if m and m not in merged:
            merged.append(m)

    # ---------- 更新临时存储 ----------
    _SimpleMemoryStore.add(chat_history)
    _SimpleMemoryStore.add(user_input)

    # ---------- 构建输出 ----------
    node_output: MemoryRetrievalNodeOutput = {
        "relevant_memories": [
            {"content": m, "timestamp": "", "relevance_score": 0.0} for m in merged[:3]
        ],  # store only top 3 in detailed list
        "memory_count": min(len(merged), 3),
        "retrieval_time_ms": (datetime.now() - start_ts).total_seconds() * 1000,
    }

    return {
        "ego_memory_retrieval": node_output,
        "persona_background": vector_hits,  # 向量检索结果
        "persona_memory": lexical_hits,     # 词法检索结果
    }