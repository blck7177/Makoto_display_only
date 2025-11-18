from __future__ import annotations

"""
Emotion Tag Analyzer – 读取图状态并给出 6 维情绪标签
输出字段: emotion_tags = {"Happy": float, "Angry": float, ...}
与 mental_state / superego 架构保持一致
"""

import asyncio
import json
import os
import time
import logging
from typing import Dict, Any, List

from redis import asyncio as aioredis
from jinja2 import Environment, FileSystemLoader

# Template setup
_TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "templates")
_TEMPLATE_ENV = Environment(loader=FileSystemLoader(_TEMPLATE_DIR), autoescape=False)
_PROMPT_TPL = _TEMPLATE_ENV.get_template("display_tag.j2")

# 日志配置
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger("makoto.persona.emotion_tags")

# Redis config
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = os.getenv("REDIS_PORT", "6379")
REDIS_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}"


async def get_redis_client():
    """Create a fresh aioredis client each call."""
    return await aioredis.from_url(REDIS_URL, decode_responses=True)


class EmotionTagAnalyzer:
    """Simple analyzer that assigns 6-dim emotional tags (0-1) to current dialogue."""

    TAGS: List[str] = [
        "Happy",
        "Angry",
        "Sad",
        "Relaxed",
        "Surprised",
        "Neutral",
    ]

    def __init__(self):
        self.redis = None
        self.performance: Dict[str, Any] = {}
        self.execution_id: str | None = None
        self.user_id: str | None = None

    async def initialize(self):
        self.redis = await get_redis_client()

    # ---------------------------------------------------------------------
    async def _load_state(self, user_id: str, execution_id: str) -> Dict[str, Any]:
        key = f"graph:{user_id}:{execution_id}"
        data = await self.redis.get(key)
        if not data:
            logger.warning(f"No redis state found for {key}")
            return {}
        return json.loads(data)

    # ---------------------------------------------------------------------
    async def execute_emotion_tags(self, user_id: str, execution_id: str, session_id: str) -> Dict[str, Any]:
        """Main public entry – returns dict to celery task."""
        await self.initialize()
        self.execution_id, self.user_id = execution_id, user_id

        state = await self._load_state(user_id, execution_id)

        chat_history = state.get("chat_history_long") or state.get("chat_history") or ""
        # gather current assistant reply if present
        response_data = state.get("response", {})
        assistant_reply = ""
        if isinstance(response_data, dict):
            assistant_reply = response_data.get("response_text", "") or " ".join(response_data.get("response_segments", []))

        logger.info(f"📚 chat_history len={len(chat_history)}, assistant_reply len={len(assistant_reply)}")

        tags = await self._infer_tags(chat_history, assistant_reply)

        # save back to redis state
        await self._save_tags_to_state(user_id, execution_id, state, tags)
        return {"success": True, "emotion_tags": tags, "performance": self.performance}

    # ------------------------------------------------------------------
    async def _infer_tags(self, chat_history: str, assistant_reply: str) -> Dict[str, float]:
        """Call LLM or fallback rule to get 6 floats."""
        from utils.llm_client import send_llm_request_async
        from utils.llm_config import get_llm_config

        prompt = _PROMPT_TPL.render(chat_history=chat_history[-1500:], assistant_reply=assistant_reply)

        cfg = get_llm_config("emotion_tags")  # 可在 config 中添加条目；若无则使用默认
        model, provider, api_key = cfg["model"], cfg["provider"], cfg["api_key"]

        start = time.time()
        if not api_key:
            logger.warning("No API key – use neutral fallback")
            scores = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        else:
            payload = {
                "messages": [{"role": "user", "content": prompt}],
                "model": model,
                "temperature": 0.2,
                "max_tokens": 60,
            }
            resp = await send_llm_request_async(
                payload=payload,
                provider=provider,
                api_key=api_key,
                stream=False,
                task_id=self.execution_id,
                user_id=self.user_id,
                request_type="worker-emotion-tags",
            )
            try:
                scores = json.loads(resp.content.strip())
            except Exception:
                logger.error("LLM output parse failed, default neutral")
                scores = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

        latency = time.time() - start
        self.performance = {
            "model": model if api_key else "rule_based",
            "provider": provider if api_key else "local",
            "latency": latency,
            "timestamp": time.time(),
        }
        return dict(zip(self.TAGS, map(float, scores)))

    # ------------------------------------------------------------------
    async def _save_tags_to_state(
        self,
        user_id: str,
        execution_id: str,
        state: Dict[str, Any],
        tags: Dict[str, float],
    ) -> None:
        key = f"graph:{user_id}:{execution_id}"
        state["emotion_tags"] = tags
        # 持久化
        await self.redis.set(key, json.dumps(state), ex=3600)
        logger.info(f"✅ Emotion tags saved to {key}")
