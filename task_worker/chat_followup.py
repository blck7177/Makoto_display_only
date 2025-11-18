"""chat.followup task dedicated for 'chat' queue worker."""
from __future__ import annotations

import asyncio
import json
import logging

import redis.asyncio as aioredis
from task_worker.celery_app import task_celery_app
from graph_worker.graph import execute_graph

logger = logging.getLogger(__name__)

@task_celery_app.task(name="chat.followup", queue="chat", max_retries=3)
def chat_followup(conversation_id: str, task_id: str):
    async def _run():
        import os
        host = os.getenv("REDIS_HOST", "localhost")
        port = os.getenv("REDIS_PORT", "6379")
        db = os.getenv("REDIS_DB", "0")
        password = os.getenv("REDIS_PASSWORD", "")
        if password:
            url = f"redis://:{password}@{host}:{port}/{db}"
        else:
            url = f"redis://{host}:{port}/{db}"
        redis_client = aioredis.from_url(url, decode_responses=False)

        lock_key = f"followup_done:{task_id}"
        if not await redis_client.setnx(lock_key, 1):
            logger.info("[chat.followup] already processed task_id=%s", task_id)
            return
        await redis_client.expire(lock_key, 6 * 3600)

        ticket_raw = await redis_client.hget(f"active_tasks:{conversation_id}", task_id)
        ticket = json.loads(ticket_raw or "{}")
        summary = ticket.get("result_summary") or ticket.get("error") or "(no result)"
        user_id = ticket.get("user_id")

        await execute_graph(
            {
                "conversation_id": conversation_id,
                "user_id": user_id,
                "system_event": "task_done",
                "summary_so_far": summary,
                "force_response_only": True,
                "channels": ["task_followup"],
            },
            redis_client=redis_client,
        )

        # cleanup finished ticket
        await redis_client.hdel(f"active_tasks:{conversation_id}", task_id)
        await redis_client.zrem(f"taskline:{conversation_id}", task_id)

        # 删除幂等锁键释放内存
        await redis_client.delete(lock_key)

    asyncio.run(_run())
