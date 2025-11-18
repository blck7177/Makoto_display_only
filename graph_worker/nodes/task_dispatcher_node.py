"""Task Dispatcher Node

When `ego_rational` determines that a tool is required (`need_tool=True`),
this node creates a Redis ticket and dispatches a Celery task. It returns
only lightweight ack information to be merged into the graph state.

Prerequisites
------------
* `utils.task_ticket.report_progress` is available for writing tickets.
* Celery app instance is passed via `_celery_app` field in state (see
  execute_graph).
* ENV flag `ASYNC_TASK_FLOW` controls whether this node is active.
"""
from __future__ import annotations

import os
import time
import uuid
import logging
from typing import Any, Dict

from utils.task_ticket import report_progress, DEFAULT_TICKET_TTL

logger = logging.getLogger(__name__)


async def task_dispatcher_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatch long-running tool task via Celery and write Redis ticket.

    Returns a minimal dict: {"immediate_ack": str, "task_id": str}
    """
    # -----------------------------
    # Feature flag gate
    # -----------------------------
    # Allow turning off async task flow via env variable to simplify testing / debug.
    # When ASYNC_TASK_FLOW is not explicitly set to 'true', the dispatcher becomes a no-op
    # and returns an empty dict so the graph continues without spawning any tool tasks.

    # Default to true if not set
    async_task_flow = os.getenv("ASYNC_TASK_FLOW", "true").lower()
    print(f"🎯 [task_dispatcher] ASYNC_TASK_FLOW={os.getenv('ASYNC_TASK_FLOW', 'NOT_SET')}, parsed={async_task_flow}")
    
    if async_task_flow != "true":
        print(f"🎯 [task_dispatcher] Async task flow disabled, returning empty dict")
        return {}

    # Dispatcher active below

    # -- Extract required fields --
    redis_client = state.get("_redis_client")
    celery_app = state.get("_celery_app")
    
    logger.info(f"🎯 [task_dispatcher] Infrastructure check: redis_client={redis_client is not None}, celery_app={celery_app is not None}")
    if celery_app:
        logger.info(f"🎯 [task_dispatcher] Injected celery_app details: main={celery_app.main}, broker={getattr(celery_app.conf, 'broker_url', 'N/A')}")

    if redis_client is None:
        logger.error(f"🎯 [task_dispatcher] Missing Redis client, cannot proceed")
        return {"error": "missing_redis_client"}
    
    # Note: celery_app可以为None，我们会使用current_app作为主要方案

    conv_id: str | None = state.get("conversation_id")
    user_id: str | None = state.get("user_id")
    exec_id: str | None = state.get("_execution_id")
    
    print(f"🎯 [task_dispatcher] conv_id={conv_id}, user_id={user_id}")

    # Fallback: if conversation_id is missing, use execution_id as ticket namespace
    if not conv_id and exec_id:
        conv_id = exec_id
        print(f"🎯 [task_dispatcher] conversation_id missing; fallback to execution_id={exec_id}")

    # Remove specific tool selection; dispatcher now only triggers hub
    # Require user_id and at least one of conversation_id / execution_id
    if not user_id or not conv_id:
        print(f"🎯 [task_dispatcher] Missing identifiers after fallback: conv_id={bool(conv_id)}, user_id={bool(user_id)}, exec_id={bool(exec_id)}")
        return {}

    # Generate short task_id
    task_id = uuid.uuid4().hex[:12]
    now_ms = int(time.time() * 1000)

    # Use flat chat_history string produced by Ego / Memory (if any)
    chat_history = state.get("chat_history", "")

    hub_payload = {
        "conversation_id": conv_id,
        "task_id": task_id,
        "user_id": user_id,
        "user_input": state.get("user_input", ""),
        "chat_history": chat_history,
        "execution_id": state.get("_execution_id"),
        "intent": state.get("intent", ""),
    }

    # Debug: print lengths of key payload fields
    try:
        intent_str = state.get("intent", "")
        print(f"🎯 [task_dispatcher] Field lengths: chat_history_len={len(chat_history)}, intent_len={len(intent_str)}")
    except Exception as _len_err:
        print(f"🎯 [task_dispatcher] Failed to compute field lengths: {_len_err}")

    # Create placeholder ticket (QUEUED) - do NOT include keys already passed positionally
    placeholder_ticket = {
        "user_id": user_id,
        "status": "PENDING",
        "progress": 0,
        "created_ts": now_ms,
        "updated_ts": now_ms,
    }

    try:
        # Save minimal ticket
        await report_progress(redis_client, conv_id, task_id, **placeholder_ticket)

        # Send to task worker using current_app for proper routing
        print(f"🎯 [task_dispatcher] Sending task to task_worker queue: tasks.task_hub_entry")
        print(f"🎯 [task_dispatcher] Payload: {hub_payload}")
        
        # Use current_app for proper routing, with fallback to injected celery_app
        task = None
        try:
            from celery import current_app
            task = current_app.send_task(
                "tasks.task_hub_entry",
                kwargs=hub_payload,
                queue="task_worker",
                routing_key="task_worker",  # Explicit routing key for better reliability
                headers={"task_id": task_id, "conversation_id": conv_id},
            )
            print(f"🎯 [task_dispatcher] Used current_app for task routing")
        except Exception as current_app_err:
            print(f"🎯 [task_dispatcher] current_app failed: {current_app_err}, trying injected celery_app")
            # Fallback to injected celery_app if current_app fails
            if celery_app:
                task = celery_app.send_task(
                    "tasks.task_hub_entry",
                    kwargs=hub_payload,
                    queue="task_worker",
                    routing_key="task_worker",
                    headers={"task_id": task_id, "conversation_id": conv_id},
                )
                print(f"🎯 [task_dispatcher] Used injected celery_app as fallback")
            else:
                raise Exception("Both current_app and injected celery_app unavailable")
        
        print(f"🎯 [task_dispatcher] Task sent successfully with celery_task_id: {task.id}, custom_task_id: {task_id}")

        # -------------------- 发布任务排队事件供监听 --------------------
        import json
        channel = f"graph:{user_id}:{task_id}:task_queued"
        task_event = {
            "timestamp": now_ms,
            "conversation_id": conv_id,
            "task_id": task_id,
            "celery_task_id": task.id,  # 添加Celery任务ID用于调试
            "user_id": user_id,
            "payload": hub_payload,
            "status": "queued",
        }
        await redis_client.publish(channel, json.dumps(task_event))
        
        logger.info(f"✅ [task_dispatcher] Successfully dispatched task {task_id} for conversation {conv_id}")
        
    except Exception as err:
        # 详细记录错误信息，但不打断对话流
        logger.error(f"❌ [task_dispatcher] Task dispatch failed for task_id={task_id}, conv_id={conv_id}: {err}", exc_info=True)
        
        # 尝试更新票据状态为失败
        try:
            await report_progress(
                redis_client, conv_id, task_id,
                status="FAILURE",
                progress=0,
                error=str(err),
                updated_ts=int(time.time() * 1000)
            )
            logger.info(f"📝 [task_dispatcher] Updated ticket status to FAILURE for task_id={task_id}")
        except Exception as ticket_err:
            logger.error(f"❌ [task_dispatcher] Failed to update ticket status: {ticket_err}")
        
        return {
            "error": "task_dispatch_failed", 
            "reason": str(err),
            "task_id": task_id  # 返回task_id用于调试
        }

    ack_text = "好的，我正在处理你的请求，稍后告诉你结果。"
    return {
        "immediate_ack": ack_text,
        "task_id": task_id,
    }
