"""
Task Hub Celery 任务 - 统一到task_worker架构
"""

from task_worker.celery_app import task_celery_app
import asyncio
import logging
from typing import Any, Dict, List

# --- New imports for follow-up scheduling ---
from utils.task_ticket import report_progress

logger = logging.getLogger(__name__)


@task_celery_app.task(name='tasks.task_hub_entry', bind=True)
def task_hub_entry(self, **payload):
    """
    Task Hub 入口任务 - 处理来自task_dispatcher_node的请求

    重要改进：
    1. 直接执行任务，不再发送到tools队列
    2. 使用Celery chain自动触发followup
    3. bind=True 允许访问self用于chain操作

    Expected **payload** structure::
        {
          "conversation_id": str,
          "task_id": str,
          "user_id": str,
          "user_input": str,
          "recent_ctx": list[dict]  # optional
        }
    """
    conversation_id: str = payload["conversation_id"]
    task_id: str = payload["task_id"]
    user_id: str = payload["user_id"]
    user_input: str = payload.get("user_input", "")
    chat_history: str = payload.get("chat_history", "")
    execution_id: str | None = payload.get("execution_id")
    intent: str = payload.get("intent", "")

    logger.info(f"🎯 Task Hub Entry: task_id={task_id}, user_id={user_id}")
    logger.info(f"🎯 Task Hub Payload: intent='{intent}', chat_history_len={len(chat_history)}")

    # 在 Celery 任务中创建新的事件循环
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        result = loop.run_until_complete(
            _execute_task_subgraph(conversation_id, task_id, user_id, user_input, chat_history, execution_id, intent)
        )

        # 确保所有待处理的任务完成
        pending = asyncio.all_tasks(loop)
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

        return result
    except Exception as e:
        logger.error(f"Failed to execute task hub entry: {e}", exc_info=True)
        return {
            "success": False,
            "error": str(e),
            "task_id": task_id,
        }
    finally:
        # 给一点时间让所有操作完成
        try:
            loop.run_until_complete(asyncio.sleep(0.1))
        except:
            pass
        # 确保循环被正确关闭
        try:
            loop.close()
        except:
            pass


async def _execute_task_subgraph(
    conversation_id: str, 
    task_id: str, 
    user_id: str, 
    user_input: str,
    chat_history: str,
    execution_id: str | None = None,
    intent: str = "",
) -> Dict[str, Any]:
    """执行Task Subgraph的异步逻辑"""
    import os
    import redis.asyncio as redis
    
    # Redis配置
    # 默认与其它组件保持一致，避免因主机名不一致导致票据/状态跨实例读写问题
    REDIS_HOST = os.getenv("REDIS_HOST", "redis")
    REDIS_PORT = os.getenv("REDIS_PORT", "6379")
    REDIS_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}/0"
    
    redis_client = redis.from_url(REDIS_URL, decode_responses=False)
    
    try:
        # Build initial state for task subgraph
        init_state: Dict[str, Any] = {
            "_redis_client": redis_client,
            "_celery_app": task_celery_app,  # 使用task_worker的celery app
            "_execution_id": execution_id,
            "conversation_id": conversation_id,
            "user_id": user_id,
            "user_input": user_input,
            "task_id": task_id,
            "chat_history": chat_history,
            "intent": intent,
        }

        logger.info(f"🚀 Executing task subgraph for task_id={task_id}")

        # Execute subgraph
        from graph_worker.subgraphs.task_subgraph import create_task_subgraph
        
        subgraph = create_task_subgraph()
        # 执行子图并获取 **最终 state**
        updated_state: Dict[str, Any] = await subgraph.ainvoke(init_state)

        logger.info(f"✅ Task subgraph completed for task_id={task_id}")

        # ------------------------------------------------------------------
        # 写回票据 (SUCCESS / FAILURE) 并调度 chat.followup 统一回流主对话
        # ------------------------------------------------------------------
        try:
            summary = (
                updated_state.get("summary_so_far")
                or updated_state.get("task_summary")
                or "(no summary)"
            )

            task_results = updated_state.get("task_results", {}) or {}
            errors = task_results.get("errors", {}) or {}
            status = "SUCCESS" if not errors else "FAILURE"
            error_text = "; ".join(f"{k}: {v}" for k, v in errors.items()) if errors else None

            # 1) 更新 Redis 票据
            await report_progress(
                redis_client,
                conversation_id,
                task_id,
                status=status,
                result_summary=summary,
                progress=1,
                **({"error": error_text} if error_text else {})
            )

            # 2) 调度 graph_worker.task_followup 任务（交给 graph_worker 处理）
            # 重要改进：不再发送到 chat 队列，而是发送到 graph_worker
            # 使用 send_task 进行跨 worker 调度（不需要任务在当前 app 中注册）
            result = task_celery_app.send_task(
                "graph_worker.task_followup",  # 改为 graph_worker 的任务
                kwargs={"conversation_id": conversation_id, "task_id": task_id},
                queue="graph_worker",  # 发送到 graph_worker 队列
                routing_key="graph_worker",  # 显式设置路由键确保正确路由
                headers={"task_id": task_id, "conversation_id": conversation_id}  # 添加headers用于调试
            )

            logger.info(
                "📨 Scheduled graph_worker.task_followup after task_hub (conv=%s, task=%s, celery_id=%s)",
                conversation_id,
                task_id,
                result.id if result else "NO_ID"
            )
        except Exception as follow_err:
            logger.error("⚠️ Failed to schedule follow-up: %s", follow_err, exc_info=True)

        return {"status": "completed", "task_id": task_id}
        
    finally:
        await redis_client.close()
