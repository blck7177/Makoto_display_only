"""
Celery任务定义
执行整个图流程
"""

import asyncio
import json
import os
import logging
from datetime import datetime
from typing import Dict, Any, Optional
from celery import Celery
import redis.asyncio as redis

from graph_worker.graph import execute_graph
from utils.database_broker import send_conversation_to_broker, send_task_response_to_broker
from utils.conversation_redis import store_conversation_id_for_tts
from utils.task_ticket import report_progress

# Setup logger
logger = logging.getLogger(__name__)


# ===========================
# Celery配置
# ===========================

# Redis configuration from environment
REDIS_HOST = os.getenv('REDIS_HOST', 'redis')
REDIS_PORT = os.getenv('REDIS_PORT', '6379')
REDIS_PASSWORD = os.getenv('REDIS_PASSWORD', '')

# Construct Redis URLs
if REDIS_PASSWORD:
    CELERY_BROKER_URL = f"redis://:{REDIS_PASSWORD}@{REDIS_HOST}:{REDIS_PORT}/0"
    CELERY_RESULT_BACKEND = f"redis://:{REDIS_PASSWORD}@{REDIS_HOST}:{REDIS_PORT}/1"
else:
    CELERY_BROKER_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}/0"
    CELERY_RESULT_BACKEND = f"redis://{REDIS_HOST}:{REDIS_PORT}/1"

# Use environment variables if explicitly set, otherwise use constructed URLs
BROKER_URL = os.getenv('CELERY_BROKER_URL', CELERY_BROKER_URL)
BACKEND_URL = os.getenv('CELERY_RESULT_BACKEND', CELERY_RESULT_BACKEND)

celery_app = Celery(
    'graph_worker',
    broker=BROKER_URL,
    backend=BACKEND_URL
)

# Celery配置
celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    # 任务配置
    task_track_started=True,
    task_time_limit=300,  # 5分钟超时
    task_soft_time_limit=240,  # 4分钟软超时
)


# ===========================
# Celery任务
# ===========================

@celery_app.task(name='graph_worker.process_graph', bind=True)
def process_graph(
    self,
    user_id: str,
    user_input: str,
    voice_response: bool,
    lipsync: bool = False,
    image_description: Optional[str] = None,
    conversation_id: Optional[str] = None,
    context: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Celery任务：执行整个图流程

    Args:
        user_id: 用户ID
        user_input: 用户输入
        voice_response: 是否需要语音回复
        lipsync: 是否需要 lipsync 动画数据
        image_description: 图片描述（可选）
        context: 额外上下文

    Returns:
        执行结果
    """
    # 使用asyncio运行异步图，传递Celery task ID作为execution_id
    return asyncio.run(
        _process_graph_async(
            execution_id=self.request.id,  # Use Celery task ID
            user_id=user_id,
            user_input=user_input,
            voice_response=voice_response,
            lipsync=lipsync,
            image_description=image_description,
            conversation_id=conversation_id,
            context=context
        )
    )


async def _process_graph_async(
    execution_id: str,  # Accept execution_id from Celery
    user_id: str,
    user_input: str,
    voice_response: bool,
    lipsync: bool = False,
    image_description: Optional[str] = None,  # Base64-encoded image data string if provided
    conversation_id: Optional[str] = None,
    context: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    异步执行图

    Args:
        execution_id: 执行ID (Celery task ID)
        user_id: 用户ID
        user_input: 用户输入
        voice_response: 是否需要语音回复
        lipsync: 是否需要 lipsync 动画数据
        image_description: 图片描述（可选）
        context: 额外上下文

    Returns:
        执行结果
    """
    # 🔍 DEBUG: 追踪 lipsync 参数接收
    logger.warning(f"🔍 [LIPSYNC-TRACE] graph_worker/tasks.py: _process_graph_async RECEIVED - lipsync={lipsync} (type: {type(lipsync).__name__})")

    redis_client = None

    try:
        # 连接Redis
        redis_client = await redis.from_url(
            "redis://redis:6379",
            decode_responses=False  # 保持bytes以处理各种数据
        )

        # 构建初始state（纯冷启动）
        initial_state = {
            "user_id": user_id,
            "user_input": user_input,
            "voice_response": voice_response,
            "lipsync": lipsync,
            "image_description": image_description,  # Base64 string (e.g., data:image/jpeg;base64,....)
            "conversation_id": conversation_id,  # Include conversation_id from frontend
        }

        # 🔍 DEBUG: 确认 initial_state 包含 lipsync
        logger.warning(f"🔍 [LIPSYNC-TRACE] graph_worker/tasks.py: initial_state lipsync={initial_state.get('lipsync')}")
        
        # 添加context中的配置
        if context:
            initial_state["channels"] = context.get("channels", ["dialog"])
            initial_state["recent_ctx_tokens"] = context.get("recent_ctx_tokens", 1500)
        else:
            initial_state["channels"] = ["dialog"]
            initial_state["recent_ctx_tokens"] = 1500
        
        # mental_state 暂时返回warning，后续实现
        initial_state["mental_state"] = {
            "warning": "mental state not implemented yet"
        }

        # Debug: Confirm initial state before graph execution
        print(f"🚀 [_process_graph_async] Initial state keys: {list(initial_state.keys())}")
        print(f"🚀 [_process_graph_async] conversation_id in initial state: {initial_state.get('conversation_id')}")

        # 发布开始事件（使用双key）
        start_event = {
            "execution_id": execution_id,
            "user_id": user_id,
            "status": "started",
            "user_input": user_input,
            "voice_response": voice_response,
            "image_description": image_description,
            "timestamp": datetime.now().isoformat()
        }
        
        # 使用双key的channel
        await redis_client.publish(
            f"graph:{user_id}:{execution_id}:start",
            json.dumps(start_event)
        )
        
        # 记录开始状态（使用双key）
        start_state_key = f"graph:{user_id}:{execution_id}:start"
        await redis_client.set(
            start_state_key,
            json.dumps(start_event),
            ex=3600  # 1小时过期
        )
        
        # 执行图（传递execution_id）
        final_state = await execute_graph(
            initial_state, 
            redis_client,
            execution_id=execution_id
        )
        
        # ===========================
        # Database Broker Integration
        # ===========================
        # Extract response from ego_node output
        response = final_state.get("response", {})
        response_text = response.get("response_text", "")
        
        # Only send to database if we have a response
        if response_text:
            # Send conversation to database broker with provided conversation_id
            conversation_id_used = await send_conversation_to_broker(
                user_id=user_id,
                user_input=user_input,
                assistant_response=response_text,
                conversation_id=conversation_id  # Use the conversation_id from frontend
            )
            
            # Store conversation_id in Redis for TTS
            await store_conversation_id_for_tts(
                redis_client=redis_client,
                user_id=user_id,
                execution_id=execution_id,
                conversation_id=conversation_id_used
            )
            
            print(f"💾 Conversation stored with ID: {conversation_id}")
        
        # 准备返回结果（排除内部字段）
        # 过滤掉所有以下划线开头的内部字段（如_redis_client）
        clean_state = {k: v for k, v in final_state.items() if not k.startswith('_')}
        
        result = {
            "success": True,
            "execution_id": execution_id,
            "user_id": user_id,
            "nodes_output": {
                "memory_retrieval_node": clean_state.get("memory_retrieval_node", {}),
                "judge_node": clean_state.get("judge_node", {}),
                "ego_node": clean_state.get("ego_node", {}),
                "task_subgraph": clean_state.get("task_subgraph", {})  # 添加task子图输出
            },
            "final_response": clean_state.get("ego_node", {}).get("response_text", ""),  # 最终响应文本
            "status": "completed"
        }
        
        return result
        
    except Exception as e:
        # 发布错误事件（使用双key）
        if redis_client:
            error_event = {
                "execution_id": execution_id,
                "user_id": user_id,
                "status": "error",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
            
            # 使用双key的channel
            await redis_client.publish(
                f"graph:{user_id}:{execution_id}:error",
                json.dumps(error_event)
            )
            
            # 记录错误状态（使用双key）
            error_state_key = f"graph:{user_id}:{execution_id}:error"
            await redis_client.set(
                error_state_key,
                json.dumps(error_event),
                ex=3600  # 1小时过期
            )
        
        return {
            "success": False,
            "execution_id": execution_id,
            "user_id": user_id,
            "error": str(e),
            "status": "failed"
        }
        
    finally:
        # 清理Redis连接
        if redis_client:
            await redis_client.close()


@celery_app.task(name='graph_worker.task_followup', bind=True)
def task_followup(self, conversation_id: str, task_id: str) -> Dict[str, Any]:
    """
    任务完成后的回流处理
    原来在 chat.followup 中，现在移到 graph_worker

    Args:
        conversation_id: 对话ID
        task_id: 任务ID

    Returns:
        处理结果
    """
    import logging
    logger = logging.getLogger(__name__)
    logger.warning(f"📮 [task_followup] STARTED - conversation_id={conversation_id}, task_id={task_id}, celery_task_id={self.request.id}")

    try:
        result = asyncio.run(_task_followup_async(conversation_id, task_id))
        logger.warning(f"✅ [task_followup] COMPLETED - task_id={task_id}, status={result.get('status')}")
        return result
    except Exception as e:
        logger.error(f"❌ [task_followup] FAILED - task_id={task_id}, error={e}", exc_info=True)
        raise


async def _task_followup_async(conversation_id: str, task_id: str) -> Dict[str, Any]:
    """
    异步执行任务回流
    复用原 chat.followup 的逻辑
    """
    import logging
    import uuid
    logger = logging.getLogger(__name__)

    logger.warning(f"🚀 [_task_followup_async] STARTED - conversation_id={conversation_id}, task_id={task_id}")

    redis_client = None

    try:
        # 连接 Redis
        if REDIS_PASSWORD:
            url = f"redis://:{REDIS_PASSWORD}@{REDIS_HOST}:{REDIS_PORT}/0"
        else:
            url = f"redis://{REDIS_HOST}:{REDIS_PORT}/0"
        redis_client = await redis.from_url(url, decode_responses=False)

        # 幂等性检查
        lock_key = f"followup_done:{task_id}"
        if not await redis_client.setnx(lock_key, 1):
            logger.info(f"[task_followup] already processed task_id={task_id}")
            return {"status": "already_processed", "task_id": task_id}
        await redis_client.expire(lock_key, 6 * 3600)

        # 读取任务票据
        ticket_raw = await redis_client.hget(f"active_tasks:{conversation_id}", task_id)
        if not ticket_raw:
            logger.warning(f"[task_followup] No ticket found for task_id={task_id}")
            return {"status": "no_ticket", "task_id": task_id}

        ticket = json.loads(ticket_raw)
        summary = ticket.get("result_summary") or ticket.get("error") or "(no result)"
        user_id = ticket.get("user_id")

        logger.info(f"[task_followup] Processing task_id={task_id}, user_id={user_id}, summary={summary[:50]}...")

        # 生成新的execution_id用于task_followup
        new_execution_id = str(uuid.uuid4())
        logger.warning(f"🆔 [task_followup] Creating new execution_id: {new_execution_id} (original: {conversation_id})")

        # 发布new_execution事件，通知客户端订阅新的execution_id
        new_exec_event = {
            "original_execution_id": conversation_id,
            "new_execution_id": new_execution_id,
            "task_id": task_id,
            "user_id": user_id,
            "reason": "task_followup",
            "timestamp": datetime.now().isoformat()
        }

        # 发布到原始execution的特殊channel
        await redis_client.publish(
            f"graph:{user_id}:{conversation_id}:new_execution",
            json.dumps(new_exec_event)
        )
        logger.info(f"📢 [task_followup] Published new_execution event for user {user_id}")

        # Debug: Check state being sent to execute_graph
        followup_state = {
            "user_id": user_id,
            "conversation_id": conversation_id,  # 传递原始 conversation_id，防止 task_dispatcher fallback
            "system_event": "task_done",
            "summary_so_far": summary,
            "force_response_only": True,
            "channels": ["task_followup"],
            "original_conversation_id": conversation_id,  # 保留原始ID供参考
        }
        print(f"📮 [task_followup] State keys being sent: {list(followup_state.keys())}")
        print(f"📮 [task_followup] conversation_id: {followup_state.get('conversation_id')}")
        print(f"📮 [task_followup] execution_id (new): {new_execution_id}")

        # 调用 execute_graph 回流结果，使用新的execution_id
        # 传递原始 conversation_id 确保 task_dispatcher 不会 fallback 到错误的 ID
        final_state = await execute_graph(  # 捕获返回值
            followup_state,
            redis_client=redis_client,
            execution_id=new_execution_id  # 使用新的execution_id
        )

        # ===========================
        # Task Response Update to Broker
        # ===========================
        try:
            # Extract response from the final state
            response = final_state.get("response", {})
            response_text = response.get("response_text", "")

            # Only send if we have a response
            if response_text:
                # Build tag metadata
                tag = {
                    "type": "task_followup",
                    "task_id": task_id,
                    "task_type": ticket.get("task_type", "unknown"),
                    "execution_id": new_execution_id,
                    "original_execution_id": conversation_id,
                    "timestamp": datetime.now().isoformat()
                }

                # Send task response to update original conversation
                update_success = await send_task_response_to_broker(
                    conversation_id=conversation_id,  # 使用原始 conversation_id
                    user_id=user_id,
                    task_response=response_text,
                    tag=tag
                )

                if update_success:
                    logger.info(f"✅ [task_followup] Task response updated in database for conversation {conversation_id}")
                else:
                    logger.warning(f"⚠️ [task_followup] Failed to update task response in database")

        except Exception as e:
            logger.error(f"❌ [task_followup] Error sending task response to broker: {e}")
            # 不要因为更新失败而中断整个流程

        # 清理已完成的票据
        await redis_client.hdel(f"active_tasks:{conversation_id}", task_id)
        await redis_client.zrem(f"taskline:{conversation_id}", task_id)

        # 删除幂等锁键
        await redis_client.delete(lock_key)

        logger.info(f"[task_followup] Successfully processed task_id={task_id}")

        return {
            "status": "completed",
            "task_id": task_id,
            "conversation_id": conversation_id,
            "summary": summary
        }

    except Exception as e:
        logger.error(f"[task_followup] Failed to process task_id={task_id}: {e}", exc_info=True)
        return {
            "status": "error",
            "task_id": task_id,
            "error": str(e)
        }

    finally:
        if redis_client:
            await redis_client.close()


@celery_app.task(name='graph_worker.health_check')
def health_check() -> Dict[str, str]:
    """
    健康检查任务

    Returns:
        健康状态
    """
    return {
        "status": "healthy",
        "worker": "graph_worker",
        "message": "Graph worker is running"
    }