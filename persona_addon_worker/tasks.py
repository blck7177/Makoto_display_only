"""
Persona Addon Worker - 统一任务定义
"""

from persona_addon_worker.celery_app import persona_celery_app
import asyncio
import logging

logger = logging.getLogger(__name__)


@persona_celery_app.task(name='persona.mental_state')
def mental_state_task(user_id: str, execution_id: str, session_id: str):
    """
    执行 Mental State 分析 - 从 Redis 拉取数据并分析心理状态

    Args:
        user_id: 用户ID
        execution_id: 执行ID
        session_id: 会话ID

    Returns:
        分析结果字典
    """
    from persona_addon_worker.analyzers.mental_state import MentalStateAnalyzer

    analyzer = MentalStateAnalyzer()

    # 在 Celery 任务中创建新的事件循环
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        result = loop.run_until_complete(
            analyzer.execute_analysis(user_id, execution_id, session_id)
        )
        # 确保所有待处理的任务完成
        pending = asyncio.all_tasks(loop)
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

        logger.info(f"✅ Mental state analysis completed for user={user_id}, execution={execution_id}")
        return result
    except Exception as e:
        logger.error(f"Failed to execute mental state analysis: {e}", exc_info=True)
        return {
            "success": False,
            "error": str(e)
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


@persona_celery_app.task(name='persona.superego')
def superego_task(session_id: str, execution_id: str, user_id: str):
    """
    执行 Superego 反思 - 从 Redis 拉取数据并执行反思

    Args:
        session_id: 会话ID
        execution_id: 执行ID
        user_id: 用户ID

    Returns:
        反思结果字典
    """
    from persona_addon_worker.analyzers.superego import SuperegoReflector

    reflector = SuperegoReflector()

    # 在 Celery 任务中创建新的事件循环
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        result = loop.run_until_complete(
            reflector.execute_reflection(session_id, execution_id, user_id)
        )
        # 确保所有待处理的任务完成
        pending = asyncio.all_tasks(loop)
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

        logger.info(f"✅ Superego reflection completed for user={user_id}, execution={execution_id}")
        return result
    except Exception as e:
        logger.error(f"Failed to execute superego reflection: {e}", exc_info=True)
        return {
            "success": False,
            "error": str(e)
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


@persona_celery_app.task(name='persona.context_trim')
def context_trim_task(session_id: str, execution_id: str, user_id: str):
    """
    执行上下文压缩 - 从 Redis 拉取数据并执行对话摘要

    Args:
        session_id: 会话ID
        execution_id: 执行ID
        user_id: 用户ID

    Returns:
        压缩结果字典
    """
    from persona_addon_worker.analyzers.context_trim import ContextTrimAnalyzer

    analyzer = ContextTrimAnalyzer()

    # 在 Celery 任务中创建新的事件循环
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        result = loop.run_until_complete(
            analyzer.execute_context_trim(user_id, execution_id, session_id)
        )
        # 确保所有待处理的任务完成
        pending = asyncio.all_tasks(loop)
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

        logger.info(f"✅ Context trim completed for user={user_id}, execution={execution_id}")
        return result
    except Exception as e:
        logger.error(f"Failed to execute context trim: {e}", exc_info=True)
        return {
            "success": False,
            "error": str(e)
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


@persona_celery_app.task(name='persona.display_tags')
def display_tags_task(user_id: str, execution_id: str, session_id: str):
    """Compute emotion display tags for current dialogue."""
    from persona_addon_worker.analyzers.display_tags import EmotionTagAnalyzer

    analyzer = EmotionTagAnalyzer()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        result = loop.run_until_complete(
            analyzer.execute_emotion_tags(user_id, execution_id, session_id)
        )
        # flush pending tasks
        pending = asyncio.all_tasks(loop)
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        logger.info(f"✅ Display tags generated for {user_id}:{execution_id}")
        return result
    except Exception as e:
        logger.error(f"Display tag generation failed: {e}", exc_info=True)
        return {"success": False, "error": str(e)}
    finally:
        try:
            loop.run_until_complete(asyncio.sleep(0.1))
        except:
            pass
        try:
            loop.close()
        except:
            pass


# 健康检查任务
@persona_celery_app.task(name='persona.health_check')
def health_check():
    """
    健康检查任务

    Returns:
        健康状态字典
    """
    return {
        "status": "healthy",
        "worker": "persona_addon_worker",
        "message": "Persona addon worker is running",
        "services": ["mental_state", "superego", "context_trim", "display_tags"]
    }