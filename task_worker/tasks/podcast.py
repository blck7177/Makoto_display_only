"""
Podcast Generation Task
使用 LangGraph workflow 生成 AI 播客
"""
from typing import List, Dict, Any
import os
import logging
from datetime import datetime
import sys

# Add parent directories to path
makoto_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if makoto_root not in sys.path:
    sys.path.insert(0, makoto_root)

from ..task_registry import task_registry

# Setup logger
logger = logging.getLogger(__name__)


@task_registry.register(
    name="generate_podcast",
    description="生成AI播客内容",
    category="content",
    parameters={
        'user_id': {
            'type': 'str',
            'required': True,
            'description': '用户ID'
        },
        'keywords': {
            'type': 'list',
            'required': True,
            'description': '播客主题关键词列表'
        }
    },
    returns={
        'type': 'dict',
        'description': '包含播客内容和音频的结果'
    }
)
def generate_podcast_task(user_id: str, keywords: List[str]) -> Dict[str, Any]:
    """
    生成播客的Celery任务
    
    Args:
        user_id: 用户ID
        keywords: 关键词列表
        
    Returns:
        包含播客内容和状态的字典
    """
    try:
        logger.info(f"[Podcast Task] Starting podcast generation for user {user_id}")
        logger.info(f"[Podcast Task] Keywords: {keywords}")
        
        # Use real podcast workflow
        from services.podcast_service.workflow.podcast_graph import run_podcast_workflow
        
        # Generate thread ID for this podcast session
        thread_id = f"podcast_{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        logger.info(f"[Podcast Task] Running podcast workflow with thread_id: {thread_id}")
        
        # Run the real podcast workflow
        result = run_podcast_workflow(
            user_id=user_id,
            keywords=keywords,
            thread_id=thread_id
        )
        
        # 只打印结果摘要，不打印完整的 result（避免打印大量 base64 数据）
        result_summary = {
            'status': result.get('status', 'unknown'),
            'has_audio': 'audio_complete' in result,
            'audio_size_kb': len(result.get('audio_complete', b'')) / 1024 if 'audio_complete' in result else 0,
            'search_results_count': len(result.get('search_results', [])),
            'execution_id': result.get('execution_id', 'unknown')
        }
        logger.info(f"[Podcast Task] Workflow returned result summary: {result_summary}")
        logger.info(f"[Podcast Task] Result status: {result.get('status', 'unknown')}")
        
        # Check if we got valid results
        if result and result.get('status') == 'completed':
            logger.info(f"[Podcast Task] Generated podcast with {len(result.get('search_results', []))} news items")
            
            return {
                "status": "success",
                "user_id": user_id,
                "keywords": keywords,
                "thread_id": thread_id,
                "search_results": result.get("search_results", []),
                "final_content": result.get("final_content", ""),
                "audio_segments": result.get("audio_segments", []),
                "audio_metadata": result.get("audio_metadata", {}),
                "timestamp": datetime.now().isoformat()
            }
        else:
            error_msg = result.get('error', 'Unknown error occurred')
            logger.error(f"[Podcast Task] Workflow failed: {error_msg}")
            
            return {
                "status": "error",
                "user_id": user_id,
                "keywords": keywords,
                "thread_id": thread_id,
                "error": error_msg,
                "timestamp": datetime.now().isoformat()
            }
            
    except ImportError as e:
        logger.error(f"[Podcast Task] Failed to import podcast service: {e}")
        return {
            "status": "error",
            "user_id": user_id,
            "keywords": keywords,
            "error": f"Podcast service not available: {str(e)}",
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"[Podcast Task] Unexpected error: {e}", exc_info=True)
        return {
            "status": "error",
            "user_id": user_id,
            "keywords": keywords,
            "error": f"Failed to generate podcast: {str(e)}",
            "timestamp": datetime.now().isoformat()
        }


# Optional: Add a simpler test task
@task_registry.register(
    name="test_podcast",
    description="测试播客服务连通性",
    category="test",
    parameters={
        'message': {
            'type': 'str',
            'required': False,
            'default': 'Hello from podcast service',
            'description': '测试消息'
        }
    }
)
def test_podcast_task(message: str = "Hello from podcast service") -> Dict[str, Any]:
    """
    简单的测试任务，验证podcast任务系统是否正常工作
    """
    logger.info(f"[Podcast Test] Received message: {message}")
    
    return {
        "status": "success",
        "message": message,
        "service": "podcast",
        "timestamp": datetime.now().isoformat()
    }