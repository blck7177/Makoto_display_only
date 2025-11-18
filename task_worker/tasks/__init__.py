"""Task worker tasks module"""
from ..task_registry import task_registry
from ..celery_app import task_celery_app

# 初始化registry
task_registry.initialize(task_celery_app)

# 导入任务模块（这会触发装饰器注册）
from .weather import weather
from .task_hub import task_hub_entry  # 导入task_hub任务
from .tts import tts  # 启用TTS任务
from .podcast import generate_podcast_task, test_podcast_task  # 导入podcast任务
from .web_search import web_search  # 导入web_search工具

__all__ = ['weather', 'task_hub_entry', 'tts', 'generate_podcast_task', 'test_podcast_task', 'web_search', 'task_registry']