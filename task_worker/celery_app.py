"""
Task Worker 的 Celery 应用配置
"""

from celery import Celery
import os

# Redis configuration
REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')
REDIS_PORT = os.getenv('REDIS_PORT', '6379')

# Celery app for task worker - 使用相同的 broker 但不同的队列
task_celery_app = Celery(
    'task_worker',
    broker=f'redis://{REDIS_HOST}:{REDIS_PORT}/0',  # 使用相同的 Redis DB
    backend=f'redis://{REDIS_HOST}:{REDIS_PORT}/1'
)

# 配置
task_celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    # 指定默认队列
    task_default_queue='task_worker',
    task_routes={
        # Hub 任务保留在 task_worker 队列
        'tasks.task_hub_entry': {'queue': 'task_worker'},
        # 工具任务统一路由到独立队列（如 tasks.weather 等）
        'tasks.*': {'queue': 'tools'},
        # 跟进任务现在路由到 graph_worker 队列（不再使用 chat 队列）
        'graph_worker.task_followup': {'queue': 'graph_worker'},
    }
)

# 自动发现任务
task_celery_app.autodiscover_tasks(['task_worker.tasks'])

# chat_followup 已移至 graph_worker.task_followup，不再需要此导入