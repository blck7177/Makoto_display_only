"""
Persona Addon Worker 的 Celery 应用配置
"""

from celery import Celery
import os

# Redis configuration
REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')
REDIS_PORT = os.getenv('REDIS_PORT', '6379')

# Celery app for persona addon worker
persona_celery_app = Celery(
    'persona_addon_worker',
    broker=f'redis://{REDIS_HOST}:{REDIS_PORT}/0',
    backend=f'redis://{REDIS_HOST}:{REDIS_PORT}/1'
)

# 配置
persona_celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    # 默认队列设置为 persona_addon
    task_default_queue='persona_addon',
    # 任务路由 - 所有任务都路由到 persona_addon 队列
    task_routes={
        'persona.*': {'queue': 'persona_addon'},
    },
    # 任务配置
    task_track_started=True,
    task_time_limit=120,  # 2分钟超时
    task_soft_time_limit=100,  # 软超时
    # Worker 配置
    worker_prefetch_multiplier=1,  # 一次只取一个任务
    worker_max_tasks_per_child=100,  # 每个子进程处理100个任务后重启
)

# 自动发现任务
persona_celery_app.autodiscover_tasks(['persona_addon_worker'])