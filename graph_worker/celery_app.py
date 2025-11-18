"""
Celery应用入口
用于启动Celery Worker
"""

from graph_worker.tasks import celery_app

if __name__ == '__main__':
    celery_app.start()