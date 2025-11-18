"""
动态任务注册系统 - 基于装饰器模式
提供任务注册、发现、参数验证和执行功能
"""

from typing import Dict, Any, List, Optional, Callable, TypedDict
from functools import wraps
import inspect
import json
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class TaskParameter(TypedDict):
    """任务参数定义"""
    type: str                          # 参数类型: str, int, float, bool, list, dict
    required: bool                     # 是否必需
    default: Optional[Any]             # 默认值
    description: Optional[str]         # 参数描述
    min: Optional[float]               # 最小值(数字类型)
    max: Optional[float]               # 最大值(数字类型)
    choices: Optional[List[Any]]       # 可选值列表
    example: Optional[Any]             # 示例值


class TaskMetadata(TypedDict):
    """任务元数据"""
    name: str                          # 任务名称
    description: str                   # 任务描述
    category: Optional[str]            # 任务分类: weather, search, tool, etc.
    parameters: Dict[str, TaskParameter]  # 参数定义
    returns: Optional[Dict[str, Any]]  # 返回值描述
    examples: Optional[List[Dict]]     # 使用示例
    tags: Optional[List[str]]          # 标签
    version: Optional[str]             # 版本
    author: Optional[str]              # 作者
    created_at: str                    # 创建时间


class TaskRegistry:
    """任务注册表 - 管理所有可用任务"""
    
    def __init__(self, celery_app=None):
        self.celery_app = celery_app
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self._initialized = False
        
    def initialize(self, celery_app):
        """延迟初始化Celery应用"""
        self.celery_app = celery_app
        self._initialized = True
        logger.info(f"TaskRegistry initialized with {len(self.tasks)} tasks")
    
    def register(self, 
                 name: Optional[str] = None,
                 description: str = "",
                 category: str = "general",
                 parameters: Optional[Dict[str, TaskParameter]] = None,
                 returns: Optional[Dict] = None,
                 examples: Optional[List[Dict]] = None,
                 tags: Optional[List[str]] = None,
                 version: str = "1.0.0",
                 author: str = "system"):
        """
        任务装饰器 - 用于注册任务到系统
        
        使用示例:
        @registry.register(
            name="weather",
            description="查询城市天气",
            parameters={
                'city': {'type': 'str', 'required': True, 'description': '城市名称'}
            }
        )
        def weather_task(city: str):
            return get_weather(city)
        """
        def decorator(func: Callable):
            task_name = name or func.__name__
            
            # 自动提取参数信息(如果未提供)
            if parameters is None:
                extracted_params = self._extract_parameters(func)
            else:
                extracted_params = parameters
            
            # 创建任务元数据
            metadata: TaskMetadata = {
                'name': task_name,
                'description': description or func.__doc__ or "",
                'category': category,
                'parameters': extracted_params,
                'returns': returns,
                'examples': examples,
                'tags': tags or [],
                'version': version,
                'author': author,
                'created_at': datetime.now().isoformat()
            }
            
            # 如果有Celery应用，创建Celery任务
            celery_task = None
            if self.celery_app:
                # 包装函数以支持异步和同步
                if inspect.iscoroutinefunction(func):
                    # 异步函数包装
                    @self.celery_app.task(name=f"tasks.{task_name}", bind=True)
                    def celery_task_wrapper(self, *args, **kwargs):
                        import asyncio
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        try:
                            return loop.run_until_complete(func(*args, **kwargs))
                        finally:
                            loop.close()
                else:
                    # 同步函数直接注册
                    @self.celery_app.task(name=f"tasks.{task_name}", bind=True)
                    def celery_task_wrapper(self, *args, **kwargs):
                        return func(*args, **kwargs)
                
                celery_task = celery_task_wrapper
            
            # 注册到任务表
            self.tasks[task_name] = {
                'function': func,
                'celery_task': celery_task,
                'metadata': metadata,
                'celery_name': f"tasks.{task_name}" if celery_task else None
            }
            
            logger.info(f"Task registered: {task_name} ({category})")
            
            # 返回原函数(保持可直接调用)
            @wraps(func)
            def wrapper(*args, **kwargs):
                return func(*args, **kwargs)
            
            # 添加元数据属性
            wrapper.task_name = task_name
            wrapper.task_metadata = metadata
            wrapper.celery_task = celery_task
            
            return wrapper
        
        return decorator
    
    def _extract_parameters(self, func: Callable) -> Dict[str, TaskParameter]:
        """自动从函数签名提取参数信息"""
        sig = inspect.signature(func)
        params = {}
        
        for param_name, param in sig.parameters.items():
            # 跳过self, cls等特殊参数
            if param_name in ['self', 'cls']:
                continue
            
            # 提取类型信息
            param_type = 'Any'
            if param.annotation != inspect.Parameter.empty:
                if hasattr(param.annotation, '__name__'):
                    param_type = param.annotation.__name__
                else:
                    param_type = str(param.annotation)
            
            # 构建参数定义
            params[param_name] = {
                'type': param_type,
                'required': param.default == inspect.Parameter.empty,
                'default': None if param.default == inspect.Parameter.empty else param.default,
                'description': f"Parameter {param_name}",
                'min': None,
                'max': None,
                'choices': None,
                'example': None
            }
        
        return params
    
    def get_task(self, name: str) -> Optional[Dict[str, Any]]:
        """获取特定任务信息"""
        return self.tasks.get(name)
    
    def list_tasks(self) -> List[Dict[str, Any]]:
        """列出所有可用任务"""
        return [
            {
                'name': task_name,
                'description': task_info['metadata']['description'],
                'category': task_info['metadata']['category'],
                'parameters': task_info['metadata']['parameters'],
                'tags': task_info['metadata'].get('tags', [])
            }
            for task_name, task_info in self.tasks.items()
        ]
    
    def list_task_names(self) -> List[str]:
        """获取所有任务名称"""
        return list(self.tasks.keys())
    
    def get_tasks_by_category(self, category: str) -> List[Dict[str, Any]]:
        """按分类获取任务"""
        return [
            self.get_task_summary(name)
            for name, info in self.tasks.items()
            if info['metadata']['category'] == category
        ]
    
    def get_task_summary(self, name: str) -> Optional[Dict[str, Any]]:
        """获取任务摘要信息"""
        task = self.tasks.get(name)
        if not task:
            return None
        
        metadata = task['metadata']
        return {
            'name': metadata['name'],
            'description': metadata['description'],
            'category': metadata['category'],
            'parameters': metadata['parameters'],
            'celery_name': task.get('celery_name')
        }
    
    def get_task_schema(self, name: str) -> Optional[Dict[str, Any]]:
        """获取任务的JSON Schema(用于LLM调用)"""
        task = self.tasks.get(name)
        if not task:
            return None
        
        metadata = task['metadata']
        
        # 构建OpenAI Function Calling兼容的schema
        properties = {}
        required = []
        
        for param_name, param_info in metadata['parameters'].items():
            properties[param_name] = {
                'type': param_info['type'].lower(),
                'description': param_info.get('description', '')
            }
            
            if param_info.get('default') is not None:
                properties[param_name]['default'] = param_info['default']
            
            if param_info.get('choices'):
                properties[param_name]['enum'] = param_info['choices']
            
            if param_info.get('required', False):
                required.append(param_name)
        
        return {
            'type': 'function',
            'function': {
                'name': name,
                'description': metadata['description'],
                'parameters': {
                    'type': 'object',
                    'properties': properties,
                    'required': required
                }
            }
        }
    
    def get_all_schemas(self) -> List[Dict[str, Any]]:
        """获取所有任务的schema(用于批量提供给LLM)"""
        return [
            self.get_task_schema(name)
            for name in self.tasks.keys()
        ]
    
    def validate_parameters(self, task_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """验证并规范化任务参数"""
        task = self.tasks.get(task_name)
        if not task:
            raise ValueError(f"Task {task_name} not found")
        
        param_defs = task['metadata']['parameters']
        validated = {}
        
        for param_name, param_def in param_defs.items():
            # 检查必需参数
            if param_def['required'] and param_name not in parameters:
                if param_def.get('default') is not None:
                    validated[param_name] = param_def['default']
                else:
                    raise ValueError(f"Required parameter '{param_name}' not provided for task '{task_name}'")
            
            # 获取参数值
            if param_name in parameters:
                value = parameters[param_name]
                
                # 类型检查(简单版本)
                expected_type = param_def['type'].lower()
                if expected_type == 'str' and not isinstance(value, str):
                    value = str(value)
                elif expected_type == 'int' and not isinstance(value, int):
                    value = int(value)
                elif expected_type == 'float' and not isinstance(value, float):
                    value = float(value)
                elif expected_type == 'bool' and not isinstance(value, bool):
                    value = bool(value)
                
                # 范围检查
                if param_def.get('min') is not None and value < param_def['min']:
                    raise ValueError(f"Parameter '{param_name}' value {value} is below minimum {param_def['min']}")
                if param_def.get('max') is not None and value > param_def['max']:
                    raise ValueError(f"Parameter '{param_name}' value {value} is above maximum {param_def['max']}")
                
                # 选项检查
                if param_def.get('choices') and value not in param_def['choices']:
                    raise ValueError(f"Parameter '{param_name}' value {value} not in allowed choices: {param_def['choices']}")
                
                validated[param_name] = value
            elif param_def.get('default') is not None:
                validated[param_name] = param_def['default']
        
        return validated
    
    def execute_sync(self, task_name: str, **kwargs):
        """同步执行任务(直接调用函数)"""
        task = self.tasks.get(task_name)
        if not task:
            raise ValueError(f"Task {task_name} not found")
        
        # 验证参数
        validated_params = self.validate_parameters(task_name, kwargs)
        
        # 执行函数
        func = task['function']
        return func(**validated_params)
    
    def execute_async(self, task_name: str, **kwargs):
        """异步执行任务(通过Celery)"""
        task = self.tasks.get(task_name)
        if not task:
            raise ValueError(f"Task {task_name} not found")
        
        # 验证参数
        validated_params = self.validate_parameters(task_name, kwargs)
        
        # 如果有直接的celery_task引用，使用它
        if task.get('celery_task'):
            celery_task = task['celery_task']
            return celery_task.apply_async(kwargs=validated_params)
        
        # 否则，使用send_task发送到task_worker队列
        # 这对跨进程调用更可靠
        from celery import current_app
        celery_name = task.get('celery_name') or f"tasks.{task_name}"
        return current_app.send_task(
            celery_name,
            kwargs=validated_params,
            queue='tools'
        )
    
    def export_manifest(self) -> Dict[str, Any]:
        """导出任务清单(可保存为JSON)"""
        manifest = {
            'version': '1.0.0',
            'generated_at': datetime.now().isoformat(),
            'task_count': len(self.tasks),
            'tasks': {}
        }
        
        for task_name, task_info in self.tasks.items():
            manifest['tasks'][task_name] = task_info['metadata']
        
        return manifest


# 创建全局注册表实例
task_registry = TaskRegistry()