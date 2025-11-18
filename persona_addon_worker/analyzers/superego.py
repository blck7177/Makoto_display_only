"""
Superego Reflector - 对话反思和质量控制
执行对话和任务反思
"""

import asyncio
import json
import re
import time
from typing import Optional, Dict, Any
from redis import asyncio as aioredis
from jinja2 import Environment, FileSystemLoader
import os
import logging

# 设置日志
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger("makoto.persona.superego")

# Redis configuration from environment
REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')
REDIS_PORT = os.getenv('REDIS_PORT', '6379')


async def get_redis_client():
    """获取 Redis 客户端 - 每次创建新的客户端避免事件循环问题"""
    redis_url = f'redis://{REDIS_HOST}:{REDIS_PORT}'
    logger.info(f"Creating new Redis client at: {redis_url}")
    return await aioredis.from_url(redis_url, decode_responses=True)

# 模板环境 - 修正路径，templates 在项目根目录
template_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "templates")
template_env = Environment(loader=FileSystemLoader(template_dir))

# 正则表达式用于解析输出
RE_DIALOG = re.compile(r"SUMMARY:\s*(.*)")
RE_DIRECTIVE = re.compile(r"DIRECTIVE:\s*(.*)", re.I)
RE_PLAN = re.compile(r"PLAN:\s*(.*)")


class SuperegoReflector:
    """Superego 反思执行器"""
    
    def __init__(self):
        self.redis = None
        self.performance_data = {}  # 收集所有LLM调用的性能数据
        self.execution_id = None  # 初始化 execution_id
        self.user_id = None  # 初始化 user_id
        
    async def initialize(self):
        """初始化连接"""
        self.redis = await get_redis_client()
    
    async def get_state_from_redis(self, session_id: str, execution_id: str, user_id: str = None) -> Dict[str, Any]:
        """从 Redis 获取当前状态"""
        # v5 使用的 key 格式是 graph:{user_id}:{execution_id}
        # 如果没有提供 user_id，尝试从 session_id 中提取
        if not user_id:
            user_id = session_id.split("_")[0] if "_" in session_id else session_id
        
        # 获取图状态
        state_key = f"graph:{user_id}:{execution_id}"
        logger.info(f"🔍 Attempting to read state from key: {state_key}")
        
        state_data = await self.redis.get(state_key)
        
        if state_data:
            state = json.loads(state_data)
            logger.info(f"✅ Found state with {len(state)} keys")
            return state
        else:
            logger.warning(f"⚠️ No state found for key: {state_key}")
            return {}
    
    async def reflect_dialog(self, state: Dict[str, Any], execution_id: str = None, user_id: str = None) -> tuple[Optional[str], Optional[str]]:
        """
        执行对话反思（DialogCritic）
        返回: (advice, directive)
        """
        try:
            # 从状态中提取所需数据
            # v5 中可能使用不同的字段名，尝试多种可能
            chat_history = state.get("chat_history", "")
            
            # 如果 chat_history 为空，尝试从 memory 节点的输出构建
            if not chat_history:
                memory_node = state.get("memory_retrieval_node", {})
                conversations = memory_node.get("memory", {}).get("conversations", [])
                if conversations:
                    # 构建简单的对话历史
                    history_lines = []
                    for conv in conversations[:5]:  # 最近5条
                        history_lines.append(f"用户: {conv.get('user_input', '')}")
                        history_lines.append(f"真琴: {conv.get('response', '')}")
                    chat_history = "\n".join(history_lines)
            
            # 添加当前对话
            if state.get("user_input"):
                chat_history += f"\n用户: {state['user_input']}"
            
            # 如果有 ego 节点的响应，也加入
            ego_node = state.get("ego_node", {})
            if ego_node.get("response_text"):
                chat_history += f"\n真琴: {ego_node['response_text']}"
            
            recent_thoughts = state.get("recent_thoughts", "")
            
            # 尝试从 ego 节点获取思考
            if not recent_thoughts and ego_node.get("ego_thought"):
                recent_thoughts = ego_node["ego_thought"]
            
            retrieved_memories = state.get("retrieved_memories", "")
            task_summary = state.get("task_results", {})
            
            # 如果有任务结果，获取最新的摘要
            if task_summary and isinstance(task_summary, dict):
                last_key = list(task_summary.keys())[-1] if task_summary else None
                if last_key:
                    task_summary = task_summary[last_key].get("summary", "")
            else:
                task_summary = ""
            
            # 渲染对话反思模板
            try:
                dialog_template = template_env.get_template("superego_dialog_v2.j2")
                dialog_prompt = dialog_template.render(
                    recent_dialogue=chat_history,
                    recent_thoughts=recent_thoughts,
                    retrieved_memories=retrieved_memories,
                    tool_summary=task_summary,
                    user_nick=state.get("user_nickname", "用户"),
                    user_profile=state.get("user_profile", "")
                )
            except Exception as e:
                logger.error(f"模板渲染失败，使用简化版本: {e}")
                # 使用简化的提示
                dialog_prompt = f"""
                分析以下对话，给出简短的建议。
                
                最近对话:
                {chat_history[-500:] if chat_history else "(无)"}
                
                请用JSON格式返回:
                {{
                  "advice": "建议内容",
                  "directive": "none"
                }}
                """
            
            # 调用 LLM
            from utils.llm_client import send_llm_request_async
            from utils.llm_config import get_llm_config
            from datetime import datetime
            
            # 记录开始时间
            start_time = time.time()
            
            # 使用新的配置系统
            llm_config = get_llm_config("superego")
            llm_model = llm_config["model"]
            llm_provider = llm_config["provider"]
            api_key = llm_config["api_key"]
            
            if not api_key:
                logger.error(f"API key not set for provider {llm_provider}")
                return None, None
            
            # 准备 payload
            llm_payload = {
                "messages": [{"role": "user", "content": dialog_prompt}],
                "model": llm_model,
                "temperature": 0.3,
                "max_tokens": 400
            }

            # 添加 Qwen 特定参数
            if llm_provider == "qwen":
                llm_payload["thinking"] = False  # for faster response like judge_node

            # 非流式调用 LLM
            response = await send_llm_request_async(
                payload=llm_payload,
                provider=llm_provider,
                api_key=api_key,
                stream=False,
                task_id=execution_id or self.execution_id,  # 使用传入的或实例的 execution_id
                user_id=user_id or self.user_id,            # 使用传入的或实例的 user_id
                request_type="worker-superego_dialog"  # 标准化 request_type (对话反思)
            )
            
            # 获取响应内容
            full_response = response.content
            
            # 计算延迟
            latency = time.time() - start_time
            
            # 保存性能数据
            performance_record = {
                "model": llm_model,
                "provider": llm_provider,
                "latency": latency,
                "tokens": {
                    "prompt": response.usage.get("input_tokens", 0),
                    "completion": response.usage.get("output_tokens", 0),
                    "total": response.usage.get("total_tokens", 0)
                },
                "timestamp": datetime.now().isoformat()
            }
            
            # 记录prompt（如果启用）
            if os.getenv("RECORD_LLM_PROMPTS", "false").lower() == "true":
                performance_record["prompt"] = llm_payload
            
            self.performance_data["dialog_reflection"] = performance_record
            
            # 解析响应
            advice = None
            directive = None
            
            # 清理响应（去除代码块标记）
            if full_response.startswith("```"):
                parts = full_response.strip().split("```")
                if len(parts) >= 3:
                    full_response = parts[2] if parts[1].strip().lower() == "json" else parts[1]
                else:
                    full_response = full_response.replace("`", "").strip()
            
            # 尝试 JSON 解析
            try:
                result = json.loads(full_response.strip())
                if isinstance(result, dict):
                    advice = result.get("advice", "").strip()
                    directive = result.get("directive", "").strip().lower()
            except json.JSONDecodeError:
                # 回退到正则匹配
                match = RE_DIALOG.search(full_response)
                if match:
                    advice = match.group(1).strip()
                else:
                    advice = full_response.split("\n")[0].strip()
                
                match_dir = RE_DIRECTIVE.search(full_response)
                if match_dir:
                    directive = match_dir.group(1).strip().lower()
            
            logger.info(f"Dialog reflection: advice={advice[:50]}..., directive={directive}")
            return advice, directive
            
        except Exception as e:
            logger.error(f"Dialog reflection failed: {e}")
            return None, None
    
    async def reflect_task(self, state: Dict[str, Any], execution_id: str = None, user_id: str = None) -> Optional[str]:
        """
        执行任务反思（TaskCritic）
        返回: task_hint
        """
        try:
            task_results = state.get("task_results", {})
            if not task_results:
                return None
            
            # 获取最新的任务结果
            last_key = list(task_results.keys())[-1] if task_results else None
            if not last_key:
                return None
            
            task_summary = task_results[last_key].get("summary", "")
            if not task_summary:
                return None
            
            # 渲染任务反思模板
            try:
                task_template = template_env.get_template("superego_task.j2")
                task_prompt = task_template.render(
                    tool_summary=task_summary,
                    recent_dialogue=state.get("chat_history", ""),
                    long_memories=""
                )
            except Exception:
                # 使用简化提示
                task_prompt = f"""
                任务执行结果: {task_summary}
                
                请给出下一步行动建议，以 "PLAN: " 开头，例如:
                PLAN: 继续完善功能并进行测试
                """
            
            # 调用 LLM
            from utils.llm_client import send_llm_request_async
            from utils.llm_config import get_llm_config
            from datetime import datetime
            
            # 记录开始时间
            start_time = time.time()
            
            # 使用新的配置系统
            llm_config = get_llm_config("superego")
            llm_model = llm_config["model"]
            llm_provider = llm_config["provider"]
            api_key = llm_config["api_key"]
            
            if not api_key:
                logger.error(f"API key not set for provider {llm_provider} in task reflection")
                return None
            
            # 准备 payload
            llm_payload = {
                "messages": [{"role": "user", "content": task_prompt}],
                "model": llm_model,
                "temperature": 0.2,
                "max_tokens": 120
            }
            
            # 添加 Qwen 特定参数
            if llm_provider == "qwen":
                llm_payload["thinking"] = False  # for faster response like judge_node
            
            # 非流式调用 LLM
            response = await send_llm_request_async(
                payload=llm_payload,
                provider=llm_provider,
                api_key=api_key,
                stream=False,
                task_id=execution_id or self.execution_id,  # 使用传入的或实例的 execution_id
                user_id=user_id or self.user_id,            # 使用传入的或实例的 user_id
                request_type="worker-superego_task"    # 标准化 request_type (任务反思)
            )
            
            # 获取响应内容
            full_response = response.content
            
            # 计算延迟
            latency = time.time() - start_time
            
            # 保存性能数据
            performance_record = {
                "model": llm_model,
                "provider": llm_provider,
                "latency": latency,
                "tokens": {
                    "prompt": response.usage.get("input_tokens", 0),
                    "completion": response.usage.get("output_tokens", 0),
                    "total": response.usage.get("total_tokens", 0)
                },
                "timestamp": datetime.now().isoformat()
            }
            
            # 记录prompt（如果启用）
            if os.getenv("RECORD_LLM_PROMPTS", "false").lower() == "true":
                performance_record["prompt"] = llm_payload
            
            self.performance_data["task_reflection"] = performance_record
            
            # 解析响应
            match = RE_PLAN.search(full_response)
            task_hint = match.group(1).strip() if match else full_response.split("\n")[0].strip()
            
            logger.info(f"Task reflection: hint={task_hint[:50]}...")
            return task_hint
            
        except Exception as e:
            logger.error(f"Task reflection failed: {e}")
            return None
    
    async def save_reflection_results(
        self,
        session_id: str,
        execution_id: str,
        user_id: str,
        dialog_advice: Optional[str],
        task_hint: Optional[str],
        directive: Optional[str]
    ):
        """保存反思结果到 Redis"""
        try:
            # v5 使用的 key 格式
            state_key = f"graph:{user_id}:{execution_id}"
            logger.info(f"📝 Attempting to save superego to key: {state_key}")
            
            state_data = await self.redis.get(state_key)
            logger.info(f"📖 Retrieved existing state: {True if state_data else False}")
            
            if state_data:
                state = json.loads(state_data)
                logger.info(f"📊 Current state has {len(state)} keys")
            else:
                state = {}
                logger.warning(f"⚠️ No existing state found for {state_key}, creating new")
            
            # 创建 superego 嵌套对象
            superego_data = {
                "dialog_advice": dialog_advice or "",
                "task_hint": task_hint or "",
                "directive": directive or "",
                "performance": self.performance_data  # 添加性能数据
            }
            logger.info(f"🧠 Superego data: advice={bool(dialog_advice)}, hint={bool(task_hint)}, directive={directive}")
            logger.info(f"📊 Performance data collected: {list(self.performance_data.keys())}")
            
            # 更新状态中的 superego 字段
            state["superego"] = superego_data
            
            # 保存回 Redis (只更新这一个地方，保持与 graph_worker 一致的 TTL)
            result = await self.redis.set(state_key, json.dumps(state), ex=3600)  # 保持1小时TTL
            logger.info(f"💾 Redis SET result: {result}")
            
            # 验证写入
            verify_data = await self.redis.get(state_key)
            if verify_data:
                verify_state = json.loads(verify_data)
                ttl = await self.redis.ttl(state_key)
                if "superego" in verify_state:
                    logger.info(f"✅ Verified: Superego field successfully written to Redis (TTL: {ttl}s)")
                else:
                    logger.error(f"❌ Verification failed: Superego field not found after write")
            else:
                logger.error(f"❌ Verification failed: Key {state_key} not found after write")
            
            logger.info(f"Superego reflection results saved for user={user_id}, execution={execution_id}")
            
        except Exception as e:
            logger.error(f"Failed to save reflection results: {e}", exc_info=True)
    
    async def execute_reflection(self, session_id: str, execution_id: str, user_id: str):
        """执行完整的反思流程"""
        try:
            # 存储执行ID和用户ID，供LLM调用使用
            self.execution_id = execution_id
            self.user_id = user_id

            # 初始化
            await self.initialize()
            
            # 获取状态
            state = await self.get_state_from_redis(session_id, execution_id, user_id)
            if not state:
                logger.warning(f"No state found for user={user_id}, execution={execution_id}")
                return {
                    "success": False,
                    "error": "No state found"
                }
            
            # 添加用户信息
            state["user_id"] = user_id
            state["session_id"] = session_id
            
            # 执行对话反思
            dialog_advice, directive = await self.reflect_dialog(state, self.execution_id, self.user_id)
            
            # 执行任务反思（如果有任务结果）
            task_hint = None
            if state.get("task_results"):
                task_hint = await self.reflect_task(state, self.execution_id, self.user_id)
            
            # 保存结果
            await self.save_reflection_results(
                session_id,
                execution_id,
                user_id,
                dialog_advice,
                task_hint,
                directive
            )
            
            # 确保 Redis 连接正确关闭
            if self.redis:
                await self.redis.close()
                await asyncio.sleep(0.1)  # 给一点时间让操作完成
            
            # 返回结果
            return {
                "dialog_advice": dialog_advice,
                "task_hint": task_hint,
                "directive": directive,
                "success": True
            }
            
        except Exception as e:
            logger.error(f"Reflection execution failed: {e}")
            # 尝试关闭 Redis 连接
            if self.redis:
                try:
                    await self.redis.close()
                except:
                    pass
            return {
                "success": False,
                "error": str(e)
            }


