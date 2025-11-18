"""
Mental State Analyzer - 心理状态分析和更新
分析 ego_thought 对心理状态的影响
"""

import asyncio
import json
import time
from typing import Optional, Dict, Any, List
from redis import asyncio as aioredis
import os
import logging
from datetime import datetime
from enum import Enum

# 设置日志
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger("makoto.persona.mental_state")

# Redis configuration from environment
REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')
REDIS_PORT = os.getenv('REDIS_PORT', '6379')


# 导入 llm_client 和 config
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from utils.llm_client import send_llm_request_async, StreamingChunk
from utils.llm_config import get_llm_config


class CoreThoughtType(str, Enum):
    """核心思考类型"""
    FOLLOWUP = "followup"          # 核心思考
    TOOL_REACTION = "tool_reaction"  # 工具调用后反思
    CONCLUSION = "conclusion"       # 总结性思考


class MentalStateVector:
    """心理状态向量"""
    def __init__(self, data: Dict[str, float] = None):
        if data:
            self.stress_level = data.get('stress_level', 0.5)
            self.energy_level = data.get('energy_level', 0.7)
            self.curiosity_level = data.get('curiosity_level', 0.6)
            self.focus_capacity = data.get('focus_capacity', 0.7)
            self.mood_stability = data.get('mood_stability', 0.6)
            self.social_energy = data.get('social_energy', 0.6)
            self.last_updated = data.get('last_updated', time.time())
        else:
            # 默认值
            self.stress_level = 0.5
            self.energy_level = 0.7
            self.curiosity_level = 0.6
            self.focus_capacity = 0.7
            self.mood_stability = 0.6
            self.social_energy = 0.6
            self.last_updated = time.time()
    
    def to_dict(self) -> Dict[str, float]:
        return {
            'stress_level': self.stress_level,
            'energy_level': self.energy_level,
            'curiosity_level': self.curiosity_level,
            'focus_capacity': self.focus_capacity,
            'mood_stability': self.mood_stability,
            'social_energy': self.social_energy,
            'last_updated': self.last_updated
        }


async def get_redis_client():
    """获取 Redis 客户端 - 每次创建新的客户端避免事件循环问题"""
    redis_url = f'redis://{REDIS_HOST}:{REDIS_PORT}'
    logger.info(f"Creating new Redis client at: {redis_url}")
    return await aioredis.from_url(redis_url, decode_responses=True)


class MentalStateAnalyzer:
    """Mental State 分析执行器"""
    
    def __init__(self):
        self.redis = None
        self.performance_data = {}  # 收集所有LLM调用的性能数据
        self.execution_id = None  # 初始化 execution_id
        self.user_id = None  # 初始化 user_id
        
    async def initialize(self):
        """初始化连接"""
        self.redis = await get_redis_client()
    
    async def get_state_from_redis(self, user_id: str, execution_id: str) -> Dict[str, Any]:
        """从 Redis 获取当前状态"""
        # v5 使用的 key 格式
        state_key = f"graph:{user_id}:{execution_id}"
        logger.info(f"🔍 Reading state from key: {state_key}")
        
        state_data = await self.redis.get(state_key)
        
        if state_data:
            state = json.loads(state_data)
            logger.info(f"✅ Found state with {len(state)} keys")
            return state
        else:
            logger.warning(f"⚠️ No state found for key: {state_key}")
            return {}
    
    async def get_current_mental_state_from_graph(self, state: Dict[str, Any]) -> MentalStateVector:
        """从当前 graph state 获取初始心理状态（由 graph.py 预加载）"""
        try:
            # graph.py 已经把上一次的 mental_state 放在 mental_state_from_previous 字段
            if "mental_state_from_previous" in state:
                mental_data = state["mental_state_from_previous"]
                if isinstance(mental_data, dict):
                    # 如果是完整的 mental_state 对象（包含 current_state）
                    if "current_state" in mental_data:
                        logger.info(f"📊 Loaded mental state from mental_state_from_previous (with current_state)")
                        return MentalStateVector(mental_data["current_state"])
                    # 如果直接就是状态值
                    else:
                        logger.info(f"📊 Loaded mental state from mental_state_from_previous (direct values)")
                        return MentalStateVector(mental_data)
            
            # 如果 graph.py 直接放在 mental_state 字段（兼容旧版本）
            if "mental_state" in state:
                mental_data = state["mental_state"]
                if isinstance(mental_data, dict):
                    logger.info(f"📊 Loaded mental state from mental_state field")
                    return MentalStateVector(mental_data)
            
            logger.info(f"📊 No previous mental state in graph state, using defaults")
            return MentalStateVector()
            
        except Exception as e:
            logger.error(f"Error loading mental state from graph: {e}")
            return MentalStateVector()
    
    async def analyze_thought_impact(
        self,
        current_state: MentalStateVector,
        user_input: str,
        ego_thought: str,
        thought_type: CoreThoughtType,
        tool_impacts: Optional[List[Dict[str, Any]]] = None,
        execution_id: str = None,
        user_id: str = None
    ) -> MentalStateVector:
        """分析思考对心理状态的影响"""
        
        # 构建分析提示
        if thought_type == CoreThoughtType.FOLLOWUP:
            prompt = self._build_followup_prompt(current_state, user_input, ego_thought)
        elif thought_type == CoreThoughtType.TOOL_REACTION:
            prompt = self._build_tool_reaction_prompt(current_state, user_input, ego_thought, tool_impacts or [])
        else:
            prompt = self._build_conclusion_prompt(current_state, user_input, ego_thought)
        
        try:
            # 记录开始时间
            start_time = time.time()
            
            # 使用新的配置系统
            llm_config = get_llm_config("mental_state")
            llm_model = llm_config["model"]
            llm_provider = llm_config["provider"]
            api_key = llm_config["api_key"]
            
            # 准备 LLM 调用参数
            llm_payload = {
                "messages": [{"role": "user", "content": prompt}],
                "model": llm_model,
                "temperature": 0.3,
                "max_tokens": 50
            }
            
            # 添加 Qwen 特定参数
            if llm_provider == "qwen":
                llm_payload["thinking"] = False  # for faster response like judge_node
            
            if not api_key:
                logger.warning(f"API key not set for provider {llm_provider}, using rule-based update")
                output = self._rule_based_update(current_state, thought_type)
                
                # 记录性能数据
                self.performance_data[f"analyze_{thought_type}"] = {
                    "model": "rule_based",
                    "provider": "local",
                    "latency": time.time() - start_time,
                    "timestamp": datetime.now().isoformat()
                }
            else:
                # 使用 v5 的 llm_client 进行非流式调用
                response = await send_llm_request_async(
                    payload=llm_payload,
                    provider=llm_provider,
                    api_key=api_key,
                    stream=False,
                    task_id=execution_id or self.execution_id,  # 使用传入的或实例的 execution_id
                    user_id=user_id or self.user_id,            # 使用传入的或实例的 user_id
                    request_type="worker-mental_state"  # 标准化 request_type
                )
                
                output = response.content.strip()
                logger.info(f"🤖 LLM raw output for mental state: {output}")
                
                # 记录性能数据
                latency = time.time() - start_time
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
                
                self.performance_data[f"analyze_{thought_type}"] = performance_record
            
            # 解析输出并更新状态
            new_state = self._parse_mental_state_output(output, current_state)
            logger.info(f"✅ Mental state analyzed:")
            logger.info(f"   - stress: {current_state.stress_level:.2f} -> {new_state.stress_level:.2f} (Δ{new_state.stress_level - current_state.stress_level:+.2f})")
            logger.info(f"   - energy: {current_state.energy_level:.2f} -> {new_state.energy_level:.2f} (Δ{new_state.energy_level - current_state.energy_level:+.2f})")
            logger.info(f"   - curiosity: {current_state.curiosity_level:.2f} -> {new_state.curiosity_level:.2f} (Δ{new_state.curiosity_level - current_state.curiosity_level:+.2f})")
            logger.info(f"   - focus: {current_state.focus_capacity:.2f} -> {new_state.focus_capacity:.2f} (Δ{new_state.focus_capacity - current_state.focus_capacity:+.2f})")
            logger.info(f"   - mood: {current_state.mood_stability:.2f} -> {new_state.mood_stability:.2f} (Δ{new_state.mood_stability - current_state.mood_stability:+.2f})")
            logger.info(f"   - social: {current_state.social_energy:.2f} -> {new_state.social_energy:.2f} (Δ{new_state.social_energy - current_state.social_energy:+.2f})")
            
            return new_state
            
        except Exception as e:
            logger.error(f"Mental state analysis failed: {e}")
            return current_state
    
    def _build_followup_prompt(self, current_state: MentalStateVector, user_input: str, ego_thought: str) -> str:
        """构建核心思考分析提示"""
        logger.info(f"📝 Building prompt with user_input: {user_input[:50]}..., ego_thought: {ego_thought[:50]}...")
        return f"""分析真琴在综合思考过程中的心理状态变化。

用户输入: {user_input}
真琴的核心思考: {ego_thought}

当前心理状态:
- 压力水平: {current_state.stress_level:.2f}
- 精力水平: {current_state.energy_level:.2f}
- 好奇心: {current_state.curiosity_level:.2f}
- 专注力: {current_state.focus_capacity:.2f}
- 情绪稳定性: {current_state.mood_stability:.2f}
- 社交能量: {current_state.social_energy:.2f}

分析要点:
1. 核心思考的复杂度对认知负荷的影响
2. 整合信息过程中的满足感或困惑感
3. 解决问题时的自信心变化
4. 深度思考对专注力和能量的消耗

请输出6个数值（0-1），用逗号分隔：
stress_level,energy_level,curiosity_level,focus_capacity,mood_stability,social_energy"""
    
    def _build_tool_reaction_prompt(self, current_state: MentalStateVector, user_input: str, 
                                   reaction_thought: str, tool_impacts: List[Dict[str, Any]]) -> str:
        """构建工具反思分析提示"""
        # 构建工具影响摘要
        tool_summary = ""
        for impact in tool_impacts:
            status = "成功" if impact.get('success', True) else "失败"
            tool_summary += f"- {impact.get('tool_name', 'unknown')}: {status}\n"
            if 'result_summary' in impact:
                tool_summary += f"  结果: {impact['result_summary'][:100]}...\n"
        
        return f"""分析真琴在工具调用后反思的心理状态变化。

用户输入: {user_input}
真琴的工具反思: {reaction_thought}

工具调用情况:
{tool_summary}

当前心理状态:
- 压力水平: {current_state.stress_level:.2f}
- 精力水平: {current_state.energy_level:.2f}
- 好奇心: {current_state.curiosity_level:.2f}
- 专注力: {current_state.focus_capacity:.2f}
- 情绪稳定性: {current_state.mood_stability:.2f}
- 社交能量: {current_state.social_energy:.2f}

分析要点:
1. 工具成功/失败对自信心和情绪稳定性的影响
2. 获得新信息后的满足感和好奇心变化
3. 工具使用过程对专注力的影响
4. 解决问题进展对整体心理状态的影响

请输出6个数值（0-1），用逗号分隔：
stress_level,energy_level,curiosity_level,focus_capacity,mood_stability,social_energy"""
    
    def _build_conclusion_prompt(self, current_state: MentalStateVector, user_input: str, conclusion_thought: str) -> str:
        """构建总结思考分析提示"""
        return f"""分析真琴在总结思考时的心理状态变化。

用户输入: {user_input}
真琴的总结思考: {conclusion_thought}

当前心理状态:
- 压力水平: {current_state.stress_level:.2f}
- 精力水平: {current_state.energy_level:.2f}
- 好奇心: {current_state.curiosity_level:.2f}
- 专注力: {current_state.focus_capacity:.2f}
- 情绪稳定性: {current_state.mood_stability:.2f}
- 社交能量: {current_state.social_energy:.2f}

分析要点:
1. 完成任务后的成就感对情绪的影响
2. 总结过程对认知清晰度的影响
3. 对话结束时的社交能量变化
4. 整体满意度对心理状态的影响

请输出6个数值（0-1），用逗号分隔：
stress_level,energy_level,curiosity_level,focus_capacity,mood_stability,social_energy"""
    
    def _parse_mental_state_output(self, output: str, current_state: MentalStateVector) -> MentalStateVector:
        """解析LLM输出，更新心理状态"""
        try:
            # 尝试解析逗号分隔的数值
            values = [float(v.strip()) for v in output.split(',')]
            logger.info(f"📊 Parsed values from LLM: {values}")
            
            if len(values) >= 6:
                new_state = MentalStateVector()
                new_state.stress_level = max(0, min(1, values[0]))
                new_state.energy_level = max(0, min(1, values[1]))
                new_state.curiosity_level = max(0, min(1, values[2]))
                new_state.focus_capacity = max(0, min(1, values[3]))
                new_state.mood_stability = max(0, min(1, values[4]))
                new_state.social_energy = max(0, min(1, values[5]))
                new_state.last_updated = time.time()
                logger.info(f"✅ Created new mental state: stress={new_state.stress_level:.2f}, energy={new_state.energy_level:.2f}, curiosity={new_state.curiosity_level:.2f}")
                return new_state
            else:
                logger.warning(f"⚠️ Not enough values parsed: expected 6, got {len(values)}")
        except Exception as e:
            logger.error(f"Failed to parse mental state output: {e}, output was: {output}")
        
        # 如果解析失败，返回当前状态
        logger.warning(f"⚠️ Returning current state due to parse failure")
        return current_state
    
    def _rule_based_update(self, current_state: MentalStateVector, thought_type: CoreThoughtType) -> str:
        """基于规则的心理状态更新（备用方案）"""
        # 简单的规则更新
        if thought_type == CoreThoughtType.FOLLOWUP:
            # 思考会消耗能量，增加专注
            stress = min(1, current_state.stress_level + 0.05)
            energy = max(0, current_state.energy_level - 0.1)
            curiosity = current_state.curiosity_level
            focus = min(1, current_state.focus_capacity + 0.1)
            mood = current_state.mood_stability
            social = current_state.social_energy
        elif thought_type == CoreThoughtType.TOOL_REACTION:
            # 工具使用可能增加压力但也增加好奇心
            stress = min(1, current_state.stress_level + 0.1)
            energy = max(0, current_state.energy_level - 0.05)
            curiosity = min(1, current_state.curiosity_level + 0.1)
            focus = current_state.focus_capacity
            mood = max(0, current_state.mood_stability - 0.05)
            social = current_state.social_energy
        else:  # CONCLUSION
            # 总结会恢复一些能量，降低压力
            stress = max(0, current_state.stress_level - 0.1)
            energy = min(1, current_state.energy_level + 0.05)
            curiosity = current_state.curiosity_level
            focus = max(0, current_state.focus_capacity - 0.05)
            mood = min(1, current_state.mood_stability + 0.05)
            social = current_state.social_energy
        
        return f"{stress},{energy},{curiosity},{focus},{mood},{social}"
    
    async def save_mental_state_to_graph(self, user_id: str, execution_id: str, mental_state: MentalStateVector, state_delta: Dict[str, float]):
        """保存心理状态到 Graph State (与 superego 一致)"""
        try:
            # 使用 graph state key
            state_key = f"graph:{user_id}:{execution_id}"
            logger.info(f"📝 Saving mental state to key: {state_key}")
            
            # 获取现有 state
            state_data = await self.redis.get(state_key)
            if state_data:
                state = json.loads(state_data)
                logger.info(f"📊 Current state has {len(state)} keys")
            else:
                state = {}
                logger.warning(f"⚠️ No existing state found for {state_key}, creating new")
            
            # 创建 mental_state 嵌套对象
            mental_state_data = {
                "current_state": mental_state.to_dict(),
                "state_delta": state_delta,
                "performance": self.performance_data,
                "last_updated": time.time()
            }
            
            # 更新状态中的 mental_state 字段
            state["mental_state"] = mental_state_data
            
            # 保存回 Redis (保持与 graph_worker 一致的 TTL)
            result = await self.redis.set(state_key, json.dumps(state), ex=3600)  # 1小时TTL
            logger.info(f"💾 Mental state saved to graph state: {result}")
            
            # 验证写入
            verify_data = await self.redis.get(state_key)
            if verify_data:
                verify_state = json.loads(verify_data)
                if "mental_state" in verify_state:
                    logger.info(f"✅ Verified: Mental state successfully written to graph state")
                else:
                    logger.error(f"❌ Verification failed: Mental state field not found after write")
            else:
                logger.error(f"❌ Verification failed: Key {state_key} not found after write")
                
        except Exception as e:
            logger.error(f"Failed to save mental state to graph: {e}", exc_info=True)
    
    # save_trace 方法已删除 - 所有数据现在直接保存到 graph state 中
    
    async def execute_analysis(self, user_id: str, execution_id: str, session_id: str):
        """执行完整的心理状态分析流程"""
        try:
            # 存储执行ID和用户ID，供LLM调用使用
            self.execution_id = execution_id
            self.user_id = user_id

            # 初始化
            await self.initialize()
            
            # 获取图执行状态
            state = await self.get_state_from_redis(user_id, execution_id)
            if not state:
                logger.warning(f"No state found for user={user_id}, execution={execution_id}")
                return {
                    "success": False,
                    "error": "No state found"
                }
            
            # 获取 ego_thought
            ego_node = state.get("ego_node", {})
            ego_thought = ego_node.get("ego_thought")
            
            if not ego_thought:
                logger.info("No ego_thought found, skipping mental state update")
                return {
                    "success": True,
                    "skipped": True,
                    "reason": "No ego_thought"
                }
            
            # 从 graph state 获取当前心理状态（包含了 graph.py 预加载的历史状态）
            current_mental_state = await self.get_current_mental_state_from_graph(state)
            
            # 判断思考类型
            tools_completed = state.get("tools_completed", set())
            if tools_completed:
                thought_type = CoreThoughtType.TOOL_REACTION
                # 提取工具影响
                tool_impacts = []
                for tool in tools_completed:
                    tool_impacts.append({
                        'tool_name': tool,
                        'success': tool not in state.get('failed_tools', set()),
                        'result_summary': state.get('tool_results_map', {}).get(tool, {}).get('summary', '')
                    })
            else:
                thought_type = CoreThoughtType.FOLLOWUP
                tool_impacts = None
            
            # 分析心理状态变化
            user_input = state.get("user_input", "")
            new_mental_state = await self.analyze_thought_impact(
                current_mental_state,
                user_input,
                ego_thought,
                thought_type,
                tool_impacts,
                self.execution_id,
                self.user_id
            )
            
            # 计算状态变化量
            state_delta = {
                'stress_level': new_mental_state.stress_level - current_mental_state.stress_level,
                'energy_level': new_mental_state.energy_level - current_mental_state.energy_level,
                'curiosity_level': new_mental_state.curiosity_level - current_mental_state.curiosity_level,
                'focus_capacity': new_mental_state.focus_capacity - current_mental_state.focus_capacity,
                'mood_stability': new_mental_state.mood_stability - current_mental_state.mood_stability,
                'social_energy': new_mental_state.social_energy - current_mental_state.social_energy
            }
            
            # 保存新状态到 graph state
            await self.save_mental_state_to_graph(user_id, execution_id, new_mental_state, state_delta)
            
            # 确保 Redis 连接正确关闭
            if self.redis:
                await self.redis.close()
                await asyncio.sleep(0.1)
            
            # 返回结果
            return {
                "success": True,
                "thought_type": thought_type.value,
                "state_before": current_mental_state.to_dict(),
                "state_after": new_mental_state.to_dict(),
                "state_delta": state_delta,
                "performance": self.performance_data
            }
            
        except Exception as e:
            logger.error(f"Mental state analysis execution failed: {e}", exc_info=True)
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


