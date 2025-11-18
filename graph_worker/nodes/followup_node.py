"""
Followup Node - 思考续写节点
基于前面的分析和记忆生成内心思考
"""

import os
from typing import Dict, Any, List, TypedDict, Optional
from pathlib import Path
from datetime import datetime
from jinja2 import Environment, FileSystemLoader

# Use v5's llm_client and config
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
try:
    from utils.llm_client import send_llm_request_async
    from utils.llm_config import get_llm_config
except ImportError:
    send_llm_request_async = None
    get_llm_config = None


# ===========================
# State定义 - 本节点专用
# ===========================

class LLMCallRecord(TypedDict):
    """LLM调用记录"""
    model: str  # 使用的模型
    provider: str  # 提供商
    prompt_tokens: int  # prompt的token数
    completion_tokens: int  # completion的token数
    total_tokens: int  # 总token数
    latency_ms: float  # 调用延迟(毫秒)
    timestamp: str  # 调用时间戳

class NodePerformance(TypedDict):
    """节点性能指标"""
    execution_time_ms: float  # 执行时间
    llm_calls: int  # LLM调用次数
    total_tokens: int  # 总tokens
    llm_call_records: List[LLMCallRecord]  # 详细的LLM调用记录

class FollowupNodeOutput(TypedDict):
    """Followup节点的输出结构"""
    ego_thought: str  # 内心思考
    thought_type: str  # followup/direct
    thought_history: List[str]  # 思考历史
    execution_time_ms: float
    performance: NodePerformance  # 性能指标


# ===========================
# 加载模板
# ===========================

# 设置模板目录
_TEMPLATE_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
_TEMPLATE_ENV = Environment(
    loader=FileSystemLoader(str(_TEMPLATE_DIR)),
    autoescape=False
)

# 尝试加载followup模板
try:
    _FOLLOWUP_TPL = _TEMPLATE_ENV.get_template("followup_thought.j2")
except Exception as e:
    print(f"⚠️ Failed to load followup template: {e}")
    _FOLLOWUP_TPL = None


async def followup_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    思考续写节点 - 生成内心想法
    
    Args:
        state: 当前图状态（只读）
        
    Returns:
        Dict: 包含followup字段，其中是本节点的完整输出
    """
    start_time = datetime.now()
    
    # 提取输入
    user_input = state.get("user_input", "")
    chat_history = state.get("chat_history", "")
    moderated_emotion = state.get("moderated_emotion", "平静")
    defense_strategy = state.get("defense_strategy", [])
    analysis = state.get("analysis", "")
    scene = state.get("scene", "")
    intent = state.get("intent", "")
    
    # 处理防御策略格式
    if isinstance(defense_strategy, list):
        defense_strategy_text = "、".join(defense_strategy)
    else:
        defense_strategy_text = str(defense_strategy)
    
    # 合并记忆来源
    memories = []
    
    # 从主Memory节点的记忆
    if retrieved_memories := state.get("retrieved_memories"):
        if isinstance(retrieved_memories, str):
            memories.append(retrieved_memories)
        elif isinstance(retrieved_memories, list):
            memories.extend(retrieved_memories)
    
    # 从ego_memory_retrieval的记忆（如果有）
    if persona_background := state.get("persona_background"):
        if isinstance(persona_background, list):
            memories.extend(persona_background)
    
    if persona_memory := state.get("persona_memory"):
        if isinstance(persona_memory, list):
            memories.extend(persona_memory)
    
    memories_text = "\n".join(memories) if memories else ""
    
    # 获取之前的思考（用于连续思考）
    previous_thought = state.get("ego_thought", "")
    if not previous_thought:
        previous_thought = "（这是首次思考）"
    
    # 获取工具摘要
    summary = state.get("summary_so_far", "")
    
    # 获取超我信息
    superego_dialog = state.get("superego_dialog", "")
    superego_task = state.get("superego_task", "")
    
    print(f"💭 [Followup] Generating thought based on emotion={moderated_emotion}, scene={scene}")
    
    # 初始化性能跟踪
    llm_call_records = []
    total_tokens = 0
    
    # 构建提示词
    if _FOLLOWUP_TPL is None:
        raise RuntimeError("followup_thought.j2 模板加载失败，无法生成提示词")

    emotion_context = f"当前情绪：{moderated_emotion}"
    prompt = _FOLLOWUP_TPL.render(
        user_nick=os.getenv("USER_NICKNAME", "朋友"),
        user_input=user_input,
        previous_thought=previous_thought,
        emotion_context=emotion_context,
        moderated_emotion=moderated_emotion,
        defense_strategy=defense_strategy_text,
        analysis=analysis,
        retrieved_memories=memories_text,
        summary=summary,
        superego_dialog=superego_dialog,
        superego_task=superego_task
    )
    
    try:
        # 调用LLM生成思考
        if send_llm_request_async:
            llm_start = datetime.now()
            # 使用新的配置系统
            llm_config = get_llm_config("followup")
            model = llm_config["model"]
            provider = llm_config["provider"]
            
            # 使用集中的LLM客户端
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "max_tokens": 150
            }
            
            response = await send_llm_request_async(
                payload=payload,
                provider=provider,
                api_key=llm_config["api_key"],
                stream=False,
                task_id=state.get("_execution_id"),  # 添加 task_id
                user_id=state.get("user_id"),       # 添加 user_id
                request_type="graph-ego_followup"   # 标准化 request_type (在ego内执行)
            )
            
            # 记录LLM调用信息
            llm_latency_ms = (datetime.now() - llm_start).total_seconds() * 1000
            
            # 创建LLM调用记录
            llm_record: LLMCallRecord = {
                "model": model,
                "provider": provider,
                "prompt_tokens": response.usage.get("input_tokens", 0),
                "completion_tokens": response.usage.get("output_tokens", 0),
                "total_tokens": response.usage.get("total_tokens", 0),
                "latency_ms": llm_latency_ms,
                "timestamp": datetime.now().isoformat()
            }
            
            # 记录prompt（如果启用）
            if os.getenv("RECORD_LLM_PROMPTS", "false").lower() == "true":
                llm_record["prompt"] = payload
            llm_call_records.append(llm_record)
            total_tokens = llm_record["total_tokens"]
            
            thought = response.content.strip()
        else:
            # Fallback when llm_client not available
            thought = "我在思考..."
        
        # 清理格式（如果模板返回了标签）
        if "<想法>" in thought:
            thought = thought.split("<想法>")[1].split("</想法>")[0].strip()
        
        print(f"💭 [Followup] Generated thought: {thought[:100]}...")
        
    except Exception as e:
        print(f"⚠️ [Followup] Thought generation failed: {e}")
        # 降级方案：基于情绪生成简单思考
        if moderated_emotion == "紧张":
            thought = "我需要深呼吸，慢慢整理思绪。"
        elif moderated_emotion == "开心":
            thought = "这真是个愉快的对话。"
        elif moderated_emotion == "困惑":
            thought = "我需要想想怎么更好地理解这个问题。"
        else:
            thought = f"用户说了'{user_input[:30]}'，让我想想该如何回应。"
    
    # 获取思考历史
    thought_history = state.get("thought_history", [])
    if not isinstance(thought_history, list):
        thought_history = []
    
    # 添加新思考到历史
    new_history = thought_history + [thought]
    
    # 限制历史长度，防止无限增长
    if len(new_history) > 10:
        new_history = new_history[-10:]
    
    # 判断思考类型
    thought_type = "followup" if previous_thought != "（这是首次思考）" else "direct"
    
    # 构建节点输出
    execution_time_ms = (datetime.now() - start_time).total_seconds() * 1000
    
    node_output: FollowupNodeOutput = {
        "ego_thought": thought,
        "thought_type": thought_type,
        "thought_history": new_history,
        "execution_time_ms": execution_time_ms,
        "performance": {
            "execution_time_ms": execution_time_ms,
            "llm_calls": len(llm_call_records),
            "total_tokens": total_tokens,
            "llm_call_records": llm_call_records
        }
    }
    
    # 返回节点输出：
    # 1) followup 字段保存完整结果
    # 2) 顶层提升 ego_thought / thought_history
    # 3) 兼容旧版 response_node 的读取方式，打包 ego_node 字段
    return {
        "followup": node_output,
        "ego_thought": thought,
        "thought_history": new_history,
        # 为 response_node 提供统一入口
        "ego_node": {
            "ego_thought": thought,
            "moderated_emotion": state.get("moderated_emotion", ""),
            "defense_strategy": state.get("defense_strategy", []),
            "ego_rational": state.get("ego_rational", {}),
            "preconscious": {
                "analysis": state.get("analysis", "")
            }
        }
    }