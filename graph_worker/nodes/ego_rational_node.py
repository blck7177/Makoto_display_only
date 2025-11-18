"""
Ego Rational Node - 场景与意图分类节点
进行轻量级的理性分析，判断用户输入的场景和意图
"""

import json
import os
from typing import Dict, Any, Optional, TypedDict, List
from datetime import datetime

# Use v5's llm_client and config
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
try:
    from utils.llm_client import send_llm_request_async, LLMResponse
    from utils.llm_config import get_llm_config
except ImportError:
    send_llm_request_async = None
    LLMResponse = None
    get_llm_config = None


# ===========================
# State定义 - 本节点专用
# ===========================

# ---- 输出字段沿用 v4 版本 (scene / intent / need_tool / tool) ----

class RationalNodeOutput(TypedDict):
    """Ego Rational节点的简化输出结构 (对齐 v4)"""
    scene: str           # SOCIAL / INFORMATION / ACTION / DISCUSSION / EMOTION / META
    intent: str          # 用户意图描述（15-30 字）
    energy: str          # LOW / MEDIUM / HIGH
    depth: str           # SHALLOW / DEEP
    q_policy: str        # NONE / CHECKIN_CLOSED / CLARIFY_CLOSED / REFLECT_OPEN / EXPLORE_OPEN
    need_tool: bool      # 是否需要工具
    tool: str            # 工具名称 (若 need_tool=true)
    execution_time_ms: float
    performance: "NodePerformance"  # 在下方定义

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

# ---- NodePerformance 与 v5 保持一致 ----
# （保持在原位置，定义已存在）


async def ego_rational_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    场景 & 意图分类节点（轻量版）

    Args:
        state: 当前图状态（只读）

    Returns:
        Dict: 包含ego_rational字段，其中是本节点的完整输出
    """
    # Debug: Check state at ego subgraph entry
    print(f"🔎 [ego_rational] Entering ego subgraph - State keys: {list(state.keys())}")
    print(f"🔎 [ego_rational] conversation_id: {state.get('conversation_id')}")
    print(f"🔎 [ego_rational] execution_id: {state.get('execution_id')}")

    start_time = datetime.now()

    # 提取输入
    chat_history = state.get("chat_history", "")
    user_input = state.get("user_input", "")
    
    # ------------------------------
    # 使用 Jinja2 模板 intention_prompt.j2 构造提示词
    # ------------------------------
    from pathlib import Path
    from jinja2 import Environment, FileSystemLoader

    _TPL_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
    env = Environment(loader=FileSystemLoader(str(_TPL_DIR)), autoescape=False)
    try:
        tpl = env.get_template("intention_prompt.j2")
    except Exception as e:
        raise RuntimeError(f"Failed to load intention_prompt.j2: {e}")

    prompt = tpl.render(chat_history=chat_history, user_input=user_input)
    
    # 初始化性能跟踪
    llm_call_records = []
    total_tokens = 0
    
    try:
        # 使用v5的LLM客户端
        if send_llm_request_async:
            llm_start = datetime.now()
            # 使用新的配置系统
            llm_config = get_llm_config("ego_rational")
            model = llm_config["model"]
            provider = llm_config["provider"]
            
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 150,
                "response_format": {"type": "json_object"}
            }
            
            response = await send_llm_request_async(
                payload=payload,
                provider=provider,
                api_key=llm_config["api_key"],
                stream=False,
                task_id=state.get("_execution_id"),  # 添加 task_id
                user_id=state.get("user_id"),       # 添加 user_id
                request_type="graph-ego_rational"   # 标准化 request_type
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
            
            content = response.content.strip()
        else:
            # Fallback
            content = json.dumps({
                "scene": "SOCIAL",
                "confidence": 0.5,
                "intent": "",
                "intent_keywords": [],
                "need_tool": False,
                "tool": "",
                "tool_reason": ""
            })
        
        # 解析 JSON 响应
        result = json.loads(content)

        print(f"🎯 [Ego Rational] Scene: {result.get('scene')}, NeedTool: {result.get('need_tool')}")

        execution_time_ms = (datetime.now() - start_time).total_seconds() * 1000

        node_output: RationalNodeOutput = {
            "scene": result.get("scene", "SOCIAL"),
            "intent": result.get("intent", ""),
            "energy": result.get("energy", "MEDIUM"),
            "depth": result.get("depth", "SHALLOW"),
            "q_policy": result.get("q_policy", "NONE"),
            "need_tool": bool(result.get("need_tool", False)),
            "tool": result.get("tool", ""),
            "execution_time_ms": execution_time_ms,
            "performance": {
                "execution_time_ms": execution_time_ms,
                "llm_calls": len(llm_call_records),
                "total_tokens": total_tokens,
                "llm_call_records": llm_call_records
            }
        }

        return {
            "ego_rational": node_output,
            "scene": node_output["scene"],
            "intent": node_output["intent"],
            "energy": node_output["energy"],
            "depth": node_output["depth"],
            "q_policy": node_output["q_policy"],
            # 新增：将 need_tool / tool 扁平写入顶层，方便其他节点快速访问
            "need_tool": node_output["need_tool"],
            "tool": node_output["tool"],
        }
        
    except Exception as e:
        print(f"⚠️ [Ego Rational] Analysis failed: {e}, using defaults")
        
        execution_time_ms = (datetime.now() - start_time).total_seconds() * 1000
        
        # 返回默认值
        default_output: RationalNodeOutput = {
            "scene": "SOCIAL",
            "intent": "",
            "energy": "MEDIUM",
            "depth": "SHALLOW",
            "q_policy": "NONE",
            "need_tool": False,
            "tool": "",
            "execution_time_ms": execution_time_ms,
            "performance": {
                "execution_time_ms": execution_time_ms,
                "llm_calls": len(llm_call_records),
                "total_tokens": total_tokens,
                "llm_call_records": llm_call_records
            }
        }

        return {
            "ego_rational": default_output,
            "scene": default_output["scene"],
            "intent": default_output["intent"],
            "energy": default_output["energy"],
            "depth": default_output["depth"],
            "q_policy": default_output["q_policy"]
        }