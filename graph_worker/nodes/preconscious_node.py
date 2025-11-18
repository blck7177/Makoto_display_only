"""
Preconscious Node - 前意识处理节点
应用超我规则和情绪调节，生成防御策略和心理分析
"""

import json
import os
import time
from typing import Dict, Any, List, Union, TypedDict
from pathlib import Path
from jinja2 import Environment, FileSystemLoader
from datetime import datetime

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

class PreconsciousNodeOutput(TypedDict):
    """Preconscious节点的输出结构"""
    emotion_locus: str  # self/other/situation/none
    moderated_emotion: str  # 调节后的情绪状态
    defense_strategy: Union[str, List[str]]  # 防御策略
    analysis: str  # 心理分析
    execution_time_ms: float
    performance: NodePerformance  # 性能指标


# ===========================
# 加载模板和规则
# ===========================

# 设置模板目录
_TEMPLATE_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
_TEMPLATE_ENV = Environment(
    loader=FileSystemLoader(str(_TEMPLATE_DIR)),
    autoescape=False
)

# 尝试加载前意识模板
try:
    _PRECONSCIOUS_TPL = _TEMPLATE_ENV.get_template("preconscious_prompt.j2")
except Exception as e:
    print(f"⚠️ Failed to load preconscious template: {e}")
    _PRECONSCIOUS_TPL = None

# 加载超我规则
_RULES_PATH = _TEMPLATE_DIR.parent / "graph_worker" / "nodes" / "superego_rules.json"
if not _RULES_PATH.exists():
    # 尝试其他位置
    _RULES_PATH = _TEMPLATE_DIR / "superego_rules.json"

SUPEREGO_RULES = {}
if _RULES_PATH.exists():
    try:
        with open(_RULES_PATH, "r", encoding="utf-8") as f:
            SUPEREGO_RULES = json.load(f)
        print(f"✅ Loaded superego rules from {_RULES_PATH}")
    except Exception as e:
        print(f"⚠️ Failed to load superego rules: {e}")
else:
    print(f"⚠️ Superego rules file not found at {_RULES_PATH}")
    # 提供默认规则
    SUPEREGO_RULES = {
        "core_values": ["真诚", "尊重", "友善", "理性", "成长"],
        "forbidden_topics": ["政治敏感", "暴力", "非法活动"],
        "response_guidelines": [
            "保持友善和耐心",
            "避免过度承诺",
            "承认不确定性",
            "鼓励积极思考"
        ]
    }


async def preconscious_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    前意识节点 - 情绪调节和防御机制分析
    
    Args:
        state: 当前图状态（只读）
        
    Returns:
        Dict: 包含preconscious字段，其中是本节点的完整输出
    """
    
    start_time = time.perf_counter()
    
    # 初始化性能跟踪
    llm_call_records = []
    total_tokens = 0
    
    # 提取输入
    chat_history = state.get("chat_history", "")[:800]
    user_input = state.get("user_input", "")
    
    # 构建提示词
    if _PRECONSCIOUS_TPL is None:
        raise RuntimeError("preconscious_prompt.j2 模板加载失败，无法生成提示词")

    # 使用Jinja2模板
    prompt = _PRECONSCIOUS_TPL.render(
        chat_history=chat_history,
        user_input=user_input,
        superego_rules=json.dumps(SUPEREGO_RULES, ensure_ascii=False)
    )
    
    try:
        # 调用LLM
        if send_llm_request_async:
            llm_start = datetime.now()
            # 使用新的配置系统
            llm_config = get_llm_config("preconscious")
            model = llm_config["model"]
            provider = llm_config["provider"]
            
            # 使用集中的LLM客户端
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.5,
                "max_tokens": 300,
                "response_format": {"type": "json_object"}
            }
            
            response = await send_llm_request_async(
                payload=payload,
                provider=provider,
                api_key=llm_config["api_key"],
                stream=False,
                task_id=state.get("_execution_id"),  # 添加 task_id
                user_id=state.get("user_id"),       # 添加 user_id
                request_type="graph-preconscious"   # 标准化 request_type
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
            
            raw_content = response.content.strip()
        else:
            # Fallback when llm_client not available
            raw_content = "{}"
            
    except Exception as exc:
        print(f"⚠️ [Preconscious] LLM call failed: {exc}, using stub mode")
        raw_content = "{}"
    
    # 解析JSON响应
    try:
        parsed = json.loads(raw_content)
        emotion_locus = parsed.get("emotion_locus", "none")
        moderated_emotion = parsed.get("moderated_emotion") or state.get("moderated_emotion", "平静")
        defense_strategy = parsed.get("defense_strategy", [])
        analysis = parsed.get("analysis", "")
    except Exception as e:
        print(f"⚠️ [Preconscious] JSON parsing failed: {e}")
        emotion_locus = "none"
        moderated_emotion = state.get("moderated_emotion", "平静")
        defense_strategy = []
        analysis = ""
    
    # 类型安全处理
    # moderated_emotion必须是字符串
    if not isinstance(moderated_emotion, str):
        try:
            moderated_emotion = json.dumps(moderated_emotion, ensure_ascii=False)[:50]
        except Exception:
            moderated_emotion = str(moderated_emotion)
    
    # ---- 统一 defense_strategy 为列表格式 ----
    if isinstance(defense_strategy, str):
        # 将 "none" 或空字符串视为[]
        if defense_strategy.strip().lower() in {"none", ""}:
            defense_strategy = []
        else:
            defense_strategy = [defense_strategy]
    elif not isinstance(defense_strategy, list):
        # Fallback: 转成单元素列表的字符串
        defense_strategy = [str(defense_strategy)]
    
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    print(f"🧠 [Preconscious] {elapsed_ms:.1f}ms | emotion={moderated_emotion} | defense={defense_strategy}")
    
    # 构建节点输出
    node_output: PreconsciousNodeOutput = {
        "emotion_locus": emotion_locus,
        "moderated_emotion": moderated_emotion,
        "defense_strategy": defense_strategy,
        "analysis": analysis,
        "execution_time_ms": elapsed_ms,
        "performance": {
            "execution_time_ms": elapsed_ms,
            "llm_calls": len(llm_call_records),
            "total_tokens": total_tokens,
            "llm_call_records": llm_call_records
        }
    }
    
    # 返回节点输出，并将情绪与防御策略提升为顶层字段，方便下游节点直接访问
    return {
        "preconscious": node_output,
        "moderated_emotion": moderated_emotion,
        "defense_strategy": defense_strategy,
        "analysis": analysis
    }