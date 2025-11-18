from typing import Dict, Any, List, TypedDict, Optional
from datetime import datetime
import os
import json
from pathlib import Path
from jinja2 import Environment, FileSystemLoader

# Import centralized llm utilities
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
try:
    from utils.llm_client import send_llm_request_async, LLMResponse  # type: ignore
    from utils.llm_config import get_llm_config  # type: ignore
except ImportError:
    send_llm_request_async = None  # type: ignore
    LLMResponse = None  # type: ignore
    get_llm_config = None  # type: ignore


class MemoryFilterOutput(TypedDict):
    """过滤节点输出结构"""
    persona_memory_filtered: List[str]
    removed_count: int
    execution_time_ms: float
    performance: dict[str, Any]


async def _llm_select_memories(
    persona_memory: List[str],
    mood: str,
    energy: float,
    scene: str,
    intent: str,
    llm_cfg: dict[str, Any],
    execution_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> tuple[List[str], dict[str, Any]]:
    """调用 LLM 选择最合适的记忆片段, 返回 (selected, record)"""

    if not send_llm_request_async:
        # 当 utils 未安装时降级为前 N 条
        return persona_memory[:5], {}

    # 构造提示词
    if _MEM_FILTER_TPL is not None:
        prompt = _MEM_FILTER_TPL.render(
            mood=mood,
            energy=energy,
            scene=scene,
            intent=intent,
            memory_items=persona_memory,
        )
    else:
        mem_items = "\n".join(f"{i+1}. {m}" for i, m in enumerate(persona_memory))
        prompt = (
            "你是一个人格记忆过滤器。当前人格情绪为" f"{mood}" \
            ", 能量水平 {energy:.2f}。\n"
            "对话场景: {scene}，意图: {intent}。\n"
            "下面列出了检索到的可能相关的人格记忆，请挑选最多 5 条。\n"
        ).format(scene=scene, intent=intent) + "\n候选记忆列表:\n" + mem_items

    payload = {
        "model": llm_cfg["model"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.4,
        "max_tokens": 256,
        "response_format": {"type": "json_object"},
    }

    llm_start = datetime.now()
    response: LLMResponse = await send_llm_request_async(
        payload=payload,
        provider=llm_cfg["provider"],
        api_key=llm_cfg["api_key"],
        stream=False,
        task_id=execution_id,           # 添加 task_id
        user_id=user_id,                # 添加 user_id
        request_type="graph-memory_filter"  # 标准化 request_type
    )
    latency_ms = (datetime.now() - llm_start).total_seconds() * 1000

    # 清洗内容
    content = response.content.strip()
    if content.startswith("```"):
        content = content.split("```", 2)[1].strip()
        if content.startswith("json"):
            content = content[4:].strip()

    try:
        parsed = json.loads(content)
    except Exception:
        parsed = {"selected_memories": []}

    selected = parsed.get("selected_memories", [])
    if not isinstance(selected, list):
        selected = []

    record = {
        "model": llm_cfg["model"],
        "provider": llm_cfg["provider"],
        "prompt_tokens": response.usage.get("input_tokens", 0),
        "completion_tokens": response.usage.get("output_tokens", 0),
        "total_tokens": response.usage.get("total_tokens", 0),
        "latency_ms": latency_ms,
        "timestamp": datetime.now().isoformat(),
    }

    return selected, record


async def memory_filter_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """根据 LLM 选择有效 persona_memory 列表"""
    print(f"🔍 [MemoryFilter] Node started - persona_memory count: {len(state.get('persona_memory', []))}")
    start_ts = datetime.now()

    persona_memory: List[str] = state.get("persona_memory", []) or []
    # 若为空, 直接返回
    if not persona_memory:
        exec_ms = (datetime.now() - start_ts).total_seconds() * 1000
        output = {
            "memory_filter": {
                "persona_memory_filtered": [],
                "removed_count": 0,
                "execution_time_ms": exec_ms,
                "performance": {
                    "execution_time_ms": exec_ms,
                    "llm_calls": 0,
                    "total_tokens": 0,
                    "llm_call_records": [],
                },
            },
            # 保持字段但为空
            "persona_memory": [],
        }
        print(f"🔍 [MemoryFilter] Early return for empty persona_memory: {output}")
        return output

    mood: str = state.get("moderated_emotion", "平静")
    energy: float = float(state.get("mental_state", {}).get("energy_level", 0.7))
    scene: str = state.get("scene", "UNKNOWN")
    intent: str = state.get("intent", "")

    # LLM config (fallback heuristic when unavailable)
    llm_cfg = get_llm_config("memory_filter") if get_llm_config else {}

    try:
        selected, llm_record = await _llm_select_memories(
            persona_memory, mood, energy, scene, intent, llm_cfg,
            execution_id=state.get("_execution_id"),
            user_id=state.get("user_id")
        )
    except Exception as exc:  # noqa: BLE001
        # 记录异常并回退
        print(f"⚠️ [MemoryFilter] _llm_select_memories failed: {exc}. Using first 5 memories as fallback.")
        selected = persona_memory[:5]
        llm_record = {}

    exec_ms = (datetime.now() - start_ts).total_seconds() * 1000
    output: MemoryFilterOutput = {
        "persona_memory_filtered": selected,
        "removed_count": len(persona_memory) - len(selected),
        "execution_time_ms": exec_ms,
        "performance": {
            "execution_time_ms": exec_ms,
            "llm_calls": 1 if llm_record else 0,
            "total_tokens": llm_record.get("total_tokens", 0) if llm_record else 0,
            "llm_call_records": [llm_record] if llm_record else [],
        },
    }

    return {
        "memory_filter": output,
        "persona_memory": selected,
    }

# === Jinja2 template loading ===
_TEMPLATE_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
_TEMPLATE_ENV = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)), autoescape=False)
try:
    _MEM_FILTER_TPL = _TEMPLATE_ENV.get_template("memory_filter_prompt.j2")
except Exception as e:  # noqa: BLE001
    print(f"⚠️ Failed to load memory_filter_prompt.j2: {e}")
    _MEM_FILTER_TPL = None
