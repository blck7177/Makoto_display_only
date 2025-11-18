"""
Ego Node - 自我节点
协调并行执行rational、memory_retrieval和preconscious节点，
然后根据结果执行followup节点生成思考
"""

import asyncio
from typing import Dict, Any, TypedDict, Optional, List
from datetime import datetime

# Import parallel nodes
from .ego_rational_node import ego_rational_node
from .ego_memory_retrieval_node import ego_memory_retrieval_node
from .preconscious_node import preconscious_node
from .followup_node import followup_node
from .response_node import response_node


# ===========================
# State定义 - Ego节点专用
# ===========================

class EgoNodeOutput(TypedDict):
    """Ego节点的输出结构"""
    # 直接字段
    ego_thought: str  # 最终的内心思考
    moderated_emotion: str  # 调节后的情绪
    defense_strategy: Any  # 防御策略
    response_text: str  # 生成的响应文本
    response_segments: List[str]  # 响应片段
    
    # 子节点的完整输出
    ego_rational: Dict[str, Any]  # rational节点输出
    ego_memory_retrieval: Dict[str, Any]  # memory retrieval节点输出
    preconscious: Dict[str, Any]  # preconscious节点输出
    followup: Dict[str, Any]  # followup节点输出
    response: Dict[str, Any]  # response节点输出
    # 上一轮对话摘要（来自Context-Trim）
    context_summary_from_previous: Optional[Dict[str, Any]]
    
    # 元数据
    total_execution_time_ms: float
    parallel_execution_time_ms: float
    followup_execution_time_ms: float
    response_execution_time_ms: float


async def ego_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ego主节点 - 协调并行执行多个子节点
    
    执行流程:
    1. 并行执行: ego_rational, ego_memory_retrieval, preconscious
    2. 合并并行结果到state
    3. 基于合并后的state执行followup节点
    4. 整合所有结果返回
    
    Args:
        state: 当前图状态（只读）
        
    Returns:
        Dict: 包含ego_node字段，其中是本节点的完整输出
    """
    start_time = datetime.now()
    
    print("🎭 [Ego Node] Starting parallel execution of sub-nodes...")
    
    # ===========================
    # Phase 1: 并行执行三个节点
    # ===========================
    parallel_start = datetime.now()
    
    # 创建并行任务
    tasks = [
        ego_rational_node(state),
        ego_memory_retrieval_node(state),
        preconscious_node(state)
    ]
    
    # 并行执行
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    parallel_time_ms = (datetime.now() - parallel_start).total_seconds() * 1000
    print(f"🎭 [Ego Node] Parallel execution completed in {parallel_time_ms:.1f}ms")
    
    # 处理结果和异常
    rational_result = {}
    memory_result = {}
    preconscious_result = {}
    
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            print(f"⚠️ [Ego Node] Task {i} failed: {result}")
            # 使用默认值
            if i == 0:  # rational
                rational_result = {"ego_rational": {
                    "scene_analysis": {"scene": "SOCIAL", "confidence": 0.0},
                    "intent_analysis": {"intent": "", "intent_keywords": []},
                    "tool_requirement": {"need_tool": False, "tool": "", "tool_reason": ""},
                    "execution_time_ms": 0.0
                }}
            elif i == 1:  # memory
                memory_result = {"ego_memory_retrieval": {
                    "relevant_memories": [],
                    "memory_count": 0,
                    "retrieval_time_ms": 0.0
                }}
            elif i == 2:  # preconscious
                preconscious_result = {"preconscious": {
                    "emotion_locus": "none",
                    "moderated_emotion": "平静",
                    "defense_strategy": [],
                    "analysis": "",
                    "execution_time_ms": 0.0
                }}
        else:
            if i == 0:
                rational_result = result
            elif i == 1:
                memory_result = result
            elif i == 2:
                preconscious_result = result
    
    # ===========================
    # Phase 2: 合并并行结果到临时state
    # ===========================
    
    # 从各节点提取需要的字段用于followup
    merged_state = dict(state)  # 复制原始state
    
    # 从rational节点提取 (使用新字段)
    if rational_data := rational_result.get("ego_rational", {}):
        if scene := rational_data.get("scene"):
            merged_state["scene"] = scene
        if intent := rational_data.get("intent"):
            merged_state["intent"] = intent
    
    # 从memory节点提取
    if memory_data := memory_result.get("ego_memory_retrieval", {}):
        # 新增字段直接来自 memory_result return keys
        if bg := memory_result.get("persona_background"):
            merged_state["persona_background"] = bg
        if pm := memory_result.get("persona_memory"):
            merged_state["persona_memory"] = pm
    
    # 从preconscious节点提取
    if preconscious_data := preconscious_result.get("preconscious", {}):
        merged_state["moderated_emotion"] = preconscious_data.get("moderated_emotion", "平静")
        merged_state["defense_strategy"] = preconscious_data.get("defense_strategy", [])
        merged_state["analysis"] = preconscious_data.get("analysis", "")
    
    # ===========================
    # Phase 3: 执行followup节点
    # ===========================
    print("🎭 [Ego Node] Executing followup node with merged state...")
    followup_start = datetime.now()
    
    try:
        followup_result = await followup_node(merged_state)
    except Exception as e:
        print(f"⚠️ [Ego Node] Followup failed: {e}")
        followup_result = {"followup": {
            "ego_thought": "我在认真思考这个问题...",
            "thought_type": "direct",
            "thought_history": [],
            "execution_time_ms": 0.0
        }}
    
    followup_time_ms = (datetime.now() - followup_start).total_seconds() * 1000
    
    # ===========================
    # Phase 4: 执行response节点生成最终响应
    # ===========================
    print("🎭 [Ego Node] Generating response...")
    response_start = datetime.now()
    
    # 准备包含ego分析结果的state供response节点使用
    response_state = dict(state)
    response_state["ego_node"] = {
        "ego_thought": followup_result.get("followup", {}).get("ego_thought", ""),
        "moderated_emotion": preconscious_result.get("preconscious", {}).get("moderated_emotion", "平静"),
        "defense_strategy": preconscious_result.get("preconscious", {}).get("defense_strategy", []),
        "ego_rational": rational_result.get("ego_rational", {}),
        "preconscious": preconscious_result.get("preconscious", {}),
    }
    
    try:
        response_result = await response_node(response_state)
    except Exception as e:
        print(f"⚠️ [Ego Node] Response generation failed: {e}")
        response_result = {"response": {
            "response_text": "让我想想...",
            "response_segments": ["让我想想..."],
            "response_type": "error",
            "tone_hint": "",
            "execution_time_ms": 0.0
        }}
    
    response_time_ms = (datetime.now() - response_start).total_seconds() * 1000
    
    # ===========================
    # Phase 5: 构建最终输出
    # ===========================
    
    # 提取关键字段作为直接输出
    followup_data = followup_result.get("followup", {})
    preconscious_data = preconscious_result.get("preconscious", {})
    response_data = response_result.get("response", {})
    
    # 构建Ego节点的完整输出
    ego_output: EgoNodeOutput = {
        # 直接字段（供其他节点快速访问）
        "ego_thought": followup_data.get("ego_thought", ""),
        "moderated_emotion": preconscious_data.get("moderated_emotion", "平静"),
        "defense_strategy": preconscious_data.get("defense_strategy", []),
        "response_text": response_data.get("response_text", ""),
        "response_segments": response_data.get("response_segments", []),
        
        # 子节点的完整输出（保留所有细节）
        "ego_rational": rational_result.get("ego_rational", {}),
        "ego_memory_retrieval": memory_result.get("ego_memory_retrieval", {}),
        "preconscious": preconscious_data,
        "followup": followup_data,
        "response": response_data,
        
        # 性能元数据
        "total_execution_time_ms": (datetime.now() - start_time).total_seconds() * 1000,
        "parallel_execution_time_ms": parallel_time_ms,
        "followup_execution_time_ms": followup_time_ms,
        "response_execution_time_ms": response_time_ms
    }
    
    total_time = ego_output["total_execution_time_ms"]
    print(f"🎭 [Ego Node] Completed in {total_time:.1f}ms")
    print(f"    ├─ Parallel: {parallel_time_ms:.1f}ms")
    print(f"    ├─ Followup: {followup_time_ms:.1f}ms")
    print(f"    └─ Response: {response_time_ms:.1f}ms")
    print(f"🎭 [Ego Node] Thought: {ego_output['ego_thought'][:100]}...")
    print(f"🎭 [Ego Node] Response: {ego_output['response_text'][:100]}...")
    
    # 构建最终输出，并将 followup 及其关键信息提升为顶层字段，方便 StateManager 捕获
    final_output = {
        "ego_node": ego_output,
        "followup": followup_data,
        "ego_thought": followup_data.get("ego_thought", ""),
        "thought_history": followup_data.get("thought_history", [])
    }
    
    # 重要：检查并添加动态的response_xxx字段
    # response_node返回的结果可能包含动态字段（如response_14ae89）
    for key in response_result:
        if key.startswith("response_") and len(key) > 9:  # response_xxxxxx格式
            # 这是动态的response字段，需要传递到最终state
            final_output[key] = response_result[key]
            print(f"🎭 [Ego Node] Added dynamic response field: {key}")
    
    # 返回节点输出，包含ego_node和动态response字段
    return final_output


# ===========================
# 独立测试函数
# ===========================

async def test_ego_node():
    """测试Ego节点的独立执行"""
    test_state = {
        "user_input": "你今天过得怎么样？",
        "chat_history": "用户: 你好\n真琴: 你好！很高兴见到你。",
        "retrieved_memories": "之前用户询问过我的状态，我回答说很好。"
    }
    
    print("🧪 Testing Ego Node...")
    result = await ego_node(test_state)
    
    print("\n📊 Test Results:")
    print(f"- Ego Thought: {result['ego_node']['ego_thought']}")
    print(f"- Response: {result['ego_node']['response_text']}")
    print(f"- Emotion: {result['ego_node']['moderated_emotion']}")
    print(f"- Scene: {result['ego_node']['ego_rational'].get('scene_analysis', {}).get('scene')}")
    print(f"- Total Time: {result['ego_node']['total_execution_time_ms']:.1f}ms")
    
    return result


if __name__ == "__main__":
    import asyncio
    asyncio.run(test_ego_node())