"""
Response Node - 响应生成节点
基于ego分析结果生成最终的对话回复
支持流式响应生成
"""

import os
import uuid
import time
from typing import Dict, Any, List, TypedDict, Optional
from datetime import datetime
from pathlib import Path
from jinja2 import Environment, FileSystemLoader

# Use v5's llm_client and config
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
try:
    from utils.llm_client import send_llm_request_async, StreamingChunk, report_token_usage_to_broker_sync, LLMResponse
    from utils.llm_config import get_llm_config
except ImportError:
    send_llm_request_async = None
    StreamingChunk = None
    get_llm_config = None
    report_token_usage_to_broker_sync = None
    LLMResponse = None


# ===========================
# Load Jinja2 template
# ===========================
_TEMPLATE_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
_TEMPLATE_ENV = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)), autoescape=False)
try:
    _RESPONSE_TPL = _TEMPLATE_ENV.get_template("ego_response.j2")
except Exception as e:
    print(f"⚠️ Failed to load ego_response template: {e}")
    _RESPONSE_TPL = None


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
    latency_ms: float  # 调用延违(毫秒)
    timestamp: str  # 调用时间戳

class NodePerformance(TypedDict):
    """节点性能指标"""
    execution_time_ms: float  # 执行时间
    llm_calls: int  # LLM调用次数
    total_tokens: int  # 总tokens
    llm_call_records: List[LLMCallRecord]  # 详细的LLM调用记录

class ResponseNodeOutput(TypedDict):
    """Response节点的输出结构"""
    response_text: str  # 生成的响应文本
    response_segments: List[str]  # 响应片段（支持多段）
    response_type: str  # normal/placeholder/error/streaming
    tone_hint: str  # 语气提示
    is_streaming: bool  # 是否使用流式生成
    stream_id: Optional[str]  # 流ID（用于流式响应）
    execution_time_ms: float
    performance: NodePerformance  # 性能指标


# ===========================
# 辅助函数
# ===========================

def _prepare_prompt(state: Dict[str, Any]) -> str:
    """
    准备响应生成的提示词（强制使用Jinja模板）
    """

    # 如果开启新模板实验，则优先尝试 base_response_prompt.jinja
    if os.getenv("NEW_RESPONSE_PROMPT", "false").lower() == "true":
        try:
            return _prepare_prompt_v2(state)
        except Exception as e:
            # 打印警告并回退
            print(f"⚠️ [Response] NEW_RESPONSE_PROMPT enabled but failed: {e}. Falling back to legacy template.")

    # ===== Legacy 路径 =====
    if _RESPONSE_TPL is None:
        raise RuntimeError("ego_response.j2 模板加载失败，无法生成回复提示词")

    # ---- 根据 summary_so_far 动态调整 scene（Legacy 模板也适用） ----
    if state.get("summary_so_far"):
        state["scene"] = "INFORMATION"

    # --- (Optional) Load previous context summary for future use ---
    prev_summary_obj = state.get("context_summary_from_previous", {}).get("summary", {})

    # 解析三个核心字段：summary_text / key_points / open_topics
    prev_summary_text = prev_summary_obj.get("summary_text", "")
    prev_key_points: list[str] | list = prev_summary_obj.get("key_points", [])  # type: ignore[assignment]
    prev_open_topics: list[str] | list = prev_summary_obj.get("open_topics", [])

    if prev_summary_text:
        print(
            f"[ResponseNode] Loaded previous summary_text (len={len(prev_summary_text)} chars), "
            f"key_points={len(prev_key_points)}, open_topics={len(prev_open_topics)}"
        )

    chat_hist = state.get("chat_history", "")

    # -------- Parse chat_history into messages list (optional) --------
    import re as _re

    def _parse_tagged_ctx(ctx: str):  # local helper to avoid circular import
        pattern = _re.compile(r"<(用户|assistant[^>]*)>(.*?)</(用户|assistant)>", _re.S)
        msgs = []
        for m in pattern.finditer(ctx):
            tag, content = m.group(1), m.group(2).strip()
            role = "user" if tag.startswith("用户") else "assistant"
            msgs.append({"role": role, "content": content})
        return msgs

    chat_messages = _parse_tagged_ctx(chat_hist) if chat_hist else []

    # --- Tool flags ---
    need_tool_flag = state.get("need_tool")
    if need_tool_flag is None:
        need_tool_flag = state.get("ego_node", {}).get("ego_rational", {}).get("need_tool", False)

    pending_tool_name = state.get("tool") or state.get("ego_node", {}).get("ego_rational", {}).get("tool", "")

    render_args = {
        "ui_directive": state.get("ui_directive", ""),
        "clarify_question": state.get("clarify_question", ""),
        "user_nick": os.getenv("USER_NICKNAME", "朋友"),
        "chat_history": state.get("chat_history", ""),
        "user_input": state.get("user_input", ""),
        "ego_thought": state.get("ego_node", {}).get("ego_thought", ""),
        "moderated_emotion": state.get("ego_node", {}).get("moderated_emotion", "平静"),
        "defense_strategy": state.get("ego_node", {}).get("defense_strategy", []),
        "analysis": state.get("ego_node", {}).get("preconscious", {}).get("analysis", ""),
        "summary": state.get("summary_so_far", ""),
        "superego_directive": state.get("superego", {}).get("directive", ""),
        "prev_utterance": state.get("prev_utterance", ""),
        "intent": state.get("intent") or (state.get("ego_node", {}).get("ego_rational", {}).get("intent", "")),
        # --- Entity Search integration ---
        "energy": state.get("energy") or (state.get("ego_node", {}).get("ego_rational", {}).get("energy", "MEDIUM")),
        "depth": state.get("depth") or (state.get("ego_node", {}).get("ego_rational", {}).get("depth", "SHALLOW")),
        "q_policy": state.get("q_policy") or (state.get("ego_node", {}).get("ego_rational", {}).get("q_policy", "NONE")),
        "entity_keywords": state.get("entity_keywords", []),
        "profile_summary": state.get("profile_summary", ""),
        "scene": state.get("scene", "SOCIAL"),
        "max_chars": _get_max_chars(state.get("scene", "SOCIAL")),
        "entity_memories": state.get("entity_memories", []),      
        "entity_perceptions": state.get("entity_perceptions", []), 
        # Parsed chat messages list for advanced templates
        "chat_messages": chat_messages,
        # --- context summary fields ---
        "prev_summary_text": prev_summary_text,
        "prev_key_points": prev_key_points,
        "prev_open_topics": prev_open_topics,
        # --- memory hit flags ---
        "memory_available": state.get("memory_available", True),
        "memory_reason": state.get("memory_reason", "unknown"),
        # --- tool flags ---
        "need_tool": need_tool_flag,
        "pending_tool": pending_tool_name,
        # --- vision caption ---
        "image_caption": state.get("image_caption", ""),
    }
    # 先用模板渲染主体，再把最近对话历史置于开头（与 v4 行为一致）
    rendered_body = _RESPONSE_TPL.render(**render_args)
    
    # === A方案：插入 persona_background 作为 <memory> 段 ===
    recall_lines = state.get("persona_background") or []
    recall_section = ""
    if isinstance(recall_lines, list) and recall_lines:
        recall_section = "<memory>\n" + "\n".join(recall_lines) + "\n</memory>\n"
    # ================================================
    
    # 不再使用的旧逻辑
    # prompt = f"最近对话 (最旧在上):\n{chat_hist}\n\n" + recall_section + rendered_body

    # 新的逻辑：把chat_history 和 chat_messages 都放在 prompt 的结尾
    prompt = recall_section + rendered_body
    return prompt

# ---------------------------------------------------------------------------
# V2 Prompt using base_response_prompt.jinja & persona.yaml
# ---------------------------------------------------------------------------


_PERSONA_CACHE = None  # type: Optional[Dict[str, Any]]


def _load_persona() -> Dict[str, Any]:
    """Load persona YAML once and cache."""
    global _PERSONA_CACHE
    if _PERSONA_CACHE is not None:
        return _PERSONA_CACHE

    import yaml
    persona_path_candidates = [
        Path(__file__).resolve().parent.parent.parent / "templates" / "response_configs" / "persona.yaml",
        Path(__file__).resolve().parent.parent.parent / "configs" / "persona.yaml",
    ]
    for p in persona_path_candidates:
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                _PERSONA_CACHE = yaml.safe_load(f)
                return _PERSONA_CACHE

    raise FileNotFoundError("persona.yaml not found in expected paths")


# Base prompt template env (reuse _TEMPLATE_ENV paths)
try:
    _BASE_PROMPT_TPL = _TEMPLATE_ENV.get_template("base_response_prompt.jinja")
except Exception as _e:
    _BASE_PROMPT_TPL = None  # Will raise in runtime if needed


def _prepare_prompt_v2(state: Dict[str, Any]) -> str:
    """New prompt builder using Kernel+Register structure."""

    if _BASE_PROMPT_TPL is None:
        raise RuntimeError("base_response_prompt.jinja 模板加载失败")

    persona = _load_persona()

    # 根据 summary_so_far 动态调整 scene
    if state.get("summary_so_far"):
        state["scene"] = "INFORMATION"

    scene = state.get("scene") or state.get("ego_rational", {}).get("scene", "SOCIAL")

    tone_map = {
        "SOCIAL": "友好亲切",
        "INFORMATION": "理性讲解",
        "ACTION": "步骤指导",
        "DISCUSSION": "结构推演",
        "EMOTION": "共情安抚",
        "META": "边界协商",
    }

    # --- Tool flags ---
    need_tool_flag = state.get("need_tool")
    if need_tool_flag is None:
        need_tool_flag = state.get("ego_rational", {}).get("need_tool", False) if isinstance(state.get("ego_rational"), dict) else False

    pending_tool_name = state.get("tool") or (state.get("ego_rational", {}).get("tool", "") if isinstance(state.get("ego_rational"), dict) else "")

    render_vars = {
        "scene": scene,
        "persona": persona,
        "tone_map": tone_map,
        # ----- dynamic context from state -----
        "user_nick": os.getenv("USER_NICKNAME", "朋友"),
        "user_input": state.get("user_input", ""),
        "moderated_emotion": state.get("ego_node", {}).get("moderated_emotion", "平静"),
        "defense_strategy": state.get("ego_node", {}).get("defense_strategy", []),
        "intent": state.get("intent") or (state.get("ego_node", {}).get("ego_rational", {}).get("intent", "")),
        "energy": state.get("energy") or (state.get("ego_node", {}).get("ego_rational", {}).get("energy", "MEDIUM")),
        "depth": state.get("depth") or (state.get("ego_node", {}).get("ego_rational", {}).get("depth", "SHALLOW")),
        "q_policy": state.get("q_policy") or (state.get("ego_node", {}).get("ego_rational", {}).get("q_policy", "NONE")),
        "summary": state.get("summary_so_far", ""),
        # memory flags for style renderer
        "memory_available": state.get("memory_available", True),
        "memory_reason": state.get("memory_reason", "unknown"),
        # --- tool flags ---
        "need_tool": need_tool_flag,
        "pending_tool": pending_tool_name,
        # --- vision caption ---
        "image_caption": state.get("image_caption", ""),
    }

    prompt_body = _BASE_PROMPT_TPL.render(**render_vars)

    return prompt_body


def _get_tone_hint(state: Dict[str, Any]) -> str:
    """
    根据场景获取语气提示
    """
    ego_data = state.get("ego_node", {})
    # 优先从嵌套字段获取，其次回退到顶层 scene
    rational_data = ego_data.get("ego_rational") or {}
    scene = rational_data.get("scene") or state.get("scene", "SOCIAL")
    
    tone_map = {
        "SOCIAL": "友好亲切",
        "INFORMATION": "理性讲解",
        "ACTION": "步骤指导",
        "DISCUSSION": "结构推演",
        "EMOTION": "共情安抚",
        "META": "边界协商",
    }
    return tone_map.get(scene, "轻松自然")


def _get_max_chars(scene: str) -> int:
    """Return character limit by scene."""
    mapping = {
        "SOCIAL": 120,
        "DISCUSSION": 600,
        "INFORMATION": 2000,
        "EMOTION": 150,
        "ACTION": 200,
    }
    return mapping.get(scene, 200)


# ===========================
# 主要节点函数
# ===========================

async def response_node_streaming(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    响应生成节点 - 支持流式生成
    
    Args:
        state: 当前图状态
        
    Returns:
        Dict: 包含response字段和response_1字段
    """
    start_time = datetime.now()

    # === Runtime debug ===
    try:
        debug_keys = list(state.keys())
        print(f"🐞 [ResponseNode] Incoming state keys (first 30): {debug_keys[:30]}")
        print(f"🐞 [ResponseNode] Sample values: user_input='{state.get('user_input', '')[:50]}',\n"
              f"   ego_node keys={list(state.get('ego_node', {}).keys()) if state.get('ego_node') else 'None'}")
    except Exception as _dbg_e:
        # 防止日志失败影响主流程
        print(f"⚠️ [ResponseNode] Debug logging failed: {_dbg_e}")
    
    # 检查是否有StateManager用于流式发布
    redis_client = state.get("_redis_client")
    execution_id = state.get("_execution_id")
    user_id = state.get("user_id")
    
    # 获取targeted_response_id（必须存在）
    targeted_response_id = state.get("targeted_response_id")
    if not targeted_response_id:
        print("❌ [Response] No targeted_response_id found! Using fallback")
        targeted_response_id = f"response_{uuid.uuid4().hex[:6]}"  # 6位短ID降级
    
    # 调试日志
    print(f"🔍 [Response] Debug: redis_client={bool(redis_client)}, execution_id={bool(execution_id)}, send_llm_request_async={bool(send_llm_request_async)}")
    
    # 如果有Redis客户端，使用流式响应
    if redis_client and execution_id and send_llm_request_async:
        from graph_worker.graph import StateManager
        state_manager = StateManager(redis_client)
        
        # 生成流ID
        stream_id = f"stream_{uuid.uuid4().hex[:6]}"
        response_id = targeted_response_id  # 使用targeted_response_id！
        
        # 准备提示词
        prompt = _prepare_prompt(state)
        
        print(f"💬 [Response] Starting streaming response generation (stream_id: {stream_id})")
        
        try:
            # 先获取LLM配置，确保model和provider变量在使用前定义
            llm_config = get_llm_config("response")
            model = llm_config["model"]
            provider = llm_config["provider"]
            
            # 初始化响应状态
            response_data = {
                "content": [],
                "state": "streaming",
                "node": "ego_node",
                "stream_id": stream_id,
                "metadata": {
                    "model": model,  # 使用已配置的model变量
                    "start_time": time.time()
                }
            }
            
            # 更新Redis中的响应状态
            await state_manager.update_response_state(
                execution_id=execution_id,
                user_id=user_id,
                response_id=response_id,
                response_data=response_data
            )
            
            # 流式生成响应
            full_response = []
            token_count = 0
            usage_data = {}
            llm_call_records = []  # 初始化LLM调用记录列表
            
            # 跟踪LLM调用
            llm_start = datetime.now()
            
            # 调用LLM进行流式生成，动态设置 max_tokens
            scene = state.get("scene", "SOCIAL")
            char_limit = _get_max_chars(scene)
            token_limit = int(char_limit * 1.1)

            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "max_tokens": token_limit
            }
            
            stream = await send_llm_request_async(
                payload=payload,
                provider=provider,
                api_key=llm_config["api_key"],
                stream=True,
                task_id=state.get("_execution_id"),  # 添加 task_id
                user_id=state.get("user_id"),       # 添加 user_id
                request_type="graph-response"       # 标准化 request_type
            )
            
            # 处理流式响应
            chunk_count = 0
            async for chunk in stream:
                chunk_count += 1
                # print(f"🔍 [Response] Chunk #{chunk_count}: content='{chunk.content if chunk.content else '<empty>'}', is_final={getattr(chunk, 'is_final', False)}, has_usage={bool(getattr(chunk, 'usage', None))}")

                if chunk.content:
                    token = chunk.content
                    full_response.append(token)
                    token_count += 1

                    # 立即发布每个token到Redis
                    await state_manager.publish_token_stream(
                        execution_id=execution_id,
                        user_id=user_id,
                        response_id=response_id,
                        token=token,
                        metadata={"token_index": token_count}
                    )

                    # 定期更新状态（每10个token）
                    if token_count % 10 == 0:
                        response_data["content"] = ["".join(full_response)]
                        await state_manager.update_response_state(
                            execution_id=execution_id,
                            user_id=user_id,
                            response_id=response_id,
                            response_data=response_data
                        )

                # 检查是否是最后一个chunk（在content检查外面）
                if hasattr(chunk, 'is_final') and chunk.is_final:
                    # print(f"🔍 [Response] Final chunk detected! chunk.usage = {getattr(chunk, 'usage', None)}")
                    if hasattr(chunk, 'usage') and chunk.usage:
                        usage_data = chunk.usage
                        # print(f"✅ [Response] Got usage from final chunk: {usage_data}")

            # 调试：检查最终的usage_data
            # print(f"🔍 [Response] Final usage_data after stream: {usage_data}")

            # 如果获取到usage数据或至少有token_count，报告到broker（流式响应需要手动报告）
            if report_token_usage_to_broker_sync:
                # 构建usage数据，转换字段名称以匹配LLMResponse格式
                if usage_data and usage_data != {}:
                    # 转换OpenAI的字段名到标准格式
                    final_usage = {
                        "input_tokens": usage_data.get("prompt_tokens", 0),
                        "output_tokens": usage_data.get("completion_tokens", 0),
                        "total_tokens": usage_data.get("total_tokens", 0)
                    }
                else:
                    # 后备：使用token_count
                    final_usage = {
                        "input_tokens": 0,  # 无法从流式响应获取
                        "output_tokens": token_count,
                        "total_tokens": token_count
                    }

                # print(f"🔍 [Response] Preparing to report usage (converted): {final_usage}")

                # 创建LLMResponse对象用于报告
                llm_response = LLMResponse(
                    content="".join(full_response),
                    provider=provider,
                    model=model,
                    usage=final_usage
                )

                # 手动报告token使用
                report_token_usage_to_broker_sync(
                    response=llm_response,
                    task_id=state.get("_execution_id"),
                    user_id=state.get("user_id"),
                    response_time_ms=(datetime.now() - llm_start).total_seconds() * 1000,
                    request_type="graph-response"
                )
                # print(f"📊 [Response] Reported streaming tokens to broker: {final_usage}")

            # 发送最终token
            await state_manager.publish_token_stream(
                execution_id=execution_id,
                user_id=user_id,
                response_id=response_id,
                token="",
                is_final=True,
                metadata={
                    "total_tokens": token_count,
                    "execution_time_ms": (datetime.now() - start_time).total_seconds() * 1000
                }
            )
            
            # --- 完成后：更新response_data为completed并写回Redis ---
            response_text = "".join(full_response)
            response_data["content"] = full_response
            response_data["state"] = "completed"

            # 二次更新Redis中的响应状态（完成）
            await state_manager.update_response_state(
                execution_id=execution_id,
                user_id=user_id,
                response_id=response_id,
                response_data=response_data
            )

            # 构建输出
            execution_time_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            # 创建LLM调用记录（streaming模式）
            llm_record = {
                "model": model,
                "provider": provider,
                "prompt_tokens": usage_data.get("prompt_tokens", 0) if usage_data else 0,
                "completion_tokens": usage_data.get("completion_tokens", token_count) if usage_data else token_count,
                "total_tokens": usage_data.get("total_tokens", token_count) if usage_data else token_count,
                "latency_ms": (datetime.now() - llm_start).total_seconds() * 1000,
                "timestamp": llm_start.isoformat()
            }

            # 若启用 RECORD_LLM_PROMPTS，则附加prompt内容，保持与preconscious_node逻辑一致
            if os.getenv("RECORD_LLM_PROMPTS", "false").lower() == "true":
                llm_record["prompt"] = payload  # payload 已包含完整prompt及配置

            llm_call_records.append(llm_record)
            
            node_output: ResponseNodeOutput = {
                "response_text": response_text,
                "response_segments": [response_text],
                "response_type": "streaming",
                "tone_hint": _get_tone_hint(state),
                "is_streaming": True,
                "stream_id": stream_id,
                "execution_time_ms": execution_time_ms,
                "performance": {
                    "execution_time_ms": execution_time_ms,
                    "llm_calls": 1,
                    "total_tokens": usage_data.get("total_tokens", token_count) if usage_data else token_count,
                    "llm_call_records": llm_call_records
                }
            }
            
            # 返回包含两个字段：response和动态的response_id
            return {
                "response": node_output,
                response_id: response_data  # 添加response_xxxxxx字段供API使用
            }
            
        except Exception as e:
            print(f"⚠️ [Response] Streaming generation failed: {e}")
            # 检查是否已经发送过token
            if token_count > 0:
                print(f"⚠️ [Response] Already sent {token_count} tokens, skipping fallback to prevent duplicate")
                # 返回错误响应而不是重试
                return {
                    "response": {
                        "response_text": "".join(full_response) if full_response else "[生成响应时出错]",
                        "response_segments": ["".join(full_response)] if full_response else ["[生成响应时出错]"],
                        "response_type": "error",
                        "tone_hint": _get_tone_hint(state),
                        "is_streaming": False,
                        "stream_id": None,
                        "execution_time_ms": (datetime.now() - start_time).total_seconds() * 1000,
                        "performance": {
                            "execution_time_ms": (datetime.now() - start_time).total_seconds() * 1000,
                            "llm_calls": 1,
                            "total_tokens": token_count,
                            "llm_call_records": []
                        }
                    }
                }
            # 如果没发送过token，才降级到非流式
            return await response_node_fallback(state)
    
    else:
        # 没有Redis客户端或不支持流式，使用非流式版本
        return await response_node_fallback(state)


async def response_node_fallback(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    响应生成节点 - 非流式降级版本
    """
    start_time = datetime.now()
    prompt = _prepare_prompt(state)
    
    print(f"💬 [Response] Using non-streaming generation")
    
    try:
        # 非流式生成
        if send_llm_request_async:
            llm_start = datetime.now()
            # 使用新的配置系统
            llm_config = get_llm_config("response")
            model = llm_config["model"]
            provider = llm_config["provider"]
            
            # 动态根据场景映射字符上限，并放大 1.1 × 以给中文 token 留余量
            scene = state.get("scene", "SOCIAL")
            char_limit = _get_max_chars(scene)
            token_limit = int(char_limit * 1.1)

            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "max_tokens": token_limit
            }
            
            response = await send_llm_request_async(
                payload=payload,
                provider=provider,
                api_key=llm_config["api_key"],
                stream=False,
                task_id=state.get("_execution_id"),  # 添加 task_id
                user_id=state.get("user_id"),       # 添加 user_id
                request_type="graph-response"       # 标准化 request_type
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
            
            response_text = response.content.strip()
            
            print(f"💬 [Response] Generated: {response_text[:80]}... ({llm_record['total_tokens']} tokens)")
        else:
            response_text = "你好！很高兴见到你。"
            
            # 创建默认的LLM调用记录
            llm_record: LLMCallRecord = {
                "model": "fallback",
                "provider": "none",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "latency_ms": 0,
                "timestamp": datetime.now().isoformat()
            }
            
            print(f"💬 [Response] Generated fallback response")
        
        execution_time_ms = (datetime.now() - start_time).total_seconds() * 1000
        
        node_output: ResponseNodeOutput = {
            "response_text": response_text,
            "response_segments": [response_text],
            "response_type": "normal",
            "tone_hint": _get_tone_hint(state),
            "is_streaming": False,
            "stream_id": None,
            "execution_time_ms": execution_time_ms,
            "performance": {
                "execution_time_ms": execution_time_ms,
                "llm_calls": 1,
                "total_tokens": llm_record["total_tokens"],
                "llm_call_records": [llm_record]
            }
        }
        
        # 获取targeted_response_id，确保与流式模式一致
        targeted_response_id = state.get("targeted_response_id", "response_1")
        
        # 构建response数据格式（供API兼容）
        response_data = {
            "content": [response_text],
            "state": "completed",
            "node": "ego_node",
            "metadata": {
                "model": llm_config["model"],  # 使用配置的model
                "execution_time_ms": node_output["execution_time_ms"]
            }
        }
        
        return {
            "response": node_output,
            targeted_response_id: response_data  # 使用动态的response ID
        }
        
    except Exception as e:
        print(f"⚠️ [Response] Generation failed: {e}")
        fallback_response = "让我想想该如何回答..."
        
        execution_time_ms = (datetime.now() - start_time).total_seconds() * 1000
        
        node_output: ResponseNodeOutput = {
            "response_text": fallback_response,
            "response_segments": [fallback_response],
            "response_type": "error",
            "tone_hint": _get_tone_hint(state),
            "is_streaming": False,
            "stream_id": None,
            "execution_time_ms": execution_time_ms,
            "performance": {
                "execution_time_ms": execution_time_ms,
                "llm_calls": 0,
                "total_tokens": 0,
                "llm_call_records": []
            }
        }
        
        return {"response": node_output}


async def response_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    响应生成节点 - 主入口，根据环境决定使用流式或非流式
    
    Args:
        state: 当前图状态
        
    Returns:
        Dict: 包含response和可能的response_1字段
    """
    # 优先尝试流式生成
    return await response_node_streaming(state)


# ===========================
# 独立测试函数
# ===========================

async def test_response_node():
    """测试Response节点的独立执行"""
    test_state = {
        "user_input": "你今天过得怎么样？",
        "chat_history": "用户: 你好\n真琴: 你好！很高兴见到你。",
        "ego_node": {
            "ego_thought": "用户在关心我的状态，我应该友好地回应。",
            "moderated_emotion": "愉快",
            "defense_strategy": ["开放", "友好"],
            "ego_rational": {
                "scene_analysis": {"scene": "SOCIAL", "confidence": 0.8},
                "intent_analysis": {"intent": "关心问候", "intent_keywords": ["今天", "怎么样"]}
            },
            "preconscious": {
                "analysis": "用户表现出关心，适合友好回应"
            }
        },
        "memory_retrieval_node": {
            "retrieved_memories": []
        }
    }
    
    print("🧪 Testing Response Node...")
    result = await response_node(test_state)
    
    print("\n📊 Test Results:")
    print(f"- Response: {result['response']['response_text']}")
    print(f"- Type: {result['response']['response_type']}")
    print(f"- Tone: {result['response']['tone_hint']}")
    print(f"- Streaming: {result['response']['is_streaming']}")
    print(f"- Time: {result['response']['execution_time_ms']:.1f}ms")
    
    return result


if __name__ == "__main__":
    import asyncio
    asyncio.run(test_response_node())