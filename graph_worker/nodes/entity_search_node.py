from __future__ import annotations

"""Entity Search Node

Runs LLM-driven keyword extraction + remote entity search service + relevance
filtering (via function-calling) and returns filtered memory nodes.

Output structure follows existing node pattern::

    {
        "entity_search": {
            "memories": List[str],          # filtered nodes
            "keywords": List[str],          # 1-2 keywords inferred by LLM
            "latency_ms": float,            # overall pipeline latency
            "rationale": str                # LLM explanation (optional)
        }
    }
"""

from datetime import datetime
from typing import Any, Dict, List
import os
import sys
from pathlib import Path
from jinja2 import Template
import logging
from utils.hmac_auth import add_hmac_to_request

# Configure logging for this module
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# ------------------- Helper: parse tagged context -------------------
import re


def _parse_tagged_context(ctx: str) -> list[dict[str, str]]:
    """Convert <用户>...</用户><assistant ...>...</assistant> into chat messages list."""

    msg_pattern = re.compile(r"<(用户|assistant[^>]*)>(.*?)</(用户|assistant)>", re.S)
    messages: list[dict[str, str]] = []
    for match in msg_pattern.finditer(ctx):
        tag, content = match.group(1), match.group(2).strip()
        role = "user" if tag.startswith("用户") else "assistant"
        messages.append({"role": role, "content": content})
    return messages


# ------------------- Call remote entity search -------------------
import aiohttp


async def _call_entity_search(user_id: str, keywords: list[str]) -> dict[str, Any]:
    """POST to Entity Search service and return full JSON response."""

    # Base URL of Entity Search service. Use Docker-friendly host if provided, else default.
    broker_url = os.getenv("CONTAINER_BROKER_URL", "http://host.docker.internal:8080")

    # Docker environment detection: replace localhost/127.0.0.1 with host.docker.internal
    if os.path.exists("/.dockerenv") or os.getenv("DOCKER_CONTAINER"):
        if "localhost" in broker_url or "127.0.0.1" in broker_url:
            broker_url = broker_url.replace("localhost", "host.docker.internal")
            broker_url = broker_url.replace("127.0.0.1", "host.docker.internal")
            logger.info(f"[EntitySearch] Docker environment detected: Broker URL translated to {broker_url}")

    url = f"{broker_url}/agent/search/entities"  # Updated to use /agent prefix

    # Fallback: on Linux containers host.docker.internal may not resolve. Replace with localhost.
    if "host.docker.internal" in url:
        import socket
        try:
            socket.gethostbyname("host.docker.internal")
        except socket.gaierror:
            # Name cannot be resolved inside this runtime; use localhost instead.
            url = url.replace("host.docker.internal", "localhost")
            logger.debug(f"[EntitySearch] Replaced host.docker.internal with localhost for URL fallback")
    
    logger.debug(f"[EntitySearch] Starting entity search")
    logger.debug(f"[EntitySearch] Broker URL: {broker_url}")
    logger.debug(f"[EntitySearch] Full URL: {url}")
    logger.debug(f"[EntitySearch] Keywords: {keywords}")
    logger.debug(f"[EntitySearch] User ID: {user_id}")

    # Prepare payload first
    payload = {
        "keywords": keywords[:2],
        "user_id": user_id,
        "min_nodes": 5,
        "max_nodes": 20
    }
    
    # Simple headers - let broker handle routing
    headers = {
        "Content-Type": "application/json"
    }
    
    # Add HMAC authentication headers with Agent ID
    headers = add_hmac_to_request("POST", url, headers=headers, body=payload, include_agent_id=True)
    
    logger.debug(f"[EntitySearch] Request headers: {headers}")
    logger.debug(f"[EntitySearch] Request payload: {payload}")

    async with aiohttp.ClientSession() as session:
        logger.info(f"[EntitySearch] ======== BROKER REQUEST ========")
        logger.info(f"[EntitySearch] POST {url}")
        logger.info(f"[EntitySearch] Headers: {headers}")
        logger.info(f"[EntitySearch] Body: {payload}")
        logger.info(f"[EntitySearch] ================================")
        
        try:
            async with session.post(url, json=payload, headers=headers, timeout=8) as resp:
                logger.debug(f"[EntitySearch] Response status: {resp.status}")
                
                if resp.status != 200:
                    error_text = await resp.text()
                    logger.error(f"[EntitySearch] HTTP error {resp.status}: {error_text}")
                    raise RuntimeError(f"HTTP {resp.status}: {error_text}")
                
                data: Dict[str, Any] = await resp.json()
                logger.debug(f"[EntitySearch] Response data: {data}")
                
                if not data.get("success", False):
                    logger.error(f"[EntitySearch] Service returned failure: {data}")
                    raise RuntimeError(f"Service returned failure: {data}")

                logger.info(
                    f"[EntitySearch] Retrieved {len(data.get('nodes', []))} nodes, "
                    f"matched_entities={len(data.get('matched_entities', []))}"
                )
                return data
        except Exception as e:
            logger.error(f"[EntitySearch] Request failed: {e}", exc_info=True)
            raise


# ------------------- LLM-driven routing -------------------
import json as _json


async def _llm_route_search_and_filter_optimized(user_input: str, chat_context: str = "", fallback_user_id: str | None = None) -> dict[str, Any]:
    """
    FIXED Optimized version: Single LLM call + Entity Broker + LLM-powered filtering
    1. LLM extracts keywords and calls search_entities function
    2. Execute entity search immediately
    3. Use LLM to intelligently filter results (but in same conversation context)
    """

    try:
        from openai import OpenAI  # type: ignore
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError("openai package not installed – required for entity search node") from exc

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in environment")

    client = OpenAI(api_key=api_key)

    # Use the same tool schema as original for compatibility
    tool_schema = {
        "type": "function",
        "function": {
            "name": "search_entities",
            "description": "Query user profile memory nodes by up to two noun keywords.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 2
                    }
                },
                "required": ["keywords"]
            }
        }
    }

    # ------------------- System prompt -------------------
    tmpl_path = Path(__file__).resolve().parent.parent.parent / "templates" / "keyword_extract_system.j2"
    logger.debug(f"[EntitySearch] Looking for template at: {tmpl_path}")
    if tmpl_path.exists():
        try:
            sys_prompt = Template(tmpl_path.read_text(encoding="utf-8")).render(
                user_id=fallback_user_id or "node-user"
            )
        except Exception:
            sys_prompt = tmpl_path.read_text(encoding="utf-8")
    else:
        sys_prompt = (
            "你是\"画像检索助手\"。流程:\n"
            "A) 从用户输入与上下文推断关键词;\n"
            "B) 通过 search_entities 函数检索;\n"
            "C) 过滤 nodes 并输出 {keywords, kept, dropped, rationale} JSON。"
        )
    system_msg = {"role": "system", "content": sys_prompt}

    messages: list[dict[str, Any]] = [system_msg]
    if chat_context:
        messages.extend(_parse_tagged_context(chat_context))
    messages.append({"role": "user", "content": user_input})

    # ---------- Round 1: Get keywords via function call ----------
    logger.debug("[EntitySearch] OPTIMIZED Round 1 - Sending request (tool FORCED: search_entities)")
    resp0 = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        messages=messages,
        tools=[tool_schema],  # AUTO tool choice; model decides whether to call
        temperature=0,
        max_tokens=512,
    )
    
    msg0 = resp0.choices[0].message

    # Process function call and execute entity search
    tool_calls = getattr(msg0, "tool_calls", None) or []
    if not tool_calls:
        logger.warning("[EntitySearch] OPTIMIZED: No tool_calls returned")
        return {"keywords": [], "kept": [], "dropped": [], "rationale": "No function call executed", "profile_summary": ""}

    call = tool_calls[0]
    if call.type != "function" or not getattr(call, "function", None) or call.function.name != "search_entities":
        logger.warning("[EntitySearch] OPTIMIZED: Unexpected function call")
        return {"keywords": [], "kept": [], "dropped": [], "rationale": "Unexpected function call", "profile_summary": ""}

    try:
        args = call.function.arguments
        if isinstance(args, str):
            args = _json.loads(args or "{}")
        elif not isinstance(args, dict):
            args = {}
    except Exception:
        args = {}

    keywords = (args.get("keywords") or [])[:2]
    if not fallback_user_id:
        raise RuntimeError("entity_search_node requires user_id in state; none provided")

    # Execute entity search immediately
    logger.debug(f"[EntitySearch] OPTIMIZED: Executing search with keywords: {keywords}")
    search_resp = await _call_entity_search(fallback_user_id, keywords)

    # 原有 nodes 字段
    nodes: List[str] = search_resp.get("nodes", [])

    # 追加 perception 内容
    perceptions: List[str] = [
        p.get("content", "")
        for ent in search_resp.get("matched_entities", [])
        for p in ent.get("perception", [])
        if p.get("content")
    ]

    # ---------- OPTIMIZATION v2: Same-thread tool message & compact JSON ----------
    # 1. 回写 assistant(tool_calls) ＋ tool(nodes) 消息到原 messages
    # 2. 使用 system 约束 + auto JSON（非 response_format）
    # 3. 分别传递 nodes 和 perceptions，保持数据来源区分

    # 截断处理以减少token消耗
    truncated_nodes = [n[:80] for n in nodes[:10]]  # nodes限制10个，每个80字符
    truncated_perceptions = [p[:80] for p in perceptions[:5]]  # perceptions限制5个，每个80字符

    messages.append({
        "role": "assistant",
        "tool_calls": [{
            "id": call.id,
            "type": "function",
            "function": {
                "name": "search_entities",
                "arguments": _json.dumps({"keywords": keywords}, ensure_ascii=False)
            }
        }]
    })
    messages.append({
        "role": "tool",
        "tool_call_id": call.id,
        "name": "search_entities",
        "content": _json.dumps({
            "nodes": truncated_nodes,
            "perceptions": truncated_perceptions
        }, separators=(",", ":"), ensure_ascii=False)
    })

    # System 约束：只输出 JSON，保留关键字段
    messages.append({
        "role": "system",
        "content": (
            "请基于以上工具消息中给出的 nodes (用户偏好与记忆) 和 perceptions （ASSISTANT自己的偏好与记忆），输出严格 JSON：{keywords, kept_node_indexes, kept_perception_indexes, profile_summary}。\n"
            "• kept_node_indexes: 3–5 个整数（0 开始），表示最相关memory nodes的索引，按相关度排序。\n"
            "• kept_perception_indexes: 1–3 个整数（0 开始），表示最相关perceptions的索引，按相关度排序。\n"
            "• profile_summary: 1–3 句中文（8–60 字），必须：\n"
            "  1) 综合依赖选中的 nodes 和 perceptions 内容；不得凭空想象；\n"
            "  2) 保留关键事件，结论，用户或者Assistant提及的偏好与观点。不得使用\"浓厚兴趣\"\"非常喜欢\"等空洞形容；\n"
            "  3) 不要逐字重复原文，而是抽象总结关键事件、结论或偏好；\n"
            "  4) 若所有indexes都为空，profile_summary 也必须返回空字符串。"
        )
    })

    logger.debug("[EntitySearch] OPTIMIZED v2: Filtering with tool context")
    resp_filter = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        messages=messages,
        temperature=0,
        max_tokens=300  # 缩小上限
    )
    
    filter_content = resp_filter.choices[0].message.content
    try:
        filtered_result = _json.loads(filter_content or "{}")

        filtered_result.setdefault("keywords", keywords)
        kept_node_indexes = filtered_result.get("kept_node_indexes") or []
        kept_perception_indexes = filtered_result.get("kept_perception_indexes") or []

        # Map indexes back to text
        kept_nodes = [truncated_nodes[i] for i in kept_node_indexes if i < len(truncated_nodes)]
        kept_perceptions = [truncated_perceptions[i] for i in kept_perception_indexes if i < len(truncated_perceptions)]
        kept_text = kept_nodes + kept_perceptions  # 合并用于向后兼容

        profile_summary = filtered_result.get("profile_summary", "")

        logger.debug(f"[EntitySearch] OPTIMIZED v2: Filtered {len(kept_nodes)} nodes + {len(kept_perceptions)} perceptions from {len(nodes)} total nodes")

        # Return unified structure
        return {
            "keywords": keywords,
            "kept": kept_text,  # 向后兼容：合并的结果
            "kept_nodes": kept_nodes,  # 新增：分离的nodes
            "kept_perceptions": kept_perceptions,  # 新增：分离的perceptions
            "kept_node_indexes": kept_node_indexes,
            "kept_perception_indexes": kept_perception_indexes,
            "profile_summary": profile_summary,
            "perceptions": perceptions,  # 保留原始perceptions
        }
    except Exception as exc:
        logger.error(f"[EntitySearch] OPTIMIZED v2: JSON parse error: {exc}")
        return {
            "keywords": keywords,
            "kept": truncated_nodes[:3] + truncated_perceptions[:2],  # 向后兼容：合并结果
            "kept_nodes": truncated_nodes[:3],  # 默认取前3个nodes
            "kept_perceptions": truncated_perceptions[:2],  # 默认取前2个perceptions
            "kept_node_indexes": list(range(min(3, len(truncated_nodes)))),
            "kept_perception_indexes": list(range(min(2, len(truncated_perceptions)))),
            "profile_summary": (f"用户对{keywords[0]}表现出关注。" if keywords else ""),
            "perceptions": perceptions,
        }


async def entity_search_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Ego subgraph node: run entity search pipeline and return memories list."""

    logger.info("[EntitySearch] ========== Entity Search Node Started ==========")
    logger.debug(f"[EntitySearch] Input state keys: {list(state.keys())}")
    
    user_input: str = state.get("user_input", "")
    user_id = state.get("user_id", "unknown")
    # optional chat history string (Memory node writes this)
    chat_history: str = state.get("chat_history", "") or state.get("chat_history_long", "") or ""

    # Ensure critical locals are always defined to avoid UnboundLocalError when an early
    # exception occurs before they are assigned in try/except blocks.
    profile_summary: str = ""
    
    logger.info(f"[EntitySearch] User input: {user_input}")
    logger.info(f"[EntitySearch] User ID: {user_id}")
    logger.debug(f"[EntitySearch] Chat history length: {len(chat_history)} chars")

    start_ts = datetime.now()
    try:
        logger.info("[EntitySearch] Starting OPTIMIZED LLM route search and filter")
        result: Dict[str, Any] = await _llm_route_search_and_filter_optimized(user_input, chat_history, state.get("user_id"))
        kept: List[str] = result.get("kept", [])
        keywords: List[str] = result.get("keywords", [])
        profile_summary: str = result.get("profile_summary", "")
        perceptions = result.get("perceptions", [])
        rationale: str = result.get("rationale", "")
        error_msg = None
        
        logger.info(f"[EntitySearch] LLM search completed successfully")
        logger.info(f"[EntitySearch] Keywords extracted: {keywords}")
        logger.info(f"[EntitySearch] Kept {len(kept)} memories")
        logger.debug(f"[EntitySearch] Rationale: {rationale}")
        
    except Exception as exc:  # noqa: BLE001
        kept = []
        keywords = []
        rationale = ""
        profile_summary = ""
        error_msg = str(exc)
        perceptions = []
        logger.error(f"[EntitySearch] LLM search failed: {error_msg}", exc_info=True)

    exec_ms = (datetime.now() - start_ts).total_seconds() * 1000

    # Build performance stub (OpenAI SDK does not expose usage easily here)
    performance = {
        "execution_time_ms": exec_ms,
        "llm_calls": 2,  # Round-1 (keywords) + Round-2 (filter)
        "total_tokens": 0,
        "llm_call_records": [],
    }

    output = {
        "entity_search": {
            "memories": kept,
            "keywords": keywords,
            "profile_summary": profile_summary,
            "execution_time_ms": exec_ms,
            "performance": performance,
            "rationale": rationale,
            "error": error_msg,
            "perceptions": perceptions,
            # 新增：命中标志与原因，供下游模板/路由使用
            "memory_available": bool(kept),
            "memory_reason": (
                "error" if error_msg else ("ok" if kept else "no_memory")
            ),
        },
        # Convenience flat fields for downstream nodes / templates
        "entity_memories": kept,
        "entity_keywords": keywords,
        "entity_perceptions": perceptions,
        "profile_summary": profile_summary,
        # ===== Flat flags (Phase-1 upgrade) =====
        "memory_available": bool(kept),
        "memory_reason": (
            "error" if error_msg else ("ok" if kept else "no_memory")
        ),
    }

    # Console debug and logging
    print(f"🔎 [EntitySearch] done — memories={len(kept)}, exec={exec_ms:.1f}ms")
    logger.info(f"[EntitySearch] Completed — memories={len(kept)}, exec={exec_ms:.1f}ms")
    
    if error_msg:
        print(f"⚠️  [EntitySearch] error: {error_msg}")
        logger.error(f"[EntitySearch] Final error state: {error_msg}")
    
    logger.debug(f"[EntitySearch] Final output: {output}")
    logger.info("[EntitySearch] ========== Entity Search Node Completed ==========")

    return output
