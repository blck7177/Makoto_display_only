from __future__ import annotations

"""
Context Trim Analyzer - 压缩长对话上下文并写回 graph state
"""

import asyncio
import json
import math
import os
import time
import logging
from typing import Any, Dict, List, Tuple, Optional
import re  # add regex module near top
from pathlib import Path
from jinja2 import Environment, FileSystemLoader

from redis import asyncio as aioredis

# ============================
# Logging & Env
# ============================
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger("makoto.persona.context_trim")

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = os.getenv("REDIS_PORT", "6379")
REDIS_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}"

# This file contains the business logic classes and functions for Context Trim

# ============================
# Config (调节可通过环境变量)
# ============================
CTX_TOKENS = int(os.getenv("CTX_TOKENS", "2600"))  # NOTE: currently unused (reserved for future token-budget trimming)
THRESHOLD_TOKENS = int(os.getenv("THRESHOLD_TOKENS", "2200"))  # NOTE: currently unused (no trigger logic yet)
KEEP_RECENT_TURNS = int(os.getenv("KEEP_RECENT_TURNS", "3"))
SUMMARY_COMPRESS_RATIO = float(os.getenv("SUMMARY_COMPRESS_RATIO", "0.22"))
MIN_SUMMARY_TOKENS = int(os.getenv("MIN_SUMMARY_TOKENS", "120"))
MAX_SUMMARY_TOKENS = int(os.getenv("MAX_SUMMARY_TOKENS", "1000"))
LOCK_TTL = int(os.getenv("CTX_TRIM_LOCK_TTL", "30"))
DEFAULT_STATE_TTL = int(os.getenv("GRAPH_STATE_TTL", "3600"))

# ============================
# Redis helpers
# ============================

def get_redis_client():
    return aioredis.from_url(REDIS_URL, decode_responses=True)

async def acquire_lock(redis, key: str, ttl: int) -> bool:
    try:
        return await redis.set(key, "1", nx=True, ex=ttl)
    except Exception as e:
        logger.error(f"Acquire lock failed: {e}")
        return False

async def release_lock(redis, key: str):
    try:
        await redis.delete(key)
    except Exception:
        pass

# ============================
# Token utils
# ============================

# 尽量复用项目里的 tokenizer
try:
    from utils.text_tokenizer import num_tokens_from_string  # type: ignore
except ImportError:
    # 简易 fallback：中文文本 len/2
    def num_tokens_from_string(text: str, model: str | None = None) -> int:  # type: ignore
        if not text:
            return 0
        return max(1, math.ceil(len(text) / 2))


def turns_token_count(turns: List[Dict[str, str]]) -> int:
    return sum(num_tokens_from_string(t.get("content", "")) for t in turns)

# ============================
# Reconstruct dialogue turns
# ============================

def _parse_memory_format(chat_history_long: str) -> List[Dict[str, str]]:
    """解析memory_node生成的chat_history_long格式"""
    turns = []
    # chat_history_long格式: <用户>...</用户>\n<assistant 真琴>...</assistant>
    import re
    
    logger.info(f"[ContextTrim] Parsing chat_history_long: {chat_history_long[:200]}...")
    
    # 使用更强大的正则表达式一次性提取所有对话块
    # 匹配 <用户>内容</用户> 和 <assistant ...>内容</assistant> 模式
    pattern = r'<用户>(.*?)</用户>|<assistant[^>]*>(.*?)</assistant>'
    matches = re.findall(pattern, chat_history_long, re.DOTALL)
    
    for user_content, assistant_content in matches:
        if user_content.strip():
            turns.append({"role": "user", "content": user_content.strip()})
        if assistant_content.strip():
            turns.append({"role": "assistant", "content": assistant_content.strip()})
    
    logger.info(f"[ContextTrim] Parsed {len(turns)} turns from chat_history_long")
    return turns

def build_turns_from_state(state: Dict[str, Any]) -> List[Dict[str, str]]:
    """Construct turns, preferring chat_history_long from MemoryNode first."""
    logger.info(f"[ContextTrim] State keys available: {list(state.keys())[:10]}...")
    
    # 1) try chat_history_long
    if isinstance(state.get("chat_history_long"), str) and state["chat_history_long"].strip():
        logger.info(f"[ContextTrim] Using chat_history_long (length: {len(state['chat_history_long'])})")
        turns = _parse_memory_format(state["chat_history_long"])
    else:
        logger.info(f"[ContextTrim] No chat_history_long, trying fallback methods")
        turns = []

    # 2) fallback to messages / conversations if parsing failed
    if not turns:
        if isinstance(state.get("messages"), list):
            for m in state["messages"]:
                role = m.get("role") or m.get("speaker")
                content = m.get("content") or m.get("text")
                if role and content:
                    turns.append({"role": role, "content": content})
        else:
            convs = (
                state.get("memory_retrieval_node", {})
                .get("memory", {})
                .get("conversations", [])
            )
            for c in convs:
                if u := c.get("user_input"):
                    turns.append({"role": "user", "content": u})
                if a := c.get("response"):
                    turns.append({"role": "assistant", "content": a})
            if not turns and state.get("chat_history"):
                turns.append({"role": "assistant", "content": state["chat_history"]})

    # 3) append current turn
    if state.get("user_input"):
        turns.append({"role": "user", "content": state["user_input"]})
    if state.get("ego_node", {}).get("response_text"):
        turns.append({"role": "assistant", "content": state["ego_node"]["response_text"]})
    return turns

# ============================
# Slice decision helpers (fixed oldest 6 rounds)
# ============================

FIXED_TRIM_ROUNDS = 11  # oldest 6 rounds

def decide_slice(
    turns: List[Dict[str, str]],
    ctx_budget: int,
    keep_recent_turns: int,
    compress_ratio: float,
) -> Tuple[List[Dict[str, str]], int, int]:
    """Return the oldest FIXED_TRIM_ROUNDS rounds (2 msgs each)."""
    total_rounds = len(turns) // 2  # each round has 2 msgs
    if total_rounds <= FIXED_TRIM_ROUNDS + keep_recent_turns:
        return [], -1, -1
    # slice first N rounds (messages)
    msgs_to_remove = FIXED_TRIM_ROUNDS * 2
    slice_turns = turns[:msgs_to_remove]
    return slice_turns, 0, msgs_to_remove - 1


def calc_summary_target_tokens(replaced_tokens: int, ratio: float) -> int:
    raw = math.ceil(replaced_tokens * ratio)
    return max(MIN_SUMMARY_TOKENS, min(MAX_SUMMARY_TOKENS, raw))

# ============================
# LLM summarization
# ============================

# Template env - 修正路径，templates 在项目根目录
_TEMPLATE_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
_TEMPLATE_ENV = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)), autoescape=False)
_SUMMARY_TPL = _TEMPLATE_ENV.get_template("context_trim_summary.j2")

# modify summarize_slice_with_llm to use template
async def summarize_slice_with_llm(slice_turns: List[Dict[str, str]], target_tokens: int, execution_id: str = None, user_id: str = None) -> str:
    try:
        from utils.llm_client import send_llm_request_async
        from utils.llm_config import get_llm_config
    except ImportError:
        logger.warning("LLM utils missing, fallback summarization")
        send_llm_request_async = None  # type: ignore

    dialogue = "\n".join(
        f"[{'用户' if t['role']=='user' else '真琴'}] {t['content']}" for t in slice_turns
    )

    prompt = _SUMMARY_TPL.render(target_tokens=target_tokens, dialogue=dialogue)

    if send_llm_request_async is None:
        bullets = [f"- ({'U' if t['role']=='user' else 'A'}) {t['content'][:80]}..." for t in slice_turns[:8]]
        return "\n".join(bullets)

    cfg = get_llm_config("context_trim")
    # Uncapped output: do not set max_tokens
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "model": cfg["model"],
        "temperature": 0.3,
    }
    if cfg["provider"] == "qwen":
        payload["thinking"] = False

    # Prefer JSON mode if provider supports it
    try:
        # some providers support response_format
        payload.setdefault("response_format", {"type": "json_object"})
    except Exception:
        pass

    resp = await send_llm_request_async(
        payload=payload,
        provider=cfg["provider"],
        api_key=cfg["api_key"],
        stream=False,
        task_id=execution_id,           # 添加 task_id
        user_id=user_id,                # 添加 user_id
        request_type="worker-context_trim"  # 标准化 request_type
    )
    return (resp.content or "").strip()

# ============================
# Write back to graph state
# ============================

async def write_chat_summary(
    redis,
    user_id: str,
    execution_id: str,
    summary_text: str,
):
    """Append or set chat_summary field in graph state."""
    state_key = f"graph:{user_id}:{execution_id}"
    ttl = await redis.ttl(state_key)
    raw = await redis.get(state_key)
    state = json.loads(raw) if raw else {}

    buf = state.get("chat_summary", [])
    if not isinstance(buf, list):
        buf = []
    buf.append({
        "summary": summary_text,
        "timestamp": int(time.time())
    })
    state["chat_summary"] = buf

    await redis.set(state_key, json.dumps(state))
    await redis.expire(state_key, ttl if ttl and ttl > 0 else DEFAULT_STATE_TTL)

# ============================
# Context Trim Analyzer Class
# ============================

class ContextTrimAnalyzer:
    """Context Trim 分析执行器"""
    
    def __init__(self):
        self.redis = None
        self.performance_data = {}  # 收集所有LLM调用的性能数据
        
    async def initialize(self):
        """初始化连接"""
        self.redis = get_redis_client()
    
    async def get_state_from_redis(self, user_id: str, execution_id: str) -> Dict[str, Any]:
        """从 Redis 获取当前状态"""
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
    
    async def save_summary_to_graph(self, user_id: str, execution_id: str, summary_data: Dict[str, Any]):
        """保存摘要结果到 Graph State (与其他worker一致)"""
        try:
            state_key = f"graph:{user_id}:{execution_id}"
            logger.info(f"📝 Saving context summary to key: {state_key}")
            
            # 获取现有 state
            state_data = await self.redis.get(state_key)
            if state_data:
                state = json.loads(state_data)
                logger.info(f"📊 Current state has {len(state)} keys")
            else:
                state = {}
                logger.warning(f"⚠️ No existing state found for {state_key}, creating new")
            
            # 更新状态中的 context_summary 字段
            context_summary_data = {
                "summary": summary_data,
                "performance": self.performance_data,
                "last_updated": time.time()
            }
            
            state["context_summary"] = context_summary_data
            
            # 保存回 Redis (保持与其他worker一致的 TTL)
            result = await self.redis.set(state_key, json.dumps(state), ex=3600)  # 1小时TTL
            logger.info(f"💾 Context summary saved to graph state: {result}")
            
            # 验证写入
            verify_data = await self.redis.get(state_key)
            if verify_data:
                verify_state = json.loads(verify_data)
                if "context_summary" in verify_state:
                    logger.info(f"✅ Verified: Context summary successfully written to graph state")
                else:
                    logger.error(f"❌ Verification failed: Context summary field not found after write")
            else:
                logger.error(f"❌ Verification failed: Key {state_key} not found after write")
                
        except Exception as e:
            logger.error(f"Failed to save context summary to graph: {e}", exc_info=True)

    async def execute_context_trim(self, user_id: str, execution_id: str, session_id: str):
        """执行完整的上下文压缩流程"""
        try:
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
            
            # 获取锁防止并发执行
            lock_key = f"lock:context_trim:{user_id}:{execution_id}"
            if not await acquire_lock(self.redis, lock_key, LOCK_TTL):
                logger.info("[ContextTrim] Skip: locked")
                return {"success": False, "reason": "locked"}

            try:
                # 构建对话轮次
                turns = build_turns_from_state(state)
                logger.info(f"[ContextTrim] Built {len(turns)} turns from state")
                logger.info(f"[ContextTrim] Sample turns: {turns[:4] if turns else 'None'}")
                
                if len(turns) <= KEEP_RECENT_TURNS:
                    logger.info(f"[ContextTrim] Too few turns ({len(turns)} <= {KEEP_RECENT_TURNS}), skipping")
                    return {"success": True, "skipped": "few_turns"}

                # 决定要压缩的片段
                slice_turns, s_idx, e_idx = decide_slice(
                    turns, CTX_TOKENS, KEEP_RECENT_TURNS, SUMMARY_COMPRESS_RATIO
                )
                if not slice_turns:
                    return {"success": True, "skipped": "under_budget"}

                # 计算摘要目标长度
                replaced_tokens = turns_token_count(slice_turns)
                target = calc_summary_target_tokens(replaced_tokens, SUMMARY_COMPRESS_RATIO)
                
                # 记录性能数据开始时间
                start_time = time.time()
                
                # 使用LLM生成摘要
                summary = await summarize_slice_with_llm(slice_turns, target, execution_id, user_id)
                
                # 记录性能数据
                self.performance_data["context_trim"] = {
                    "latency": time.time() - start_time,
                    "replaced_tokens": replaced_tokens,
                    "target_tokens": target,
                    "summary_tokens": num_tokens_from_string(summary),
                    "timestamp": time.time()
                }

                # 解析与保存摘要为结构化字段
                cleaned = summary.strip()
                if cleaned.startswith("```"):
                    # strip markdown fences
                    first_nl = cleaned.find("\n")
                    if first_nl != -1 and cleaned.endswith("```"):
                        cleaned = cleaned[first_nl + 1 : -3].strip()

                parsed_summary_text = cleaned
                key_points: List[str] = []
                open_topics: List[str] = []
                try:
                    parsed = json.loads(cleaned)
                    if isinstance(parsed, dict):
                        parsed_summary_text = parsed.get("summary_text", cleaned)
                        key_points = parsed.get("key_points", []) or []
                        open_topics = parsed.get("open_topics", []) or []
                except Exception:
                    pass

                summary_data = {
                    "summary_text": parsed_summary_text,
                    "key_points": key_points,
                    "open_topics": open_topics,
                    "replaced_tokens": replaced_tokens,
                    "summary_tokens": num_tokens_from_string(parsed_summary_text),
                    "slice_range": [s_idx, e_idx] if s_idx >= 0 else None
                }

                await self.save_summary_to_graph(user_id, execution_id, summary_data)

                # 确保 Redis 连接正确关闭
                if self.redis:
                    await self.redis.close()
                    await asyncio.sleep(0.1)

                return {
                    "success": True, 
                    "summary_tokens": num_tokens_from_string(summary),
                    "replaced_tokens": replaced_tokens,
                    "performance": self.performance_data
                }
            finally:
                await release_lock(self.redis, lock_key)
                
        except Exception as e:
            logger.error(f"Context trim execution failed: {e}", exc_info=True)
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

