# graph_worker/nodes/vision_caption_node.py
"""
Vision Caption Node - 基于 base64 图像生成文字描述（与 entity_search 并行）
输入：state.image_description (base64 或 data URL)
输出：顶层 image_caption (str) + 嵌套 vision_caption (含性能与模型信息)
"""

import os
import time
from typing import Dict, Any, TypedDict, Optional
from datetime import datetime
import logging
from pathlib import Path
from jinja2 import Environment, FileSystemLoader

# 复用 v5 LLM 客户端与配置
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
try:
    from utils.llm_client import send_llm_request_async, LLMResponse
    from utils.llm_config import get_llm_config
except ImportError:
    send_llm_request_async = None  # type: ignore
    get_llm_config = None          # type: ignore
    LLMResponse = None             # type: ignore

# Configure logging
logger = logging.getLogger(__name__)


class LLMCallRecord(TypedDict):
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    timestamp: str


class NodePerformance(TypedDict):
    execution_time_ms: float
    llm_calls: int
    total_tokens: int
    llm_call_records: list[LLMCallRecord]


class VisionCaptionNodeOutput(TypedDict, total=False):
    image_caption: str
    has_image: bool
    model: str
    provider: str
    execution_time_ms: float
    performance: NodePerformance


# ===========================
# Load Jinja2 template
# ===========================
_TEMPLATE_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
_TEMPLATE_ENV = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)), autoescape=False)
try:
    _VISION_TPL = _TEMPLATE_ENV.get_template("vision_caption.j2")
except Exception as e:
    print(f"⚠️ Failed to load vision_caption template: {e}")
    _VISION_TPL = None


def _ensure_data_url(img: str) -> Optional[str]:
    """将裸 base64 安全包装成 data URL；非法输入返回 None。"""
    if not isinstance(img, str) or not img.strip():
        return None
    s = img.strip()
    # 已经是 data: 则直接返回
    if s.startswith("data:image/"):
        return s
    # 粗略判断是否可能是 base64
    # 注意：不过度严格，交给模型容错
    return f"data:image/jpeg;base64,{s}"


async def vision_caption_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    读取 state.image_description，生成图片描述文本。
    - 无图：返回 {}
    - 失败：返回 {}（不影响其他分支）
    """
    logger.info("[VisionCaption] ========== Vision Caption Node Started ==========")
    start = time.perf_counter()
    image_raw = state.get("image_description")
    # 显眼可见：节点是否被调度、图像字段的类型与预览
    try:
        _is_list = isinstance(image_raw, list)
        _preview_src = (image_raw[0] if (_is_list and image_raw) else image_raw)
        _preview = (_preview_src[:80] + "…") if isinstance(_preview_src, str) and len(_preview_src) > 80 else (_preview_src or "")
        print(f"[VisionCaption] node scheduled; has_image={bool(image_raw)}; type={type(image_raw).__name__}; is_list={_is_list}; preview={( _preview if isinstance(_preview, str) else str(type(_preview)) )}")
    except Exception as _e:
        print(f"[VisionCaption] node scheduled; has_image={bool(image_raw)}; type={type(image_raw).__name__}; preview=<error:{_e}>")
    logger.debug(f"[VisionCaption] Input state keys: {list(state.keys())}")
    logger.debug(f"[VisionCaption] image_description present: {bool(image_raw)}, type: {type(image_raw).__name__ if image_raw else 'None'}")

    # 兼容多图：若为列表，选择第一项非空字符串；否则使用原始字符串
    image_src: Optional[str] = None
    if isinstance(image_raw, list):
        for _item in image_raw:
            if isinstance(_item, str) and _item.strip():
                image_src = _item
                break
    elif isinstance(image_raw, str):
        image_src = image_raw

    data_url = _ensure_data_url(image_src) if image_src else None

    # 无图片：跳过
    if not data_url:
        logger.info("[VisionCaption] No valid image data, skipping")
        logger.info("[VisionCaption] ========== Vision Caption Node Completed (No Image) ==========")
        return {}

    # 默认配置：优先 vision_caption，回退到 response
    model_name = "unknown"
    provider = "unknown"
    llm_call_records: list[LLMCallRecord] = []
    total_tokens = 0

    try:
        if send_llm_request_async and get_llm_config:
            cfg_key = "vision_caption"
            try:
                llm_cfg = get_llm_config(cfg_key)
                logger.debug(f"[VisionCaption] Using config key: {cfg_key}")
            except Exception:
                llm_cfg = get_llm_config("response")  # 回退
                logger.warning(f"[VisionCaption] Config '{cfg_key}' not found, falling back to 'response'")
            model_name = llm_cfg["model"]
            provider = llm_cfg["provider"]
            logger.info(f"[VisionCaption] Using model: {model_name} (provider: {provider})")

            # 参考 vision_test/test_gpt4o_vision.py 的 method2.step1
            # 按 ego_rational_node 的方式提取并渲染 chat_history 与 user_input
            chat_history = state.get("chat_history", "")
            user_input = state.get("user_input", "")
            # Build system content from template (fallback to default string on failure)
            try:
                if _VISION_TPL is not None:
                    system_content = _VISION_TPL.render(chat_history=chat_history, user_input=user_input)
                else:
                    system_content = "你是一个多模态助手。请基于图像客观描述要点，避免臆测。"
            except Exception as _tpl_e:
                print(f"⚠️ [VisionCaption] Template render failed: {_tpl_e}")
                system_content = "你是一个多模态助手。请基于图像客观描述要点，避免臆测。"

            messages = [
                {
                    "role": "system",
                    "content": system_content
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "请描述这张图片的内容，并按'感知→校验→作答'输出。"},
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url, "detail": "high"}
                        }
                    ]
                }
            ]

            # 控制输出长度，保证鲁棒
            payload = {
                "model": model_name,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": 250,
            }

            logger.debug(f"[VisionCaption] Sending vision request to LLM...")
            llm_start = datetime.now()
            resp: LLMResponse = await send_llm_request_async(
                payload=payload,
                provider=provider,
                api_key=llm_cfg["api_key"],
                stream=False,
                task_id=state.get("_execution_id"),
                user_id=state.get("user_id"),
                request_type="graph-vision_caption",
            )

            latency_ms = (datetime.now() - llm_start).total_seconds() * 1000
            logger.debug(f"[VisionCaption] LLM response received in {latency_ms:.1f}ms")
            record: LLMCallRecord = {
                "model": model_name,
                "provider": provider,
                "prompt_tokens": resp.usage.get("input_tokens", 0),
                "completion_tokens": resp.usage.get("output_tokens", 0),
                "total_tokens": resp.usage.get("total_tokens", 0),
                "latency_ms": latency_ms,
                "timestamp": llm_start.isoformat(),
            }
            llm_call_records.append(record)
            total_tokens = record["total_tokens"]

            caption = (resp.content or "").strip()
            logger.debug(f"[VisionCaption] Generated caption length: {len(caption)} chars")
        else:
            # 无 LLM 客户端：安全降级
            logger.warning("[VisionCaption] No LLM client available, skipping")
            caption = ""

        if not caption:
            # 空输出：不写任何字段，避免污染 state
            logger.warning("[VisionCaption] Empty caption received, skipping")
            return {}

        exec_ms = (time.perf_counter() - start) * 1000.0
        node_output: VisionCaptionNodeOutput = {
            "image_caption": caption,
            "has_image": True,
            "model": model_name,
            "provider": provider,
            "execution_time_ms": exec_ms,
            "performance": {
                "execution_time_ms": exec_ms,
                "llm_calls": 1 if llm_call_records else 0,
                "total_tokens": total_tokens,
                "llm_call_records": llm_call_records,
            },
        }

        logger.info(f"[VisionCaption] ✅ Caption generated successfully - {len(caption)} chars, {exec_ms:.1f}ms")
        logger.info(f"[VisionCaption] Completed - tokens={total_tokens}, exec={exec_ms:.1f}ms")
        logger.info("[VisionCaption] ========== Vision Caption Node Completed ==========")
        
        # 与其他节点对齐：既返回嵌套结构，又下沉扁平字段
        return {
            "vision_caption": node_output,
            "image_caption": caption,
        }

    except Exception as e:
        # 失败：保持图继续流转
        logger.error(f"[VisionCaption] ❌ Failed with error: {e}", exc_info=True)
        logger.info("[VisionCaption] ========== Vision Caption Node Completed (Error) ==========")
        return {}