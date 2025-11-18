"""
TTS task for Podcast Service - 专门用于播客服务的TTS任务
独立于主TTS服务，可以自由修改而不影响graph端

与tts.py的主要区别：
1. 修复GPT-SoVITS返回的损坏WAV header
2. 优化用于音频合并的参数
"""
from typing import Dict, Optional, Tuple, List
import os
import time
import base64
import httpx
import asyncio
import re
import logging
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from ..task_registry import task_registry

# Setup logger
logger = logging.getLogger(__name__)


# --- Sentence Splitter for breaking text into sentences ----------------------
class SentenceSplitter:
    """Accumulate text and split into sentences for TTS processing."""
    
    # Sentence-ending punctuation
    _SENT_SPLIT = re.compile(r"[。！？!?…\n]")
    
    # Text cleaning patterns
    _ELLIPSIS = re.compile(r"…{2,}")
    _DUP_PERIOD = re.compile(r"。{2,}")
    _DUP_QM = re.compile(r"[?？]{2,}")
    _DUP_EM = re.compile(r"[!！]{2,}")
    _DUP_COMMA = re.compile(r"[,，]{2,}")
    _LEADING_PUNCT = re.compile(r"^[。！？!?…，,]+")
    
    def __init__(self, min_chars: int = 60):
        self.min_chars = min_chars
        self._buf = []
        
    def split(self, text: str) -> List[str]:
        """Split text into sentences."""
        sentences = []
        current = []
        
        for char in text:
            current.append(char)
            
            if self._SENT_SPLIT.search(char):
                sentence = self._clean_text("".join(current))
                char_len = len(re.sub(r"\s", "", sentence))
                
                if char_len >= self.min_chars:
                    sentences.append(sentence)
                    current = []
                    
        # Handle remaining text
        if current:
            sentence = self._clean_text("".join(current))
            if sentence:
                sentences.append(sentence)
                
        return sentences
    
    @classmethod
    def _clean_text(cls, s: str) -> str:
        """Clean and normalize text for TTS."""
        x = s.strip().strip('"\'\`')
        x = cls._ELLIPSIS.sub("…", x)
        x = cls._DUP_PERIOD.sub("。", x)
        x = cls._DUP_QM.sub("？", x)
        x = cls._DUP_EM.sub("！", x)
        x = cls._DUP_COMMA.sub("，", x)
        x = cls._LEADING_PUNCT.sub("", x)
        x = re.sub(r"\s+", " ", x)
        return x




# --- Makoto Provider Backend --------------------------------------------------
class MakotoProviderBackend:
    """Makoto Provider 统一 API 后端，用于 TTS 合成"""

    def __init__(
        self,
        base_url: str = "http://192.168.0.109:9003",
        model: str = "gpt-sovits",
        voice: str = "makoto",
        timeout: int = 30,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.voice = voice
        self.timeout = timeout

        # 创建 HTTP 客户端
        limits = httpx.Limits(max_connections=20, max_keepalive_connections=10)
        self.client = httpx.AsyncClient(timeout=timeout, limits=limits)

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=6),
        reraise=True,
        retry=retry_if_exception_type(Exception),
    )
    async def synth(self, text: str) -> Tuple[bytes, float]:
        """
        合成文本为音频

        Args:
            text: 要合成的文本

        Returns:
            (mp3_bytes, latency_ms) 元组
        """
        url = f"{self.base_url}/api/v1/audio/speech/mp3"

        # 构建请求体
        payload = {
            "input": text,
            "model": self.model,
            "voice": self.voice
        }

        # 调试日志
        logger.info(f"[Makoto TTS] 请求 URL: {url}")
        logger.info(f"[Makoto TTS] 请求参数: {payload}")

        t0 = time.perf_counter()

        # 发送 POST 请求
        resp = await self.client.post(
            url,
            json=payload,
            headers={"Content-Type": "application/json"}
        )

        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0

        # 错误处理
        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            raise RuntimeError(f"Provider API 暂时错误 {resp.status_code}: {resp.text[:200]!r}")
        resp.raise_for_status()

        logger.info(f"[Makoto TTS] 响应状态: {resp.status_code}, 延迟: {latency_ms:.2f}ms")

        # 解析 JSON 响应并提取 MP3 数据
        try:
            response_data = resp.json()

            # Provider 返回格式: {"test_info": {...}, "test_cases": [{"audio": {"base64_mp3": "..."}}]}
            if "test_cases" in response_data and len(response_data["test_cases"]) > 0:
                test_case = response_data["test_cases"][0]
                audio_obj = test_case.get("audio", {})
                audio_b64 = audio_obj.get("base64_mp3", "")

                if not audio_b64:
                    raise ValueError("Response does not contain base64_mp3 data")

                # 解码 Base64 MP3 数据
                import base64 as b64
                mp3_bytes = b64.b64decode(audio_b64)

                logger.info(f"[Makoto TTS] 提取 MP3 数据: {len(mp3_bytes)} 字节")
                return mp3_bytes, latency_ms
            else:
                raise ValueError("Response missing test_cases array")

        except Exception as e:
            logger.error(f"[Makoto TTS] JSON 解析失败: {e}, 尝试直接返回二进制数据")
            # 回退: 如果 JSON 解析失败，尝试直接返回内容
            return resp.content, latency_ms

    async def aclose(self):
        """关闭 HTTP 客户端"""
        await self.client.aclose()




# --- Factory functions to build backends from environment ---------------------


def build_tts_from_env():
    """Factory: 创建 Makoto Provider TTS 后端"""
    # 从环境变量读取配置
    base_url = os.getenv("MAKOTO_PROVIDER_URL", "http://192.168.0.109:9003").strip()
    model = os.getenv("TTS_MODEL", "gpt-sovits").strip()
    voice = os.getenv("TTS_VOICE", "makoto").strip()
    timeout = int(os.getenv("TTS_TIMEOUT", "30"))

    logger.info(f"[TTS Factory] 创建 Makoto Provider 后端")
    logger.info(f"  - URL: {base_url}")
    logger.info(f"  - Model: {model}")
    logger.info(f"  - Voice: {voice}")

    return MakotoProviderBackend(
        base_url=base_url,
        model=model,
        voice=voice,
        timeout=timeout
    )


# --- Main TTS Task Registration -----------------------------------------------
@task_registry.register(
    name="tts_podcast",
    description="将文本转换为语音(Podcast专用TTS)",
    category="audio",
    parameters={
        'text': {
            'type': 'str',
            'required': True,
            'description': '要转换为语音的文本',
            'example': '你好，我是AI助手'
        },
        'backend': {
            'type': 'str',
            'required': False,
            'default': 'cosy',
            'description': 'TTS后端类型: cosy或sovits',
            'example': 'cosy'
        },
        'speaker': {
            'type': 'str',
            'required': False,
            'default': 'anna',
            'description': '说话人声音(仅CosyVoice2)',
            'example': 'anna'
        },
        'format': {
            'type': 'str',
            'required': False,
            'default': 'wav',
            'description': '音频格式: wav, pcm, mp3等',
            'example': 'wav'
        },
        'speed': {
            'type': 'float',
            'required': False,
            'default': 1.0,
            'min': 0.5,
            'max': 2.0,
            'description': '语速(0.5-2.0)',
            'example': 1.0
        },
        'split_sentences': {
            'type': 'bool',
            'required': False,
            'default': False,
            'description': '是否分句处理长文本',
            'example': False
        },
        'stream_to_redis': {
            'type': 'bool',
            'required': False,
            'default': True,
            'description': '是否将音频流推送到Redis (用于实时播放)',
            'example': True
        }
    },
    returns={
        'type': 'dict',
        'description': '包含音频数据和元信息'
    },
    examples=[
        {
            'input': {'text': '你好世界', 'backend': 'cosy'},
            'output': {'audio': 'base64_encoded_audio', 'format': 'wav', 'duration_ms': 1500}
        },
        {
            'input': {'text': '这是一段测试文本。请分句处理。', 'split_sentences': True},
            'output': {'sentences': [{'text': '这是一段测试文本。', 'audio': 'base64_audio1'}, 
                                     {'text': '请分句处理。', 'audio': 'base64_audio2'}]}
        }
    ],
    tags=['tts', 'audio', 'synthesis'],
    version='1.0.0',
    author='system'
)
async def tts_podcast(
    text: str,
    backend: str = 'cosy',
    speaker: str = 'anna',
    format: str = 'wav',
    speed: float = 1.0,
    split_sentences: bool = False,
    # 新增参数用于音频流推送
    execution_id: str = None,
    sentence_index: int = None,
    user_id: str = None,
    response_id: str = None,  # 新增：响应ID用于关联文本流
    stream_to_redis: bool = False  # Podcast默认不推送到Redis
) -> Dict:
    """
    将文本转换为语音（Podcast专用版本）。
    
    Args:
        text: 要转换的文本
        backend: TTS后端 ('cosy' 或 'sovits')
        speaker: 说话人声音
        format: 输出音频格式
        speed: 语速倍率
        split_sentences: 是否分句处理
    
    Returns:
        包含音频数据的字典
    """
    
    # 创建TTS后端实例 - 使用工厂函数以确保参数正确处理
    try:
        # 临时设置环境变量以传递参数
        os.environ["TTS_BACKEND"] = backend
        os.environ["MEDIA_TYPE"] = format
        
        # 使用统一的工厂函数创建后端
        tts_backend = build_tts_from_env()
        
        # 如果是CosyVoice2，覆盖一些参数
        if hasattr(tts_backend, 'speaker') and backend.lower() not in ('sovits', 'gpt-sovits'):
            tts_backend.speaker = speaker
            tts_backend.speed = speed
            
    except Exception as e:
        return {"error": f"创建TTS后端失败: {str(e)}"}
    
    try:
        if split_sentences:
            # 分句处理模式
            splitter = SentenceSplitter(min_chars=int(os.getenv("MIN_SENT_CHARS", "60")))
            sentences = splitter.split(text)
            
            results = []
            total_duration = 0
            
            for sentence in sentences:
                if not sentence.strip():
                    continue
                    
                audio_bytes, latency_ms = await tts_backend.synth(sentence)
                audio_b64 = base64.b64encode(audio_bytes).decode('ascii')
                
                results.append({
                    'text': sentence,
                    'audio': audio_b64,
                    'latency_ms': latency_ms
                })
                total_duration += latency_ms
            
            return {
                'sentences': results,
                'total_duration_ms': total_duration,
                'format': format,
                'backend': backend
            }
        else:
            # 单句处理模式
            audio_bytes, latency_ms = await tts_backend.synth(text)
            audio_b64 = base64.b64encode(audio_bytes).decode('ascii')
            
            result = {
                'audio': audio_b64,
                'format': 'mp3',  # 固定为 mp3
                'duration_ms': latency_ms,
                'backend': backend,
                'text': text
            }
            
            # 如果提供了execution_id，发布音频流事件序列
            if execution_id and user_id and stream_to_redis:
                try:
                    import redis.asyncio as redis
                    import json
                    from datetime import datetime
                    
                    redis_client = await redis.from_url(
                        os.getenv("REDIS_URL", "redis://localhost:6379/0"),
                        decode_responses=False
                    )
                    
                    channel = f"graph:{user_id}:{execution_id}:audio_stream"
                    timestamp = datetime.now().isoformat()
                    
                    # Ensure sentence_index is never None
                    safe_sentence_index = sentence_index if sentence_index is not None else 0
                    
                    # 1. 发送 audio_init
                    init_event = {
                        'type': 'audio_init',
                        'sentence_index': safe_sentence_index,
                        'response_id': response_id,
                        'format': format,
                        'sample_rate': 24000,  # GPT-SoVITS default
                        'timestamp': timestamp
                    }
                    await redis_client.publish(channel, json.dumps(init_event))
                    logger.info(f"🔊 Published audio_init for sentence #{safe_sentence_index}, response_id: {response_id}")
                    
                    # 2. 发送 audio_chunk (可以分块发送大音频，但这里简单起见发送一个chunk)
                    chunk_event = {
                        'type': 'audio_chunk',
                        'sentence_index': safe_sentence_index,
                        'response_id': response_id,
                        'audio_data': audio_b64,
                        'timestamp': timestamp
                    }
                    await redis_client.publish(channel, json.dumps(chunk_event))
                    logger.info(f"🔊 Published audio_chunk for sentence #{safe_sentence_index}")
                    
                    # 3. 发送 audio_end
                    end_event = {
                        'type': 'audio_end',
                        'sentence_index': safe_sentence_index,
                        'response_id': response_id,
                        'duration_ms': latency_ms,
                        'timestamp': timestamp
                    }
                    await redis_client.publish(channel, json.dumps(end_event))
                    logger.info(f"🔊 Published audio_end for sentence #{safe_sentence_index}")
                    
                    await redis_client.close()
                    
                except Exception as e:
                    logger.error(f"Failed to publish audio stream: {e}")
            
            return result
            
    except Exception as e:
        return {"error": f"TTS合成失败: {str(e)}"}
    finally:
        await tts_backend.aclose()