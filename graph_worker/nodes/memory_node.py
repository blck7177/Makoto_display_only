"""
Memory Retrieval Node
负责从多个数据源获取用户记忆和上下文信息
"""

import asyncio
import aiohttp
import json
import os
import logging
from datetime import datetime
from typing import Dict, List, Any, TypedDict, Optional
from enum import Enum
from utils.hmac_auth import add_hmac_to_request

# Setup logger
logger = logging.getLogger(__name__)

# 新增: 从环境变量读取助手昵称，默认"真琴"
AGENT_NICKNAME = os.getenv("AGENT_NICK_NAME", "真琴")


# ===========================
# State定义 - 本节点专用
# ===========================

class MemoryNodeInput(TypedDict):
    """Memory节点的输入state"""
    # 必需字段
    user_id: str
    user_input: str
    voice_response: bool
    
    # 可选字段
    image_description: Optional[str]
    mental_state: Optional[Dict[str, Any]]
    channels: Optional[List[str]]
    recent_ctx_tokens: Optional[int]


class ConversationRecord(TypedDict):
    """对话记录结构"""
    conversation_id: str
    user_input: str
    response: str
    timestamp: str
    turn_index: int
    audio_metadata: Optional[Dict[str, Any]]


class UserProfile(TypedDict):
    """用户画像结构"""
    profile_data: Dict[str, Any]
    success: bool
    message: str


class HotReloadMemory(TypedDict):
    """热重载记忆结构"""
    summary: str
    generated_at: str
    node_count: int
    keywords: List[str]
    success: bool


class MemoryMetadata(TypedDict):
    """记忆元数据"""
    retrieval_timestamp: str
    data_sources: List[str]
    retrieval_time_ms: float
    errors: List[str]


class RetrievedMemories(TypedDict):
    """检索到的记忆集合"""
    conversations: List[ConversationRecord]
    user_profile: Optional[UserProfile]
    hot_reload_memory: Optional[HotReloadMemory]
    metadata: MemoryMetadata


class NodePerformance(TypedDict):
    """节点性能指标"""
    execution_time_ms: float
    data_sources_accessed: List[str]
    total_items_retrieved: int


class NodeError(TypedDict):
    """节点错误信息"""
    has_error: bool
    error_message: Optional[str]
    failed_operations: Optional[List[str]]


class MemoryNodeOutput(TypedDict):
    """Memory节点的标准输出格式"""
    memory: RetrievedMemories  # 实际的记忆数据
    performance: NodePerformance  # 性能指标
    error: NodeError  # 错误信息


# ===========================
# Memory节点实现
# ===========================

class MemoryRetrievalNode:
    """
    记忆检索节点
    从Broker路由获取所有记忆相关数据
    """
    
    def __init__(self, broker_url: str = None):
        # Use environment variable or default
        self.broker_url = broker_url or os.getenv("CONTAINER_BROKER_URL", "http://localhost:8080")
        
        # Docker environment detection and URL translation
        if os.path.exists("/.dockerenv") or os.getenv("DOCKER_CONTAINER"):
            if "localhost" in self.broker_url or "127.0.0.1" in self.broker_url:
                self.broker_url = self.broker_url.replace("localhost", "host.docker.internal")
                self.broker_url = self.broker_url.replace("127.0.0.1", "host.docker.internal")
                logger.info(f"Docker environment detected: Broker URL translated to {self.broker_url}")
        
        self.session = None
    
    async def __aenter__(self):
        """异步上下文管理器入口"""
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        if self.session:
            await self.session.close()
    
    async def execute(self, state: MemoryNodeInput) -> Dict[str, Any]:
        """
        执行记忆检索

        重要：本函数不修改输入的state，只返回新的数据

        Args:
            state: 输入状态（只读）

        Returns:
            Dict: 标准节点输出格式 {memory_retrieval_node: {memory, performance, error}}
        """
        # Debug: Check state at memory node
        print(f"🧠 [memory_node] State keys: {list(state.keys())}")
        print(f"🧠 [memory_node] conversation_id: {state.get('conversation_id')}")
        print(f"🧠 [memory_node] execution_id: {state.get('execution_id')}")

        # 提取需要的参数
        user_id = state["user_id"]
        user_input = state.get("user_input", "")
        voice_response = state.get("voice_response", False)
        image_description = state.get("image_description", None)

        # 记录开始时间
        start_time = datetime.now()
        
        # 初始化结果结构
        retrieved_memories: RetrievedMemories = {
            "conversations": [],
            "user_profile": None,
            "hot_reload_memory": None,
            "metadata": {
                "retrieval_timestamp": datetime.now().isoformat(),
                "data_sources": [],
                "retrieval_time_ms": 0.0,
                "errors": []
            }
        }
        
        # 错误收集
        errors = []
        failed_operations = []
        
        # 如果没有session，创建一个
        if not self.session:
            self.session = aiohttp.ClientSession()
        
        # 并行获取所有数据源
        tasks = [
            self._get_conversations(user_id),
            self._get_profile(user_id),
            self._get_hot_reload(user_id)
        ]
        
        # 并行执行
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理结果
        total_items = 0
        for idx, result in enumerate(results):
            if isinstance(result, Exception):
                error_msg = str(result)
                retrieved_memories["metadata"]["errors"].append(error_msg)
                errors.append(error_msg)
                
                if idx == 0:
                    failed_operations.append("get_conversations")
                elif idx == 1:
                    failed_operations.append("get_profile")
                elif idx == 2:
                    failed_operations.append("get_hot_reload")
                continue
            
            if idx == 0 and result:  # 对话历史
                retrieved_memories["conversations"] = result
                retrieved_memories["metadata"]["data_sources"].append("postgres")
                total_items += len(result)
            
            elif idx == 1 and result:  # 用户画像
                retrieved_memories["user_profile"] = result
                retrieved_memories["metadata"]["data_sources"].append("profile")
                total_items += 1
            
            elif idx == 2 and result:  # 热重载记忆
                retrieved_memories["hot_reload_memory"] = result
                retrieved_memories["metadata"]["data_sources"].append("hot_reload")
                total_items += 1
        
        # === 生成 chat_history 字符串（取最近 5 条） ===
        # 1) 先按 timestamp 正序排序（最旧→最新）；缺失时间戳的条目排在最前面
        # 2) 再取最后 5 条，保证始终是“最新 5 轮”
        # 3) 最终输出仍保持最旧在上、最新在下的阅读顺序
        chat_history_lines: List[str] = []

        all_convs: List[ConversationRecord] = retrieved_memories.get("conversations", [])
        # 使用 ISO-8601 字符串可直接比较大小；若没有 timestamp 则使用空串保证排序稳定
        convs_sorted = sorted(
            all_convs,
            key=lambda c: c.get("timestamp", ""),
            reverse=False  # 升序：最旧在前
        )

        recent_convs = convs_sorted[-5:]  # 最新 5 条（已升序）

        for conv in recent_convs:
            user_text = conv.get("user_input", "")
            ai_text = conv.get("response", "")
            chat_history_lines.append(
                f"<用户>{user_text}</用户>\n<assistant {AGENT_NICKNAME}>{ai_text}</assistant>"
            )

        chat_history_text = "\n".join(chat_history_lines)

        # === 生成 chat_history_long（最多 15 条，保持不变） ===
        chat_history_long_lines: List[str] = []
        long_convs = convs_sorted[-15:]
        for conv in long_convs:
            user_text = conv.get("user_input", "")
            ai_text = conv.get("response", "")
            chat_history_long_lines.append(
                f"<用户>{user_text}</用户>\n<assistant {AGENT_NICKNAME}>{ai_text}</assistant>"
            )
        chat_history_long_text = "\n".join(chat_history_long_lines)
        
        # 计算执行时间
        end_time = datetime.now()
        execution_time_ms = (end_time - start_time).total_seconds() * 1000
        retrieved_memories["metadata"]["retrieval_time_ms"] = execution_time_ms
        
        # 构建标准输出格式
        node_output = {
            "memory_retrieval_node": {
                "memory": retrieved_memories,
                "performance": {
                    "execution_time_ms": execution_time_ms,
                    "data_sources_accessed": retrieved_memories["metadata"]["data_sources"],
                    "total_items_retrieved": total_items
                },
                "error": {
                    "has_error": len(errors) > 0,
                    "error_message": "; ".join(errors) if errors else None,
                    "failed_operations": failed_operations if failed_operations else None
                }
            },
            "chat_history": chat_history_text,        # 最近 6 条
            "chat_history_long": chat_history_long_text  # 最近 10 条
        }
        
        return node_output
    
    async def _get_conversations(self, user_id: str) -> List[ConversationRecord]:
        """获取对话历史"""
        try:
            # Use broker's agent-specific history endpoint with HMAC auth
            url = f"{self.broker_url}/agent/conversation/history/{user_id}"
            headers = add_hmac_to_request("GET", url + "?limit=15", include_agent_id=True)
            async with self.session.get(url, params={"limit": 15}, headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    return data.get("conversations", [])
                else:
                    error_text = await response.text()
                    logger.error(f"Failed to get conversations: HTTP {response.status}, Response: {error_text}")
                    raise Exception(f"Failed to get conversations: HTTP {response.status}")
        except Exception as e:
            logger.error(f"Error in _get_conversations: {e}")
            raise Exception(f"Failed to get conversations: {e}")
        return []
    
    async def _get_profile(self, user_id: str) -> Optional[UserProfile]:
        """获取用户画像"""
        try:
            url = f"{self.broker_url}/agent/profile/retrieve"  # Updated to use /agent prefix
            payload = {"user_id": user_id}
            headers = add_hmac_to_request("POST", url, body=payload, include_agent_id=True)
            async with self.session.post(url, json=payload, headers=headers) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    raise Exception(f"Failed to get profile: HTTP {response.status}")
        except Exception as e:
            raise Exception(f"Failed to get profile: {e}")
        return None
    
    async def _get_hot_reload(self, user_id: str) -> Optional[HotReloadMemory]:
        """获取热重载记忆"""
        try:
            url = f"{self.broker_url}/agent/memory/hot-reload/{user_id}"  # Updated to use /agent prefix
            headers = add_hmac_to_request("GET", url, include_agent_id=True)
            async with self.session.get(url, headers=headers) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    raise Exception(f"Failed to get hot reload: HTTP {response.status}")
        except Exception as e:
            raise Exception(f"Failed to get hot reload: {e}")
        return None


# ===========================
# 节点函数 - 供图调用
# ===========================

async def memory_retrieval_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    图节点函数
    
    重要：
    1. 不修改输入的state
    2. 只返回本节点产生的新数据
    3. 图框架会负责合并state
    
    Args:
        state: 当前图状态（只读）
        
    Returns:
        Dict: 本节点的输出数据
    """
    # 创建节点实例并执行
    async with MemoryRetrievalNode() as node:
        return await node.execute(state)