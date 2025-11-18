"""
主图定义
Memory → Judge → Ego
"""

import json
from typing import Dict, Any, TypedDict, Optional, List
from langgraph.graph import StateGraph, END
import redis.asyncio as redis
from datetime import datetime
import logging
import os

logger = logging.getLogger(__name__)

# 导入节点
from graph_worker.nodes.memory_node import memory_retrieval_node
# DEPRECATED: Judge node is fully deprecated and kept only for legacy tests.
# from graph_worker.nodes.judge_node import judge_node as judge_node_func
from graph_worker.subgraphs.ego_subgraph_v5 import build_ego_subgraph_v5

# 导入子图
from graph_worker.subgraphs.task_subgraph import create_task_subgraph


# ===========================
# 全局State定义
# ===========================

class GraphState(TypedDict):
    """
    图的全局state定义
    每个节点的输出直接作为独立字段存储
    """
    # === 输入字段 ===
    user_id: str
    user_input: str
    voice_response: bool  # 是否需要语音回复
    lipsync: bool  # 是否需要 lipsync 动画数据（包含 lipsync, animation, expression）
    image_description: Optional[str]  # 图片描述（如果有）; Base64-encoded image data string
    conversation_id: Optional[str]  # 前端生成的conversation UUID
    
    # === 从Redis预加载 ===
    mental_state: Optional[Dict[str, Any]]
    
    # === 配置字段 ===
    channels: Optional[List[str]]
    recent_ctx_tokens: Optional[int]
    
    # === 可选字段（用于特殊场景）===
    # Superego相关字段（当前未实现，预留接口）
    superego_dialog: Optional[str]  # Superego对话内容
    superego_task: Optional[str]  # Superego任务
    superego_directive: Optional[str]  # Superego指令
    # 新增：完整的Superego对象，包含 dialog_advice/ task_hint / directive 等
    superego: Optional[Dict[str, Any]]

    # 摘要字段：上一轮 Context-Trim 生成的摘要包
    context_summary_from_previous: Optional[Dict[str, Any]]

    chat_history: Optional[str]
    chat_history_long: Optional[str]
    
    # === 系统事件（任务/进度等标记）===
    system_event: Optional[str]  # e.g., "task_done", "task_progress"
    
    # 工具执行相关（Task子图使用）
    task_id: Optional[str]  # 任务ID（异步工具执行时使用）
    summary_so_far: Optional[str]  # 工具执行总结
    task_execution: Optional[Dict[str, Any]]  # Task子图的执行信息
    
    # Response管理（使用6位短ID）
    targeted_response_id: Optional[str]  # 目标response ID (response_xxxxxx)，图入口时生成
    task_response_id: Optional[str]  # Task子图的response ID (response_yyyyyy)
    
    # 控制标志（预留接口）
    dialog_complete: Optional[bool]  # 对话是否完成
    force_response_only: Optional[bool]  # 强制只生成响应
    
    # === 节点输出（每个节点的完整输出）===
    memory_retrieval_node: Optional[Dict[str, Any]]  # Memory节点的完整输出
    judge_node: Optional[Dict[str, Any]]  # Judge节点的完整输出  
    ego_node: Optional[Dict[str, Any]]  # Ego节点的完整输出
    response: Optional[Dict[str, Any]]  # Ego Response wrapped output
    
    # === 流式响应字段（动态创建，使用6位短ID） ===
    # response_xxxxxx: Optional[Dict[str, Any]]  # 动态创建的响应字段
    # 响应结构: {"content": [], "state": "streaming|completed|error", "node": "ego_node", "metadata": {...}}
    # 注意：response字段将动态添加，格式为 response_6位ID
    
    # === 内部字段（不发布到Redis）===
    _redis_client: Optional[Any]
    _start_time: Optional[float]
    _execution_id: Optional[str]  # 每次执行的唯一ID
    _celery_app: Optional[Any]  # Celery app instance


# ===========================
# State更新管理器
# ===========================

class StateManager:
    """
    管理state更新和Redis发布
    """
    
    def __init__(self, redis_client: redis.Redis):
        self.redis_client = redis_client
    
    async def publish_state_update(
        self,
        execution_id: str,
        user_id: str,
        node_name: str,
        state: Dict[str, Any],
        node_output: Dict[str, Any]
    ):
        """
        发布state更新到Redis - 字段级更新
        
        Args:
            execution_id: 执行ID（每次执行唯一）
            user_id: 用户ID
            node_name: 节点名称
            state: 当前完整state
            node_output: 节点输出的新数据
        """
        # 唯一的state key（移除:state后缀）
        state_key = f"graph:{user_id}:{execution_id}"
        
        print(f"📝 [StateManager] Publishing state update for node: {node_name}")
        print(f"    └─ Redis key: {state_key}")
        
        # 获取现有state
        existing_state_json = await self.redis_client.get(state_key)
        if existing_state_json:
            existing_state = json.loads(existing_state_json)
            print(f"    └─ Existing state has {len(existing_state)} fields")
            # 检查是否有task数据
            task_fields = [k for k in existing_state.keys() if k.startswith('task_')]
            if task_fields:
                print(f"    ⚠️ Found existing task fields: {task_fields}")
        else:
            existing_state = {}
            print(f"    └─ Starting with empty state")
        
        # 只更新node_output中的字段（字段级更新）
        # 这样response_字段不会被覆盖
        print(f"    └─ Node output has {len(node_output)} fields to update")
        for key, value in node_output.items():
            if not key.startswith('_'):  # 排除内部字段
                if key.startswith('task_'):
                    print(f"    📌 Updating task field: {key}")
                existing_state[key] = value
        
        # 也更新一些关键的state字段（但不包括response_字段）
        for key in ['user_id', 'user_input', 'voice_response', 'lipsync', 'image_description',
                    'mental_state', 'channels', 'recent_ctx_tokens', 'targeted_response_id', 'conversation_id']:
            if key in state and not key.startswith('_'):
                existing_state[key] = state[key]
        
        # 保存前检查task字段
        final_task_fields = [k for k in existing_state.keys() if k.startswith('task_')]
        if final_task_fields:
            print(f"    ✓ Final state contains task fields: {final_task_fields}")
        
        # 保存更新后的state
        await self.redis_client.set(
            state_key,
            json.dumps(existing_state),
            ex=3600  # 1小时过期
        )
        print(f"    ✅ State saved to Redis with {len(existing_state)} total fields")
        
        # 发布节点完成事件
        # 过滤node_output中的内部字段，避免序列化问题
        clean_node_output = {k: v for k, v in node_output.items() if not k.startswith('_')} if node_output else {}
        
        event = {
            "timestamp": datetime.now().isoformat(),
            "execution_id": execution_id,
            "user_id": user_id,
            "node": node_name,
            "node_output": clean_node_output,
            "current_state": existing_state  # 使用更新后的state
        }
        
        # 发布到Redis channel
        channel = f"graph:{user_id}:{execution_id}:node_complete"
        await self.redis_client.publish(channel, json.dumps(event))
        
        # 维护用户最新执行ID（用于支持插话）
        user_latest_key = f"user:{user_id}:latest_execution"
        await self.redis_client.set(
            user_latest_key,
            execution_id,
            ex=3600  # 1小时过期
        )
    
    async def publish_token_stream(
        self,
        execution_id: str,
        user_id: str,
        response_id: str,
        token: str,
        is_final: bool = False,
        metadata: Optional[Dict] = None
    ):
        """
        发布单个token到专用流通道
        
        Args:
            execution_id: 执行ID
            user_id: 用户ID
            response_id: 响应ID (e.g., "response_1")
            token: Token内容
            is_final: 是否是最后一个token
            metadata: 额外的元数据
        """
        channel = f"graph:{user_id}:{execution_id}:token_stream"
        event = {
            "timestamp": datetime.now().isoformat(),
            "response_id": response_id,
            "token": token,
            "is_final": is_final,
            "metadata": metadata or {}
        }
        
        # Log token stream publishing
        if is_final:
            logger.info(f"📡 [Redis] Publishing FINAL token to channel: {channel}")
            logger.info(f"    └─ response_id: {response_id}, metadata: {metadata}")
        else:
            # Only log every 5th token to avoid spam
            token_index = metadata.get("token_index", 0) if metadata else 0
            if token_index % 5 == 1:
                logger.info(f"📡 [Redis] Publishing token #{token_index} to channel: {channel}")
                logger.info(f"    └─ response_id: {response_id}, token: '{token[:20]}...'")
        
        await self.redis_client.publish(channel, json.dumps(event))
    
    async def update_response_state(
        self,
        execution_id: str,
        user_id: str,
        response_id: str,
        response_data: Dict[str, Any]
    ):
        """
        更新响应状态到Redis
        
        Args:
            execution_id: 执行ID
            user_id: 用户ID
            response_id: 响应ID (e.g., "response_acb9be")
            response_data: 响应数据包含 content, state, metadata等
        """
        # 使用唯一的state key（移除:state后缀）
        state_key = f"graph:{user_id}:{execution_id}"
        
        # Log the update operation
        response_state = response_data.get("state", "unknown")
        content_length = len(response_data.get("content", []))
        
        logger.info(f"🔄 [Redis] Updating response state in key: {state_key}")
        logger.info(f"    ├─ response_id: {response_id}")
        logger.info(f"    ├─ state: {response_state}")
        logger.info(f"    ├─ content_chunks: {content_length}")
        if response_data.get("metadata"):
            logger.info(f"    └─ metadata: {response_data['metadata']}")
        
        # 获取当前state
        current_state_json = await self.redis_client.get(state_key)
        if current_state_json:
            current_state = json.loads(current_state_json)
            logger.debug(f"    └─ Existing state keys: {list(current_state.keys())}")
        else:
            current_state = {}
            logger.debug(f"    └─ Creating new state")
        
        # 更新response字段（字段级更新）
        current_state[response_id] = response_data
        
        # 保存回Redis
        await self.redis_client.set(
            state_key,
            json.dumps(current_state),
            ex=3600  # 1小时过期
        )
        
        logger.info(f"✅ [Redis] Response state updated successfully for {response_id}")


# ===========================
# 节点包装器
# ===========================

def create_node_with_state_update(node_func, node_name: str):
    """
    创建带state更新的节点包装器
    
    Args:
        node_func: 原始节点函数
        node_name: 节点名称
        
    Returns:
        包装后的节点函数
    """
    async def wrapped_node(state: Dict[str, Any]) -> Dict[str, Any]:
        """
        1. 在调用节点前记录 state 的现有 key；
        2. 运行节点（或子图）并取得 node_output；
        3. 计算 *在本节点内部新增* 的字段（fan-in / followup 等子节点可能写入 state 却不在 node_output 中）；
        4. 将这部分新增字段与 node_output 合并，一并发布到 Redis，避免字段“消失”。
        """

        # --- 1. 快照调用前的 keys ---
        pre_keys = set(state.keys())

        # --- 2. 执行原始节点 / 子图 ---
        node_output = await node_func(state)

        # --- 3. 计算新增字段 ---
        post_keys = set(state.keys())
        added_keys = post_keys - pre_keys
        internal_outputs = {k: state[k] for k in added_keys}

        # 基线字段透传，避免在节点间丢失
        baseline_keys = [
            "user_id",
            "conversation_id",
            "voice_response",
            "image_description",
            "channels",
            "recent_ctx_tokens",
            "targeted_response_id",
        ]
        baseline_passthrough = {k: state[k] for k in baseline_keys if k in state and not k.startswith('_')}

        # 与 node_output 合并（node_output 优先，防止键覆盖）
        merged_output = {**baseline_passthrough, **internal_outputs, **node_output}

        # --- 4. 发布到 Redis ---
        redis_client = state.get("_redis_client")
        execution_id = state.get("_execution_id")
        user_id = state.get("user_id")

        if redis_client and execution_id and user_id:
            state_manager = StateManager(redis_client)

            # ⚠ updated_state 直接使用 state 本身即可（已经包含所有字段）
            await state_manager.publish_state_update(
                execution_id=execution_id,
                user_id=user_id,
                node_name=node_name,
                state=state,
                node_output=merged_output
            )

        # 返回给图框架，让其继续合并
        return merged_output
    
    return wrapped_node


# Ego节点已从ego_node.py导入，不需要占位符实现


# ===========================
# 图定义
# ===========================

def create_main_graph():
    """
    创建主图：Memory → Ego → END
    (临时简化：注释掉Judge和Task子图)
    
    Returns:
        编译后的图
    """
    # 创建状态图
    graph = StateGraph(GraphState)
    
    # 添加节点（带state更新包装）
    graph.add_node(
        "memory", 
        create_node_with_state_update(memory_retrieval_node, "memory")
    )
    
    
    # Build Ego subgraph once and wrap for StateManager updates
    ego_sub = build_ego_subgraph_v5()

    async def ego_sub_wrapper(state):
        """
        执行 Ego 子图后，将其 **完整更新后的 state** 作为 node_output 返回。

        子图内部会基于传入的 state 生成 fan_in、followup、post 等字段，但这些字段默认只存在于子图作用域。
        直接把 updated_state 整包返回，可以让外层 StateManager 捕获并向 Redis 发布所有新增字段。
        """
        # 调试：检查内部字段
        print(f"🔍 [Ego Sub] Before invoke: _redis_client={bool(state.get('_redis_client'))}, _execution_id={bool(state.get('_execution_id'))}")
        print(f"🔍 [Ego Sub] conversation_id before subgraph: {state.get('conversation_id')}")
        print(f"🔍 [Ego Sub] State keys before subgraph: {list(state.keys())}")

        updated_state = await ego_sub.ainvoke(state)
        # LangGraph 的 .ainvoke 返回的就是执行后新的 state；确保关键跨轮字段未被丢失
        if state.get("context_summary_from_previous") and not updated_state.get("context_summary_from_previous"):
            updated_state["context_summary_from_previous"] = state["context_summary_from_previous"]
        return updated_state

    graph.add_node(
        "ego",
        create_node_with_state_update(ego_sub_wrapper, "ego")
    )
    
    # 设置入口
    graph.set_entry_point("memory")
    
    # ===== SIMPLIFIED ROUTING: Memory → Ego =====
    # 直接从Memory进入Ego（跳过Judge和Task）
    graph.add_edge("memory", "ego")
    
    # ===== COMMENTED OUT: Judge Routing Logic =====
    # # 定义边：memory → judge
    # graph.add_edge("memory", "judge")
    # 
    # # 定义条件路由函数
    # def route_after_judge(state: Dict[str, Any]) -> str:
    #     """
    #     Judge后的路由决策
    #     根据Judge的判断结果决定走Task子图还是直接到Ego
    #     """
    #     judge_output = state.get("judge_node", {})
    #     intent = judge_output.get("intent", {})
    #     
    #     # 简化路由逻辑：只检查intent_type
    #     # task类型一律走task_subgraph，其他类型走ego
    #     if intent.get("intent_type") == "task":
    #         logger.info(f"🔀 [Router] Routing to task_subgraph (intent_type=task)")
    #         return "task_subgraph"
    #     
    #     # 其他情况直接走ego
    #     logger.info(f"🔀 [Router] Routing to ego (intent_type={intent.get('intent_type')})")
    #     return "ego"
    # 
    # # Judge后的条件边
    # graph.add_conditional_edges(
    #     "judge",
    #     route_after_judge,
    #     {
    #         "task_subgraph": "task_subgraph",
    #         "ego": "ego"
    #     }
    # )
    # 
    # # Task子图完成后进入Ego
    # graph.add_edge("task_subgraph", "ego")
    
    # === 结束路由 ===
    # Ego 子图内部已把 tool_parallel 合并到 response，主图可以直接结束
    graph.add_edge("ego", END)
    
    # 编译图
    return graph.compile()


# ===========================
# 图执行器
# ===========================

async def execute_graph(
    initial_state: Dict[str, Any],
    redis_client: Optional[redis.Redis] = None,
    execution_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    执行图
    
    Args:
        initial_state: 初始状态
        redis_client: Redis客户端（可选）
        execution_id: 执行ID（可选，不提供则自动生成）
        
    Returns:
        最终状态
    """
    import uuid
    
    # 使用提供的execution_id或生成新的
    if not execution_id:
        execution_id = str(uuid.uuid4())
        logger.info(f"🆔 Generated new execution_id: {execution_id}")
    else:
        logger.info(f"🆔 Using provided execution_id: {execution_id}")
    
    # 生成targeted_response_id（6位短ID）
    response_short_id = uuid.uuid4().hex[:6]
    targeted_response_id = f"response_{response_short_id}"
    initial_state["targeted_response_id"] = targeted_response_id
    logger.info(f"🎯 Generated targeted_response_id: {targeted_response_id}")
    
    # 添加内部字段
    initial_state["_execution_id"] = execution_id
    if redis_client:
        initial_state["_redis_client"] = redis_client
    # Ensure conversation_id exists as a baseline; fallback to execution_id
    if not initial_state.get("conversation_id"):
        initial_state["conversation_id"] = execution_id
        logger.info("🧾 No conversation_id provided; falling back to execution_id as conversation_id")

    # 注入 Celery app（供 task_dispatcher_node 使用）
    try:
        from graph_worker.tasks import celery_app as graph_celery_app
        initial_state["_celery_app"] = graph_celery_app
        logger.info("✅ Celery app injected successfully")
    except ImportError:
        logger.warning("Celery not available; _celery_app not injected")
        
        # 立即初始化state和targeted response field
        state_manager = StateManager(redis_client)
        user_id = initial_state.get("user_id")
        
        # ===========================
        # 方案4: 使用Sorted Set维护执行历史
        # ===========================
        import time
        current_timestamp = time.time()
        
        # 1. 获取用户最近的execution（在添加新的之前）
        executions_key = f"user:{user_id}:executions"
        latest_executions = await redis_client.zrevrange(
            executions_key,
            0, 0  # 只取最新的一个
        )
        
        # 2. 如果有上一次执行，加载superego状态与 context_summary
        if latest_executions:
            prev_execution_id = latest_executions[0].decode('utf-8') if isinstance(latest_executions[0], bytes) else latest_executions[0]
            prev_state_key = f"graph:{user_id}:{prev_execution_id}"
            prev_state_data = await redis_client.get(prev_state_key)
            
            if prev_state_data:
                try:
                    prev_state = json.loads(prev_state_data)
                    logger.info(f"🔍 Found previous execution: {prev_execution_id}")
                    
                    # 提取superego字段（同时保存完整对象和兼容扁平字段）
                    if superego := prev_state.get("superego"):
                        initial_state["superego"] = superego  # 保存完整对象
                        logger.info("✅ Loaded superego from previous execution (embedded object)")
                    
                    # 提取 context_summary（用于长上下文锚点）
                    if context_summary := prev_state.get("context_summary"):
                        # 直接注入到本轮初始state，供下游节点/模板使用
                        initial_state["context_summary_from_previous"] = context_summary
                        logger.info("✅ Loaded context_summary from previous execution")
                    
                    # 也可以加载其他有用的历史信息
                    if thought_history := prev_state.get("thought_history"):
                        initial_state["thought_history"] = thought_history
                        logger.info(f"✅ Loaded thought_history with {len(thought_history)} entries")
                        
                except json.JSONDecodeError as e:
                    logger.warning(f"⚠️ Failed to parse previous state: {e}")
        else:
            logger.info("📝 No previous execution found for user")
            initial_state["thought_history"] = []
        
        # 3. 将当前execution添加到sorted set
        await redis_client.zadd(
            executions_key,
            {execution_id: current_timestamp}
        )
        logger.info(f"📌 Added current execution to history: {execution_id}")
        
        # 4. 只保留最近10次执行
        await redis_client.zremrangebyrank(executions_key, 0, -11)
        
        # 5. 从上一次执行的 graph state 加载 mental_state
        mental_state_loaded = False
        if latest_executions and prev_execution_id:
            prev_state_key = f"graph:{user_id}:{prev_execution_id}"
            prev_state_data = await redis_client.get(prev_state_key)
            
            if prev_state_data:
                try:
                    prev_state = json.loads(prev_state_data)
                    if "mental_state" in prev_state:
                        mental_data = prev_state["mental_state"]
                        # 提取 current_state 字段
                        if isinstance(mental_data, dict) and "current_state" in mental_data:
                            current_state = mental_data["current_state"]
                            initial_state["mental_state"] = current_state
                            logger.info(f"🧠 Loaded mental state from previous execution {prev_execution_id[:8]}: stress={current_state.get('stress_level', 0):.2f}, energy={current_state.get('energy_level', 0):.2f}")
                            mental_state_loaded = True
                except json.JSONDecodeError as e:
                    logger.warning(f"⚠️ Failed to parse previous mental state: {e}")
        
        if not mental_state_loaded:
            logger.info("📝 No previous mental state found, using defaults")
            initial_state["mental_state"] = {
                "stress_level": 0.5,
                "energy_level": 0.7,
                "curiosity_level": 0.6,
                "focus_capacity": 0.7,
                "mood_stability": 0.6,
                "social_energy": 0.6
            }
        
        # 创建初始response状态
        initial_response_data = {
            "content": [],
            "state": "initializing",
            "node": "graph_entry",
            "metadata": {
                "created_at": datetime.now().timestamp(),
                "is_primary": True,  # 标记为主响应
                "response_id": targeted_response_id
            }
        }
        
        # 初始化Redis state（使用唯一key）
        state_key = f"graph:{user_id}:{execution_id}"
        initial_redis_state = {
            "user_id": user_id,
            "user_input": initial_state.get("user_input", ""),
            "voice_response": initial_state.get("voice_response", False),  # 修复：添加voice_response
            "image_description": initial_state.get("image_description"),  # Base64 string if present
            "channels": initial_state.get("channels", ["dialog"]),  # 修复：添加channels
            "recent_ctx_tokens": initial_state.get("recent_ctx_tokens", 1500),  # 修复：添加recent_ctx_tokens
            "targeted_response_id": targeted_response_id,
            targeted_response_id: initial_response_data  # 直接包含response字段
        }

        # 持久化上一轮 context_summary，供本轮各节点读取
        if initial_state.get("context_summary_from_previous"):
            initial_redis_state["context_summary_from_previous"] = initial_state["context_summary_from_previous"]
            logger.info("📝 Preserving context_summary_from_previous in Redis initial state")

        # --- 扁平 Superego 字段也持久化，供前端/路由读取 ---
        for flat_key in ("superego_dialog", "superego_task", "superego_directive"):
            if flat_key in initial_state:
                initial_redis_state[flat_key] = initial_state[flat_key]
        
        # 保留Superego对象（如有）
        if initial_state.get("superego"):
            initial_redis_state["superego"] = initial_state["superego"]
            logger.info("📝 Preserving superego object in Redis")
        
        # 保留thought_history
        if thought_history := initial_state.get("thought_history"):
            initial_redis_state["thought_history"] = thought_history
            logger.info(f"📝 Preserving thought_history with {len(thought_history)} entries in Redis")
        
        # 保留从上一次执行加载的mental_state字段
        if initial_state.get("mental_state"):
            initial_redis_state["mental_state_from_previous"] = initial_state.get("mental_state")
            logger.info(f"📝 Preserving mental_state from previous execution in Redis")
        await redis_client.set(
            state_key,
            json.dumps(initial_redis_state),
            ex=3600  # 1小时过期
        )
        
        logger.info(f"✅ Redis client added and response field initialized")
    else:
        logger.warning(f"⚠️ No Redis client provided to execute_graph")
    initial_state["_start_time"] = datetime.now().timestamp()
    
    # Debug log
    logger.info(f"📊 Initial state keys before graph execution: {list(initial_state.keys())}")
    logger.info(f"📊 _redis_client present: {'_redis_client' in initial_state}")
    logger.info(f"📊 _execution_id: {initial_state.get('_execution_id')}")
    
    # 创建并执行图
    graph = create_main_graph()
    
    # 执行图
    final_state = await graph.ainvoke(initial_state)
    
    # 打印最终状态（用于调试）
    logger.info("=" * 80)
    logger.info("GRAPH EXECUTION COMPLETED - FINAL STATE:")
    logger.info("=" * 80)
    
    # 准备可打印的state（排除内部字段）
    printable_state = {
        k: v for k, v in final_state.items() 
        if not k.startswith('_')
    }
    
    # 格式化打印
    logger.info(json.dumps(printable_state, indent=2, ensure_ascii=False, default=str))
    logger.info("=" * 80)
    
    # 发布最终完成事件
    if redis_client:
        state_manager = StateManager(redis_client)
        user_id = initial_state["user_id"]
        
        # 计算总执行时间
        execution_time = datetime.now().timestamp() - initial_state["_start_time"]
        
        # 获取最终的Redis state（包含所有字段和response）
        state_key = f"graph:{user_id}:{execution_id}"
        final_redis_state_json = await redis_client.get(state_key)
        if final_redis_state_json:
            final_redis_state = json.loads(final_redis_state_json)
        else:
            # 如果没有，使用LangGraph返回的state
            final_redis_state = {
                k: v for k, v in final_state.items() 
                if not k.startswith('_')
            }
        
        # 发布完成事件
        complete_event = {
            "timestamp": datetime.now().isoformat(),
            "execution_id": execution_id,
            "user_id": user_id,
            "status": "completed",
            "execution_time_ms": execution_time * 1000,
            "nodes_executed": ["memory", "judge", "ego"],  # 已执行的节点
            "final_state": final_redis_state  # 使用Redis中的完整state
        }
        
        # 发布到channel
        channel = f"graph:{user_id}:{execution_id}:complete"
        await redis_client.publish(channel, json.dumps(complete_event))
        
        # 触发 Superego 反思（在后台任务中执行，不阻塞）
        try:
            # 直接创建异步任务执行 Superego
            from celery import current_app
            current_app.send_task(
                      'persona.superego',  # persona_addon_worker 中定义的任务
                      args=[f"{user_id}_{execution_id[:8]}", execution_id, user_id],
                       queue='persona_addon'  # 指定队列
            )
            logger.info(f"🧠 Triggered Superego reflection for execution={execution_id}")

        except Exception as e:
            logger.warning(f"⚠️ Failed to trigger Superego: {e}")
        
        # 触发 Mental State 分析（在后台任务中执行，不阻塞）
        try:
            from celery import current_app
            current_app.send_task(
                'persona.mental_state',  # persona_addon_worker 中定义的任务
                args=[user_id, execution_id, f"{user_id}_{execution_id[:8]}"],  # user_id, execution_id, session_id
                queue='persona_addon'  # 使用 persona_addon 队列
            )
            logger.info(f"🧠 Triggered Mental State analysis for execution={execution_id}")

        except Exception as e:
            logger.warning(f"⚠️ Failed to trigger Mental State: {e}")
        
        # 触发 Context Trim 分析（在后台任务中执行，不阻塞）
        try:
            from celery import current_app
            current_app.send_task(
                'persona.context_trim',  # persona_addon_worker 中定义的任务
                args=[f"{user_id}_{execution_id[:8]}", execution_id, user_id],  # session_id, execution_id, user_id
                queue='persona_addon'  # 使用 persona_addon 队列
            )
            logger.info(f"🗜️ Triggered Context Trim analysis for execution={execution_id}")

        except Exception as e:
            logger.warning(f"⚠️ Failed to trigger Context Trim: {e}")
    
    return final_state


# =======================================================================================
# REDIS STATE MANAGEMENT - RACE CONDITION NOTE
# =======================================================================================
# 
# The Redis key `graph:{user_id}:{execution_id}` is shared by multiple independent tasks:
#   1. graph_worker (this file) - Main execution, writes initial state and conversation_id
#   2. mental_state_worker - Async task, adds mental state analysis
#   3. superego_worker - Async task, adds superego reflection
# 
# All tasks perform read-modify-write operations without locking.
# 
# Race conditions are extremely rare in practice because:
#   - graph_worker completes first with relatively fixed timing
#   - mental_state and superego workers involve LLM calls with high variance (2-20+ seconds)
#   - Probability of simultaneous writes is extremely low
# 
# If race conditions become problematic in the future, consider:
#   - Redis transactions (WATCH/MULTI/EXEC)
#   - Lua scripts for atomic operations
#   - Distributed locks (e.g., Redlock)
# 
# Current implementation favors simplicity and performance over theoretical race safety.
# =======================================================================================