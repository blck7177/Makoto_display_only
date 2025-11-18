"""
Task Immediate Response Node - 任务即时响应生成节点
为任务执行生成智能的即时响应
支持流式输出到Redis
"""

import os
import json
import uuid
import time
from typing import Dict, Any, Optional
from datetime import datetime

# Import centralized LLM client and config
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from utils.llm_client import send_llm_request_async
from utils.llm_config import get_llm_config


# ===========================
# Prompt模板
# ===========================

TASK_IMMEDIATE_RESPONSE_PROMPT = """你是真琴，一个温暖的AI助手。用户请求了一个需要执行的任务。

用户输入：{user_input}
任务类型判断：{intent_reasoning}

请生成一个简短的确认响应，告诉用户你正在处理他们的请求。要求：
1. 自然地复述用户的需求（显示理解）
2. 表明正在处理（使用进行时）
3. 保持友好、积极的语气
4. 30字以内，简洁明了
5. 不要使用"稍等"这种固定词汇

直接输出响应内容。"""


# ===========================
# 主要节点函数
# ===========================

async def task_immediate_response_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    任务即时响应节点 - 生成智能的即时响应
    
    特点：
    1. 使用流式生成
    2. 写入到专门的response_{id}字段
    3. 不影响任何其他state
    
    Args:
        state: 当前图状态（只读）
        
    Returns:
        Dict: 返回空字典，不修改state
    """
    # 获取必要的参数
    redis_client = state.get("_redis_client")
    execution_id = state.get("_execution_id")
    user_id = state.get("user_id")
    task_response_id = state.get("task_response_id")  # 从task_entry传来
    
    # 检查必要参数
    if not all([redis_client, execution_id, user_id, task_response_id]):
        print("⚠️ [TaskImmediate] Missing required parameters for streaming")
        print(f"    redis_client: {bool(redis_client)}")
        print(f"    execution_id: {bool(execution_id)}")
        print(f"    user_id: {bool(user_id)}")
        print(f"    task_response_id: {task_response_id}")
        return {}
    
    print(f"💬 [TaskImmediate] Starting immediate response generation")
    print(f"    └─ Response ID: {task_response_id}")
    
    try:
        # 导入StateManager
        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        from graph_worker.graph import StateManager
        state_manager = StateManager(redis_client)
        
        # 1. 先获取LLM配置，确保变量在使用前定义
        llm_config = get_llm_config("task")
        llm_provider = llm_config["provider"]
        llm_model = llm_config["model"]
        llm_api_key = llm_config["api_key"]
        
        # 2. 初始化响应状态
        stream_id = f"stream_{uuid.uuid4().hex[:6]}"
        response_data = {
            "content": [],
            "state": "streaming",
            "node": "task_subgraph",  # 注意是task_subgraph
            "stream_id": stream_id,
            "metadata": {
                "model": llm_config["model"],  # 使用配置的model
                "provider": llm_config["provider"],  # 使用配置的provider
                "start_time": time.time(),
                "is_task_immediate_response": True,
                "task_response_id": task_response_id
            }
        }
        
        # 3. 写入初始状态到Redis
        await state_manager.update_response_state(
            execution_id=execution_id,
            user_id=user_id,
            response_id=task_response_id,
            response_data=response_data
        )
        print(f"    └─ Initialized streaming state in Redis")
        
        # 4. 准备prompt
        user_input = state.get("user_input", "")
        judge_output = state.get("judge_node", {})
        intent_info = judge_output.get("intent", {})
        intent_reasoning = intent_info.get("reasoning", "")
        
        prompt = TASK_IMMEDIATE_RESPONSE_PROMPT.format(
            user_input=user_input,
            intent_reasoning=intent_reasoning
        )
        
        if not llm_api_key:
            print(f"❌ [TaskImmediate] API key not found for provider {llm_provider}")
            return {}
        
        # 5. 流式生成
        print(f"    └─ Starting LLM streaming with {llm_provider}/{llm_model}")
        llm_start = datetime.now()
        start_time = time.time()  # 记录性能追踪的开始时间
        
        payload = {
            "model": llm_model,
            "messages": [
                {"role": "system", "content": "你是真琴，温暖友好的AI助手，擅长理解用户需求"},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.5,
            "max_tokens": 100,
            "thinking": False  # Qwen特有参数
        }
        
        # 记录prompt（如果启用）- 流式调用也记录
        if os.getenv("RECORD_LLM_PROMPTS", "false").lower() == "true":
            # 在此处记录prompt，因为流式调用没有统一的记录点
            performance_data = state.get("task_immediate_response_node", {}).get("performance", {})
            if "llm_call_records" not in performance_data:
                performance_data["llm_call_records"] = []
            performance_data["llm_call_records"].append({
                "model": llm_model,
                "provider": llm_provider,
                "prompt": payload,
                "timestamp": datetime.now().isoformat(),
                "stream_mode": True
            })
        
        stream = await send_llm_request_async(
            payload=payload,
            provider=llm_provider,
            api_key=llm_api_key,
            stream=True,
            task_id=state.get("_execution_id"),     # 添加 task_id
            user_id=state.get("user_id"),          # 添加 user_id
            request_type="graph-task_immediate_response" # 标准化 request_type
        )
        
        # 6. 处理流式响应
        full_response = []
        token_count = 0
        prompt_tokens = 0
        completion_tokens = 0
        
        async for chunk in stream:
            if chunk.content:
                token = chunk.content
                full_response.append(token)
                token_count += 1
                
                # 发布每个token到Redis通道
                await state_manager.publish_token_stream(
                    execution_id=execution_id,
                    user_id=user_id,
                    response_id=task_response_id,
                    token=token,
                    metadata={
                        "token_index": token_count,
                        "stream_id": stream_id
                    }
                )
            
            # 检查是否有usage信息（通常在is_final的chunk中）
            if hasattr(chunk, 'usage') and chunk.usage:
                if 'prompt_tokens' in chunk.usage:
                    prompt_tokens = chunk.usage['prompt_tokens']
                if 'completion_tokens' in chunk.usage:
                    completion_tokens = chunk.usage['completion_tokens']
                elif 'output_tokens' in chunk.usage:
                    completion_tokens = chunk.usage['output_tokens']
        
        # 7. 发送结束标记
        await state_manager.publish_token_stream(
            execution_id=execution_id,
            user_id=user_id,
            response_id=task_response_id,
            token="",
            is_final=True,
            metadata={
                "total_tokens": token_count,
                "stream_id": stream_id,
                "execution_time_ms": (datetime.now() - llm_start).total_seconds() * 1000
            }
        )
        
        # 8. 更新最终状态
        response_text = "".join(full_response)
        latency = time.time() - start_time
        
        response_data["content"] = [response_text]
        response_data["state"] = "completed"
        response_data["metadata"]["end_time"] = time.time()
        response_data["metadata"]["total_tokens"] = token_count
        response_data["metadata"]["execution_time_ms"] = (datetime.now() - llm_start).total_seconds() * 1000
        
        await state_manager.update_response_state(
            execution_id=execution_id,
            user_id=user_id,
            response_id=task_response_id,
            response_data=response_data
        )
        
        # 9. 保存性能数据到Redis（作为task的一部分）
        execution_key = f"graph:{user_id}:{execution_id}"
        task_id = state.get("task_id")
        
        if task_id:
            existing_state_json = await redis_client.get(execution_key)
            if existing_state_json:
                existing_state = json.loads(existing_state_json)
                if task_id in existing_state:
                    # 构建性能数据
                    # 对于支持 stream_options 的 provider（如 Qwen），可以从最终 chunk 获取准确的 token 计数
                    performance_data = {
                        "model": llm_model,
                        "provider": llm_provider,
                        "latency": latency,
                        "tokens": {
                            "prompt": prompt_tokens if prompt_tokens else None,
                            "completion": completion_tokens if completion_tokens else token_count,  # 使用实际计数作为备选
                            "total": (prompt_tokens + completion_tokens) if (prompt_tokens and completion_tokens) else token_count
                        },
                        "timestamp": datetime.now().isoformat()
                    }
                    
                    existing_state[task_id]["performance_immediate"] = performance_data
                    await redis_client.set(execution_key, json.dumps(existing_state), ex=3600)
                    print(f"    └─ Performance saved: {latency:.2f}s, {completion_tokens} tokens")
        
        print(f"✅ [TaskImmediate] Completed streaming response")
        print(f"    ├─ Response: {response_text[:50]}...")
        print(f"    ├─ Tokens: {token_count}")
        print(f"    └─ Time: {response_data['metadata']['execution_time_ms']:.1f}ms")
        
    except Exception as e:
        print(f"❌ [TaskImmediate] Error generating response: {e}")
        # 错误时更新状态
        if 'state_manager' in locals():
            try:
                error_data = {
                    "content": ["抱歉，我现在开始处理您的请求..."],  # 降级响应
                    "state": "error",
                    "node": "task_subgraph",
                    "metadata": {
                        "error": str(e),
                        "error_time": time.time()
                    }
                }
                await state_manager.update_response_state(
                    execution_id=execution_id,
                    user_id=user_id,
                    response_id=task_response_id,
                    response_data=error_data
                )
            except:
                pass
    
    # 9. 返回空字典，不修改state
    return {}


# ===========================
# 测试函数
# ===========================

if __name__ == "__main__":
    import asyncio
    
    async def test_immediate_response():
        # 模拟state
        test_state = {
            "user_id": "test_user",
            "user_input": "帮我查询北京的天气",
            "task_response_id": f"response_{uuid.uuid4().hex[:6]}",
            "judge_node": {
                "intent": {
                    "intent_type": "task",
                    "reasoning": "用户需要查询天气信息"
                }
            }
        }
        
        print("Testing Task Immediate Response Node...")
        result = await task_immediate_response_node(test_state)
        print(f"Result: {result}")  # Should be empty dict
    
    asyncio.run(test_immediate_response())