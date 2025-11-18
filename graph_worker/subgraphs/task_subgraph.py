"""
Task Subgraph - 处理需要执行的任务
当Judge判定intent_type=task时触发
"""

import os
import json
import uuid
import asyncio
from datetime import datetime
import time
from typing import Dict, Any, Optional, TypedDict, List
from langgraph.graph import StateGraph, END
import redis.asyncio as redis

# Import centralized LLM client and config
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))
from utils.llm_client import send_llm_request, LLMResponse
from utils.llm_config import get_llm_config


# ===========================
# 子图状态定义
# ===========================

class TaskSubgraphInput(TypedDict):
    """Task子图输入状态"""
    # 必需字段
    user_id: str
    user_input: str
    
    # 从主图传入
    judge_node: Dict[str, Any]  # Judge节点的输出
    memory_retrieval_node: Optional[Dict[str, Any]]  # Memory节点的输出
    # 直接从 dispatcher 传入
    chat_history: Optional[str]
    intent: Optional[str]
    
    # 内部字段
    _redis_client: Optional[Any]
    _execution_id: Optional[str]


class TaskSubgraphInternal(TaskSubgraphInput):
    """Task子图内部状态"""
    task_id: str  # 任务ID
    task_response_id: str  # 任务响应ID（用于流式输出）
    task_analysis: Optional[Dict[str, Any]]  # 任务分析结果
    task_results: Optional[Dict[str, Any]]  # 任务执行结果
    task_summary: Optional[str]  # 任务执行总结


class TaskSubgraphOutput(TypedDict):
    """Task子图输出状态"""
    summary_so_far: Optional[str]  # 传递给Ego的任务总结
    task_execution: Optional[Dict[str, Any]]  # 完整的执行信息


# (Removed deprecated TASK_ANALYSIS_PROMPT fallback)


# ===========================
# 节点实现
# ===========================

async def task_entry_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Task子图入口节点 - 使用 dispatcher 传入的 task_id，创建 task_response_id
    """
    # Reuse task_id passed from dispatcher
    task_id = state.get("task_id")
    if not task_id:
        # fallback for unit tests that invoke subgraph directly
        task_id = f"task_{uuid.uuid4().hex[:6]}"
    task_response_short_id = uuid.uuid4().hex[:6]
    task_response_id = f"response_{task_response_short_id}"
    
    print(f"📋 [TaskSubgraph] Starting task: {task_id}")
    print(f"📋 [TaskSubgraph] Task response ID: {task_response_id}")
    print(f"📋 [TaskSubgraph] User input: {state.get('user_input', '')}")
    
    # 如果有Redis，记录task开始
    redis_client = state.get("_redis_client")
    execution_id = state.get("_execution_id")
    user_id = state.get("user_id")
    
    if redis_client and execution_id:
        # Import StateManager
        sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        from graph_worker.graph import StateManager
        state_manager = StateManager(redis_client)
        
        # 获取现有的Redis state（STRING类型）并更新
        execution_key = f"graph:{user_id}:{execution_id}"
        
        # 先获取现有state
        existing_state_json = await redis_client.get(execution_key)
        if existing_state_json:
            existing_state = json.loads(existing_state_json)
        else:
            existing_state = {}
        
        # 添加task字段到state
        empty_task = {
            "task_id": task_id,
            "task_analysis": {},
            "task_results": {},
            "task_summary": "",
            "status": "started",
            "created_at": datetime.now().isoformat()
        }
        existing_state[task_id] = empty_task
        
        # 保存回Redis（使用SET保持STRING类型）
        print(f"📝 [TaskSubgraph-Entry] Writing to Redis key: {execution_key}")
        print(f"    └─ Adding task field: {task_id} with initial empty data")
        await redis_client.set(execution_key, json.dumps(existing_state), ex=3600)
        print(f"✅ [TaskSubgraph-Entry] Successfully wrote task {task_id} to Redis")
        
        # 注意：不再在这里创建即时响应，而是传递task_response_id给并行节点
        print(f"📋 [TaskSubgraph-Entry] Response will be generated in parallel node: {task_response_id}")
    
    return {
        "task_id": task_id,
        "task_response_id": task_response_id  # 新增：传递给并行节点
    }


async def task_analysis_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    任务分析节点 - 使用LLM分析需要哪些任务
    确保task registry被包含在prompt中
    """
    print(f"🔍 [TaskSubgraph] Analyzing required tasks...")
    
    # 动态加载task registry（确保任务已注册）
    try:
        from task_worker.tasks import task_registry
        
        # 仅暴露带 'tool' 标签的任务为可用工具
        allowed_names = []
        for task_info in task_registry.list_tasks():  # returns dict per task
            tags = task_info.get("tags") or []
            if "tool" in tags:
                allowed_names.append(task_info["name"])

        all_schemas = []
        for name in allowed_names:
            schema = task_registry.get_task_schema(name)
            if schema:
                all_schemas.append(schema)
        
        if not all_schemas:
            print("⚠️ [TaskSubgraph] No tasks available in registry")
            return {
                "task_analysis": {
                    "needs_tasks": False,
                    "reason": "No tasks registered in the system",
                    "tasks": []
                }
            }
        
        # 构建详细的工具信息描述
        tasks_info_parts = []
        for schema in all_schemas:
            func = schema.get("function", {})
            name = func.get("name", "")
            description = func.get("description", "")
            params = func.get("parameters", {})
            
            # 构建参数描述
            param_lines = []
            for prop_name, prop_info in params.get("properties", {}).items():
                prop_type = prop_info.get("type", "string")
                prop_desc = prop_info.get("description", "")
                required = prop_name in params.get("required", [])
                required_text = "必需" if required else "可选"
                
                param_line = f"    - {prop_name} ({prop_type}, {required_text}): {prop_desc}"
                if prop_info.get("default") is not None:
                    param_line += f" [默认值: {prop_info['default']}]"
                param_lines.append(param_line)
            
            # 组装任务描述
            task_info = f"📌 **{name}**\n  描述: {description}"
            if param_lines:
                task_info += "\n  参数:\n" + "\n".join(param_lines)
            else:
                task_info += "\n  参数: 无"
            tasks_info_parts.append(task_info)
        
        tasks_info = "\n\n".join(tasks_info_parts)
        
        print(f"📋 [TaskSubgraph] Found {len(all_schemas)} available tasks in registry")
        
    except ImportError as e:
        print(f"❌ [TaskSubgraph] Failed to import task_registry: {e}")
        tasks_info = "No tasks available"
        all_schemas = []
    
    # (removed) legacy ctx_preview from recent_ctx
    
    # 获取intent信息（直接从dispatcher传入）
    intent = state.get("intent", "")
    
    # -----------------------
    # 使用 Jinja 模板渲染 Prompt
    # -----------------------
    from pathlib import Path
    from jinja2 import Environment, FileSystemLoader
    import re as _re
    # 新增: 当前时间上下文
    from datetime import datetime
    from zoneinfo import ZoneInfo

    _TPL_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
    env = Environment(loader=FileSystemLoader(str(_TPL_DIR)), autoescape=False)

    # 优先使用 chat_history 构建 preview
    chat_history_text = state.get("chat_history") or ""

    def _parse_tagged_ctx(ctx: str):
        pattern = _re.compile(r"<(用户|assistant[^>]*)>(.*?)</(用户|assistant)>", _re.S)
        msgs = []
        for m in pattern.finditer(ctx):
            tag, content = m.group(1), m.group(2).strip()
            role = "user" if tag.startswith("用户") else "assistant"
            msgs.append({"role": role, "content": content})
        return msgs

    preview_lines: list[str] = []
    if chat_history_text:
        msgs = _parse_tagged_ctx(chat_history_text)
        # 组装 user/assistant 成对，取最近3对
        pairs: list[tuple[str, str]] = []
        current_user: str | None = None
        for m in msgs:
            if m.get("role") == "user":
                current_user = m.get("content", "")
            elif m.get("role") == "assistant":
                pairs.append((current_user or "", m.get("content", "")))
                current_user = None
        last_pairs = pairs[-3:]
        for idx, (ui, resp) in enumerate(last_pairs, start=max(0, len(pairs) - len(last_pairs))):
            preview_lines.append(f"[{idx}] 用户: {ui} → AI: {resp}")

    # 无 chat_history 时使用占位符
    if not preview_lines:
        preview_lines.append("(no recent ctx)")

    # 直接复用 chat_history_text 变量给模板使用，而不再创建 recent_ctx_preview
    chat_history_text = "\n".join(preview_lines)

    # 计算当前时间（UTC 与 Beijing）
    now_utc = datetime.now(tz=ZoneInfo("UTC"))
    now_bj = now_utc.astimezone(ZoneInfo("Asia/Shanghai"))
    current_time = {
        "utc": now_utc.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "beijing": now_bj.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }

    try:
        tpl = env.get_template("task_templates/task_analysis_prompt.j2")
        prompt = tpl.render(
            tasks_info=tasks_info,
            user_input=state.get("user_input", ""),
            intent_type="task",
            intent=intent,
            chat_history_text=chat_history_text,
            current_time=current_time,
        )
    except Exception as e:
        # No fallback: surface the error to caller for easier debugging
        raise RuntimeError(
            f"Failed to load task_analysis Jinja template: {e}"
        )
    
    # 使用新的配置系统
    llm_config = get_llm_config("task")
    llm_provider = llm_config["provider"]
    llm_model = llm_config["model"]
    llm_api_key = llm_config["api_key"]

    # 调用LLM
    try:
        # 记录开始时间
        start_time = time.time()

        payload = {
            "model": llm_model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"请分析这个请求需要哪些任务: {state.get('user_input', '')}"}
            ],
            "temperature": 0.3,
            "max_tokens": 512,
            "response_format": {"type": "json_object"}
        }

        # Qwen特定配置 - 只在使用Qwen时添加thinking参数
        if llm_provider == "qwen":
            payload["thinking"] = False

        llm_response: LLMResponse = send_llm_request(
            payload=payload,
            provider=llm_provider,
            api_key=llm_api_key,
            task_id=state.get("_execution_id"),  # 添加 task_id（使用内部字段）
            user_id=state.get("user_id"),        # 添加 user_id
            request_type="subgraph-task_search"  # 标准化 request_type (任务搜索阶段)
        )
        
        # 计算延迟
        latency = time.time() - start_time
        
        # 解析响应
        content = llm_response.content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()
        
        analysis = json.loads(content)
        
        print(f"✅ [TaskSubgraph] Analysis complete: {len(analysis.get('tasks', []))} tasks needed")
        for task in analysis.get("tasks", []):
            print(f"  - {task.get('name', 'unknown')}: {task.get('args', {})}")
        
        # 构建性能数据
        performance_data = {
            "model": llm_model,
            "provider": llm_provider,
            "latency": latency,
            "tokens": {
                "prompt": llm_response.usage.get('input_tokens') if hasattr(llm_response, 'usage') else None,
                "completion": llm_response.usage.get('output_tokens') if hasattr(llm_response, 'usage') else None,
                "total": llm_response.usage.get('total_tokens') if hasattr(llm_response, 'usage') else None
            },
            "timestamp": datetime.now().isoformat()
        }
        
        # 记录prompt（如果启用）
        if os.getenv("RECORD_LLM_PROMPTS", "false").lower() == "true":
            performance_data["prompt"] = payload
        
        # 直接更新Redis
        redis_client = state.get("_redis_client")
        if redis_client and state.get("_execution_id") and state.get("task_id"):
            execution_key = f"graph:{state['user_id']}:{state['_execution_id']}"
            task_id = state.get("task_id")
            
            # 获取现有的Redis state
            existing_state_json = await redis_client.get(execution_key)
            if existing_state_json:
                existing_state = json.loads(existing_state_json)
                # 更新task字段
                if task_id in existing_state:
                    existing_state[task_id]["task_analysis"] = analysis
                    existing_state[task_id]["performance_analysis"] = performance_data  # 添加性能数据
                    existing_state[task_id]["status"] = "analyzed"
                    existing_state[task_id]["updated_at"] = datetime.now().isoformat()
                    
                    # 保存回Redis
                    print(f"📝 [TaskSubgraph-Analysis] Updating Redis key: {execution_key}")
                    print(f"    ├─ Task ID: {task_id}")
                    print(f"    ├─ Adding task_analysis field")
                    print(f"    └─ Performance: {latency:.2f}s, {performance_data['tokens']['total']} tokens")
                    await redis_client.set(execution_key, json.dumps(existing_state), ex=3600)
                    print(f"✅ [TaskSubgraph-Analysis] Successfully updated task {task_id} with analysis")
        
        return {"task_analysis": analysis}
        
    except Exception as e:
        print(f"❌ [TaskSubgraph] Task analysis failed: {e}")
        return {
            "task_analysis": {
                "needs_tasks": False,
                "reason": f"Analysis failed: {str(e)}",
                "tasks": []
            }
        }


async def task_execution_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    任务执行节点 - 直接执行任务，避免跨队列阻塞

    重要改进：不再发送到tools队列并等待，而是直接同步执行任务函数
    这避免了task_worker被阻塞等待tools队列的问题
    """
    task_analysis = state.get("task_analysis", {})
    tasks_to_execute = task_analysis.get("tasks", [])

    if not tasks_to_execute:
        print("⚠️ [TaskSubgraph] No tasks to execute")
        return {"task_results": {}}

    print(f"🚀 [TaskSubgraph] Executing {len(tasks_to_execute)} tasks CONCURRENTLY...")

    # 动态加载task registry（确保任务已注册）
    try:
        from task_worker.tasks import task_registry

        import inspect, asyncio, time, os

        results: dict[str, Any] = {}
        errors: dict[str, str] = {}

        # 并发 & 超时配置（环境变量可覆盖）
        max_concurrency = int(os.getenv("TASK_EXEC_MAX_CONCURRENCY", "8"))
        per_task_timeout = float(os.getenv("TASK_EXEC_TASK_TIMEOUT_SEC", "25"))
        sem = asyncio.Semaphore(max_concurrency)

        # 任务级性能指标
        per_task_metrics: dict[str, dict[str, Any]] = {}

        async def run_single_task(task_info: dict[str, Any]):
            """Validate + execute one task with limits, return (name, ok, payload)."""
            task_name = task_info.get("name", "")
            task_args = task_info.get("args", {}) or {}
            start_ts = time.time()

            try:
                validated_args = task_registry.validate_parameters(task_name, task_args)
                task = task_registry.get_task(task_name)
                if not task or not task.get("function"):
                    raise RuntimeError(f"Task {task_name} not found in registry")

                func = task["function"]

                async def _call():
                    if inspect.iscoroutinefunction(func):
                        return await func(**validated_args)
                    res = await asyncio.to_thread(func, **validated_args)
                    if inspect.isawaitable(res):
                        return await res
                    return res

                async with sem:
                    result_val = await asyncio.wait_for(_call(), timeout=per_task_timeout)

                duration = round(time.time() - start_ts, 3)
                per_task_metrics[task_name] = {"ok": True, "duration_sec": duration}
                print(f"  ✅ {task_name} completed in {duration}s")
                return task_name, True, result_val

            except asyncio.TimeoutError:
                duration = round(time.time() - start_ts, 3)
                err_msg = f"timeout>{per_task_timeout}s"
                per_task_metrics[task_name] = {"ok": False, "duration_sec": duration, "error": err_msg}
                print(f"  ❌ {task_name} timeout after {duration}s")
                return task_name, False, err_msg
            except Exception as exc:
                duration = round(time.time() - start_ts, 3)
                per_task_metrics[task_name] = {"ok": False, "duration_sec": duration, "error": str(exc)}
                print(f"  ❌ {task_name} error: {exc}")
                return task_name, False, str(exc)

        # 一次性并发执行
        task_outcomes = await asyncio.gather(*(run_single_task(t) for t in tasks_to_execute))

        for name, ok, payload in task_outcomes:
            if ok:
                results[name] = payload
            else:
                errors[name] = payload

        # 更新Redis状态（移除:state后缀）
        redis_client = state.get("_redis_client")
        if redis_client and state.get("_execution_id") and state.get("task_id"):
            execution_key = f"graph:{state['user_id']}:{state['_execution_id']}"
            task_id = state.get("task_id")
            
            # 获取现有的Redis state
            existing_state_json = await redis_client.get(execution_key)
            if existing_state_json:
                existing_state = json.loads(existing_state_json)
                # 更新task字段
                if task_id in existing_state:
                    existing_state[task_id]["task_results"] = {
                        "results": results,
                        "errors": errors
                    }
                    existing_state[task_id]["status"] = "executed"
                    existing_state[task_id]["updated_at"] = datetime.now().isoformat()
                    # 新增: 执行期性能
                    existing_state[task_id]["performance_execution"] = {
                        "per_task": per_task_metrics,
                        "concurrency": max_concurrency,
                        "per_task_timeout_sec": per_task_timeout,
                        "timestamp": datetime.now().isoformat()
                    }
                    
                    # 保存回Redis
                    print(f"📝 [TaskSubgraph-Execution] Updating Redis key: {execution_key}")
                    print(f"    ├─ Task ID: {task_id}")
                    print(f"    ├─ Results count: {len(results)}")
                    print(f"    └─ Errors count: {len(errors)}")
                    await redis_client.set(execution_key, json.dumps(existing_state), ex=3600)
                    print(f"✅ [TaskSubgraph-Execution] Successfully updated task {task_id} with results")
        
        print(f"📊 [TaskSubgraph] Execution complete: {len(results)} succeeded, {len(errors)} failed")
        
        return {
            "task_results": {
                "results": results,
                "errors": errors
            }
        }
        
    except ImportError as e:
        print(f"❌ [TaskSubgraph] Failed to import task_registry: {e}")
        return {"task_results": {}}


async def task_parallel_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    任务分析节点（简化）- 仅执行任务分析，不生成即时ACK
    """
    print("🚀 [TaskSubgraph] Starting analysis only (no immediate ack)")
    try:
        analysis_result = await task_analysis_node(state)
        return analysis_result
    except Exception as e:
        print(f"❌ [TaskSubgraph] Task analysis failed: {e}")
        return {
            "task_analysis": {
                "needs_tasks": False,
                "reason": str(e),
                "tasks": []
            }
        }


async def task_summary_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    任务总结节点 - 总结任务执行结果
    """
    task_results = state.get("task_results", {})
    
    if not task_results:
        default_msg = "未找到合适的工具来执行任务"
        return {"task_summary": default_msg, "summary_so_far": default_msg}
    
    print("📝 [TaskSubgraph] Summarizing task results...")
    
    # 准备结果描述
    results_desc = []
    
    # 成功的结果
    for task_name, result in task_results.get("results", {}).items():
        results_desc.append(f"✅ {task_name}: {json.dumps(result, ensure_ascii=False)}")
    
    # 失败的结果
    for task_name, error in task_results.get("errors", {}).items():
        results_desc.append(f"❌ {task_name}: {error}")
    
    if not results_desc:
        return {"task_summary": "没有任务执行结果", "summary_so_far": "没有任务执行结果"}
    
    results_text = "\n".join(results_desc)

    # ---------------------------
    # 构造 recent_ctx_preview（与 analysis 节点保持一致）
    # ---------------------------
    chat_history_text = state.get("chat_history") or ""

    import re as _re  # local import to avoid polluting global

    def _parse_tagged_ctx(ctx: str):
        pattern = _re.compile(r"<(用户|assistant[^>]*)>(.*?)</(用户|assistant)>", _re.S)
        msgs: list[dict[str, str]] = []
        for m in pattern.finditer(ctx):
            tag, content = m.group(1), m.group(2).strip()
            role = "user" if tag.startswith("用户") else "assistant"
            msgs.append({"role": role, "content": content})
        return msgs

    preview_lines: list[str] = []
    if chat_history_text:
        msgs = _parse_tagged_ctx(chat_history_text)
        pairs: list[tuple[str, str]] = []
        current_user: str | None = None
        for m in msgs:
            if m.get("role") == "user":
                current_user = m.get("content", "")
            elif m.get("role") == "assistant":
                pairs.append((current_user or "", m.get("content", "")))
                current_user = None
        last_pairs = pairs[-3:]
        for idx, (ui, resp) in enumerate(last_pairs, start=max(0, len(pairs) - len(last_pairs))):
            preview_lines.append(f"[{idx}] 用户: {ui} → AI: {resp}")

    if not preview_lines:
        preview_lines.append("(no recent ctx)")

    recent_ctx_preview = "\n".join(preview_lines)

    # 使用 Jinja 模板渲染总结 Prompt
    from pathlib import Path
    from jinja2 import Environment, FileSystemLoader

    _TPL_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
    env = Environment(loader=FileSystemLoader(str(_TPL_DIR)), autoescape=False)

    try:
        tpl = env.get_template("task_templates/task_summary_prompt.j2")
        summary_prompt = tpl.render(
            user_input=state.get("user_input", ""),
            results_text=results_text,
            recent_ctx_preview=recent_ctx_preview,
        )
    except Exception as e:
        print(f"⚠️ [TaskSubgraph] Failed to load Jinja template for task_summary ({e}); fallback to f-string")
        summary_prompt = f"""请简洁地总结以下任务执行结果，用自然语言描述：\n\n用户请求: {state.get('user_input', '')}\n\n任务执行结果:\n{results_text}\n\n要求：\n1. 提取关键信息\n2. 用用户能理解的方式描述\n3. 如果有错误，简单说明\n4. 不超过100字\n\n直接输出总结内容。"""
    
    # 使用新的配置系统
    llm_config = get_llm_config("task")
    llm_provider = llm_config["provider"]
    llm_model = llm_config["model"]
    llm_api_key = llm_config["api_key"]
    
    try:
        # 记录开始时间
        start_time = time.time()
        
        payload = {
            "model": llm_model,
            "messages": [
                {"role": "system", "content": "你是一个任务结果总结助手"},
                {"role": "user", "content": summary_prompt}
            ],
            "temperature": 0.3,
            "max_tokens": 200
        }
        
        # Qwen特定配置 - 只在使用Qwen时添加thinking参数
        if llm_provider == "qwen":
            payload["thinking"] = False
        
        llm_response: LLMResponse = send_llm_request(
            payload=payload,
            provider=llm_provider,
            api_key=llm_api_key,
            task_id=state.get("_execution_id"),  # 添加 task_id（使用内部字段）
            user_id=state.get("user_id"),        # 添加 user_id
            request_type="subgraph-task_summary" # 标准化 request_type (任务总结阶段)
        )
        
        # 计算延迟
        latency = time.time() - start_time
        
        summary = llm_response.content.strip()
        
        print(f"✅ [TaskSubgraph] Summary generated: {summary[:80]}...")
        
        # 构建性能数据
        performance_data = {
            "model": llm_model,
            "provider": llm_provider,
            "latency": latency,
            "tokens": {
                "prompt": llm_response.usage.get('input_tokens') if hasattr(llm_response, 'usage') else None,
                "completion": llm_response.usage.get('output_tokens') if hasattr(llm_response, 'usage') else None,
                "total": llm_response.usage.get('total_tokens') if hasattr(llm_response, 'usage') else None
            },
            "timestamp": datetime.now().isoformat()
        }
        
        # 记录prompt（如果启用）
        if os.getenv("RECORD_LLM_PROMPTS", "false").lower() == "true":
            performance_data["prompt"] = payload
        
        # 更新Redis状态（移除:state后缀）
        redis_client = state.get("_redis_client")
        if redis_client and state.get("_execution_id") and state.get("task_id"):
            execution_key = f"graph:{state['user_id']}:{state['_execution_id']}"
            task_id = state.get("task_id")
            
            # 获取现有的Redis state
            existing_state_json = await redis_client.get(execution_key)
            if existing_state_json:
                existing_state = json.loads(existing_state_json)
                # 更新task字段
                if task_id in existing_state:
                    existing_state[task_id]["task_summary"] = summary
                    existing_state[task_id]["performance_summary"] = performance_data  # 添加性能数据
                    existing_state[task_id]["status"] = "completed"
                    existing_state[task_id]["completed_at"] = datetime.now().isoformat()
                    
                    # 保存回Redis
                    print(f"📝 [TaskSubgraph-Summary] Updating Redis key: {execution_key}")
                    print(f"    ├─ Task ID: {task_id}")
                    print(f"    ├─ Summary: {summary[:50]}...")
                    print(f"    └─ Performance: {latency:.2f}s, {performance_data['tokens']['total']} tokens")
                    await redis_client.set(execution_key, json.dumps(existing_state), ex=3600)
                    print(f"✅ [TaskSubgraph-Summary] Successfully updated task {task_id} with summary")
            
            # 注意：不更新response，summary只是内部使用
        
        # 返回总结，供Ego使用
        return {
            "task_summary": summary,
            "summary_so_far": summary,  # 传递给主图
            "task_execution": {
                "task_id": state.get("task_id"),
                "tasks_executed": len(task_results.get("results", {})),
                "tasks_failed": len(task_results.get("errors", {})),
                "summary": summary
            }
        }
        
    except Exception as e:
        print(f"❌ [TaskSubgraph] Summary generation failed: {e}")
        
        # 降级处理
        simple_summary = f"执行了{len(task_results.get('results', {}))}个任务"
        if task_results.get("errors"):
            simple_summary += f"，{len(task_results.get('errors', {}))}个失败"
        
        return {
            "task_summary": simple_summary,
            "summary_so_far": simple_summary,
            "task_execution": {
                "task_id": state.get("task_id"),
                "summary": simple_summary
            }
        }


async def task_combine_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    组合节点 - 将所有task结果组合成一个完整对象并写入Redis
    """
    task_id = state.get("task_id")
    
    # 写入Redis - 使用task_id作为主键，包含所有字段
    redis_client = state.get("_redis_client")
    if redis_client and state.get("_execution_id"):
        # 保存到主图的Redis key（移除:state后缀）
        execution_key = f"graph:{state.get('user_id')}:{state.get('_execution_id')}"
        
        # 获取现有的Redis state
        existing_state_json = await redis_client.get(execution_key)
        if existing_state_json:
            existing_state = json.loads(existing_state_json)
        else:
            existing_state = {}
        
        # 从Redis中获取包含性能数据的完整task对象
        if task_id in existing_state:
            # 从Redis获取完整的task数据（包括性能字段）
            task_object = existing_state[task_id].copy()
            # 确保基本字段也更新为最新值
            task_object["task_id"] = task_id
            task_object["task_analysis"] = state.get("task_analysis", task_object.get("task_analysis", {}))
            task_object["task_results"] = state.get("task_results", task_object.get("task_results", {}))
            # 保证task_summary非空
            summary_in_state = state.get("task_summary", task_object.get("task_summary", ""))
            if not summary_in_state:
                summary_in_state = "未找到合适的工具来执行任务"
            task_object["task_summary"] = summary_in_state
            task_object["status"] = "completed"
            task_object["completed_at"] = datetime.now().isoformat()
        else:
            # 如果Redis中没有，创建新的对象
            task_object = {
                "task_id": task_id,
                "task_analysis": state.get("task_analysis", {}),
                "task_results": state.get("task_results", {}),
                "task_summary": state.get("task_summary", ""),
                "status": "completed",
                "completed_at": datetime.now().isoformat()
            }
        
        # 更新Redis中的task字段
        existing_state[task_id] = task_object
        
        # 保存回Redis
        print(f"📝 [TaskSubgraph-Combine] Final write to Redis key: {execution_key}")
        print(f"    ├─ Task ID: {task_id}")
        print(f"    ├─ Has task_analysis: {bool(task_object.get('task_analysis'))}")
        print(f"    ├─ Has task_results: {bool(task_object.get('task_results'))}")
        print(f"    ├─ Has task_summary: {bool(task_object.get('task_summary'))}")
        print(f"    ├─ Has performance_analysis: {bool(task_object.get('performance_analysis'))}")
        print(f"    ├─ Has performance_summary: {bool(task_object.get('performance_summary'))}")
        print(f"    ├─ Has performance_immediate: {bool(task_object.get('performance_immediate'))}")
        print(f"    └─ Complete object being saved under key '{task_id}'")
        await redis_client.set(execution_key, json.dumps(existing_state), ex=3600)
        print(f"✅ [TaskSubgraph-Combine] Successfully saved complete task {task_id} to Redis")
        
        # 验证写入
        verification = await redis_client.get(execution_key)
        if verification:
            parsed = json.loads(verification)
            if task_id in parsed:
                print(f"✓ [TaskSubgraph-Combine] Verified: Task {task_id} exists in Redis")
                print(f"    └─ Fields: {list(parsed[task_id].keys())}")
            else:
                print(f"⚠️ [TaskSubgraph-Combine] Warning: Task {task_id} NOT found in Redis after write!")
    
    # 返回以task_id为key的完整对象（仅用于主图内部使用）
    # 注意：task_object 现在包含了所有字段，包括性能数据
    return_data = {
        task_id: task_object,  # 动态key，如 task_5ce3ea，包含完整数据
        "summary_so_far": task_object.get("task_summary", ""),  # 从task_object中获取summary！
        "task_execution": state.get("task_execution", {})  # 保留给主图使用
    }
    print(f"📤 [TaskSubgraph-Combine] Returning to main graph:")
    print(f"    ├─ Dynamic key: {task_id}")
    print(f"    ├─ summary_so_far: {return_data.get('summary_so_far', '')[:50]}...")
    print(f"    └─ task_execution fields: {list(return_data.get('task_execution', {}).keys())}")
    return return_data


# ===========================
# 创建Task子图
# ===========================

def create_task_subgraph():
    """
    创建Task子图
    
    流程：
    1. task_entry: 创建task_id和task_response_id
    2. task_parallel: 并行执行即时响应和任务分析
    3. task_execution: 执行任务（如果需要）
    4. task_summary: 总结结果
    5. task_combine: 组合所有结果
    """
    # 创建子图
    graph = StateGraph(TaskSubgraphInternal)
    
    # 添加节点
    graph.add_node("task_entry", task_entry_node)
    graph.add_node("task_parallel", task_parallel_node)  # 新的并行节点
    graph.add_node("task_execution", task_execution_node)
    graph.add_node("task_summary", task_summary_node)
    graph.add_node("task_combine", task_combine_node)  # 最终组合节点
    
    # 设置入口
    graph.set_entry_point("task_entry")
    
    # 定义边
    graph.add_edge("task_entry", "task_parallel")  # entry -> parallel
    
    # 条件边：基于并行节点的分析结果决定是否执行任务
    def route_after_parallel(state):
        analysis = state.get("task_analysis", {})
        if analysis.get("needs_tasks", False) and analysis.get("tasks"):
            return "execute"
        return "combine"  # 不需要执行，直接组合
    
    graph.add_conditional_edges(
        "task_parallel",
        route_after_parallel,
        {
            "execute": "task_execution",
            "combine": "task_combine"
        }
    )
    
    graph.add_edge("task_execution", "task_summary")
    graph.add_edge("task_summary", "task_combine")  # 总结后进入组合
    graph.add_edge("task_combine", END)  # 组合后结束
    
    # 编译并返回
    return graph.compile()


# ===========================
# 测试
# ===========================

if __name__ == "__main__":
    import asyncio
    
    async def test_subgraph():
        # 测试数据
        test_state = {
            "user_id": "test_user",
            "user_input": "北京天气怎么样",
            "judge_node": {
                "intent": {
                    "intent_type": "task",
                    "reasoning": "用户询问天气信息"
                }
            }
        }
        
        # 创建并执行子图
        # 注意：task_execution_node 现在直接执行任务，不再发送到tools队列
        subgraph = create_task_subgraph()
        result = await subgraph.ainvoke(test_state)
        
        print("\n" + "="*60)
        print("Task Subgraph Test Result:")
        print("="*60)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    
    asyncio.run(test_subgraph())