"""
Tool Dispatch Node - 工具调度节点
负责分析、执行和总结工具调用
当Judge节点判断intent_type=task时触发
"""

import os
import json
import asyncio
from datetime import datetime
from typing import Dict, Any, List, Optional, TypedDict, Tuple

# Import centralized LLM client and config
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from utils.llm_client import send_llm_request, LLMResponse
from utils.llm_config import get_llm_config


# ===========================
# State定义 - 本节点专用
# ===========================

class ToolDispatchNodeInput(TypedDict):
    """Tool Dispatch节点的输入state"""
    # 必需字段
    user_id: str                    # 用户唯一标识
    user_input: str                  # 用户当前输入
    
    # 从其他节点获取
    judge_node: Dict[str, Any]       # Judge节点的输出
    memory_retrieval_node: Optional[Dict[str, Any]]  # Memory节点的输出


class ToolAnalysisResult(TypedDict):
    """工具分析结果"""
    needs_tools: bool                # 是否需要工具
    tools_needed: List[Dict[str, Any]]  # 需要的工具列表 [{"name": "weather", "args": {"city": "北京"}}]
    analysis_reasoning: str          # 分析理由
    llm_latency_ms: float           # LLM调用延迟
    llm_tokens_used: int            # 使用的token数


class ToolExecutionResult(TypedDict):
    """工具执行结果"""
    tool_results_map: Dict[str, Any]    # 工具执行结果 {"weather": {result}}
    tool_errors: Dict[str, str]         # 工具错误信息
    tools_completed: List[str]          # 成功完成的工具
    failed_tools: List[str]             # 失败的工具
    execution_time_ms: Dict[str, float] # 各工具执行时间


class ToolSummaryResult(TypedDict):
    """工具总结结果"""
    summary: str                     # 总结文本
    formatted_results: List[str]     # 格式化的结果列表
    llm_latency_ms: float           # LLM调用延迟
    llm_tokens_used: int            # 使用的token数


class LLMCallRecord(TypedDict):
    """LLM调用记录"""
    model: str                       # 使用的模型
    provider: str                    # 提供商
    prompt_tokens: int               # prompt的token数
    completion_tokens: int           # completion的token数
    total_tokens: int               # 总token数
    latency_ms: float               # 调用延迟(毫秒)
    timestamp: str                   # 调用时间戳


class NodePerformance(TypedDict):
    """节点性能指标"""
    execution_time_ms: float         # 执行时间
    llm_calls: int                   # LLM调用次数
    total_tokens: int               # 总tokens
    llm_call_records: List[LLMCallRecord]  # 详细的LLM调用记录
    tool_execution_time_ms: float   # 工具执行总时间


class NodeError(TypedDict):
    """节点错误信息"""
    has_error: bool
    error_message: Optional[str]
    error_type: Optional[str]
    error_phase: Optional[str]      # analysis/execution/summary


class ToolDispatchNodeOutput(TypedDict):
    """Tool Dispatch节点的标准输出格式"""
    analysis: Optional[ToolAnalysisResult]     # 分析结果
    execution: Optional[ToolExecutionResult]   # 执行结果
    summary: Optional[ToolSummaryResult]       # 总结结果
    performance: NodePerformance                # 性能指标
    error: NodeError                            # 错误信息


# ============================================================================
# Prompt Templates
# ============================================================================

TOOL_ANALYSIS_TEMPLATE = """你是一个精准的工具分析器。基于用户输入和可用工具，分析需要调用哪些工具。

## 可用工具列表
{tools_info}

## 用户输入
{user_input}

## 用户意图
{intent}

## 记忆上下文
{memory_context}

## 分析要求

1. 仔细分析用户输入，判断是否需要调用工具
2. 如果需要工具，选择合适的工具并提取参数
3. 确保参数符合工具的要求（类型、必需性等）
4. 可以同时调用多个工具

输出JSON格式:
```json
{{
  "needs_tools": true/false,
  "reason": "判断理由",
  "tools": [
    {{
      "name": "工具名称",
      "args": {{
        "参数名": "参数值"
      }}
    }}
  ]
}}
```

注意:
- 如果不需要工具，tools为空数组
- 参数必须符合工具的schema定义
- 优先从用户输入中提取参数
"""


TOOL_SUMMARY_TEMPLATE = """请将以下工具执行结果总结成简洁的回复。

## 工具执行结果
{tool_results}

## 用户原始问题
{user_input}

## 总结要求

1. 提取关键信息
2. 用自然语言描述结果
3. 如果有错误，说明错误原因
4. 保持简洁，不超过200字

直接输出总结内容，不需要其他格式。
"""


# ============================================================================
# Tool Dispatch Node Implementation
# ============================================================================

class ToolDispatchNode:
    """Tool Dispatch节点 - 工具调度与执行"""
    
    def __init__(self):
        # 使用新的配置系统
        self.llm_config = get_llm_config("tool_dispatch")
        self.llm_provider = self.llm_config["provider"]
        self.llm_model = self.llm_config["model"]
        self.llm_api_key = self.llm_config["api_key"]
            
        self.temperature = 0.3
        self.max_tokens = 512
        self.enable_thinking = False
        
        # Task registry 延迟加载
        self._task_registry = None
        self._task_registry_checked = False
        
    def _load_task_registry(self):
        """动态加载task_registry"""
        if self._task_registry_checked:
            return self._task_registry
            
        self._task_registry_checked = True
        try:
            from task_worker.tasks import task_registry
            self._task_registry = task_registry
            print(f"✅ [TOOL_DISPATCH] Task registry loaded with {len(task_registry.list_task_names())} tasks")
            return task_registry
        except ImportError as e:
            print(f"⚠️ [TOOL_DISPATCH] Task registry not available: {e}")
            return None
    
    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行工具调度节点
        
        Args:
            state: 输入状态字典
            
        Returns:
            包含tool_dispatch_node输出的字典
        """
        start_time = datetime.now()
        
        # 初始化输出结构
        output: ToolDispatchNodeOutput = {
            "analysis": None,
            "execution": None,
            "summary": None,
            "performance": {
                "execution_time_ms": 0.0,
                "llm_calls": 0,
                "total_tokens": 0,
                "llm_call_records": [],
                "tool_execution_time_ms": 0.0
            },
            "error": {
                "has_error": False,
                "error_message": None,
                "error_type": None,
                "error_phase": None
            }
        }
        
        try:
            # 获取judge的判断结果
            judge_output = state.get("judge_node", {})
            intent = judge_output.get("intent", {})
            
            # 由于路由已经保证只有task类型才会调用此节点，直接处理
            print(f"🛠️ [TOOL_DISPATCH] Processing tool request for: {state.get('user_input', '')}")
            
            # Phase 1: 分析需要的工具
            analysis_result = await self._analyze_tools(state, output)
            output["analysis"] = analysis_result
            
            if not analysis_result or not analysis_result.get("needs_tools", False):
                print("🔀 [TOOL_DISPATCH] Analysis determined no tools needed")
                # 计算总执行时间
                output["performance"]["execution_time_ms"] = (datetime.now() - start_time).total_seconds() * 1000
                return {"tool_dispatch_node": output}
            
            # Phase 2: 执行工具
            execution_result = await self._execute_tools(analysis_result, output)
            output["execution"] = execution_result
            
            if not execution_result or not execution_result.get("tools_completed"):
                print("⚠️ [TOOL_DISPATCH] No tools completed successfully")
                # 计算总执行时间
                output["performance"]["execution_time_ms"] = (datetime.now() - start_time).total_seconds() * 1000
                return {"tool_dispatch_node": output}
            
            # Phase 3: 总结结果
            summary_result = await self._summarize_results(
                execution_result, 
                state.get("user_input", ""),
                output
            )
            output["summary"] = summary_result
            
        except Exception as e:
            output["error"]["has_error"] = True
            output["error"]["error_message"] = str(e)
            output["error"]["error_type"] = type(e).__name__
            print(f"❌ [TOOL_DISPATCH] Error: {e}")
        
        # 计算总执行时间
        output["performance"]["execution_time_ms"] = (datetime.now() - start_time).total_seconds() * 1000
        
        # 返回符合v5规范的输出
        return {"tool_dispatch_node": output}
    
    async def _analyze_tools(self, state: Dict[str, Any], output: Dict[str, Any]) -> Optional[ToolAnalysisResult]:
        """
        Phase 1: 分析需要的工具
        """
        try:
            # 加载task registry
            registry = self._load_task_registry()
            if not registry:
                print("⚠️ [TOOL_DISPATCH] No task registry available")
                return {
                    "needs_tools": False,
                    "tools_needed": [],
                    "analysis_reasoning": "Task registry not available",
                    "llm_latency_ms": 0.0,
                    "llm_tokens_used": 0
                }
            
            # 获取所有任务的schema
            task_schemas = registry.get_all_schemas()
            if not task_schemas:
                print("⚠️ [TOOL_DISPATCH] No tasks available")
                return {
                    "needs_tools": False,
                    "tools_needed": [],
                    "analysis_reasoning": "No tasks registered",
                    "llm_latency_ms": 0.0,
                    "llm_tokens_used": 0
                }
            
            # 构建工具描述
            tools_info_parts = []
            for schema in task_schemas:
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
                    
                    param_line = f"  - {prop_name} ({prop_type}, {required_text}): {prop_desc}"
                    if prop_info.get("default") is not None:
                        param_line += f" [默认: {prop_info['default']}]"
                    param_lines.append(param_line)
                
                tool_desc = f"- **{name}**: {description}"
                if param_lines:
                    tool_desc += "\n" + "\n".join(param_lines)
                tools_info_parts.append(tool_desc)
            
            tools_info = "\n\n".join(tools_info_parts)
            
            # 获取相关信息
            judge_output = state.get("judge_node", {})
            intent_info = judge_output.get("intent", {})
            memory_output = state.get("memory_retrieval_node", {})
            memory_context = self._prepare_memory_context(memory_output)
            
            # 构建prompt
            prompt = TOOL_ANALYSIS_TEMPLATE.format(
                tools_info=tools_info,
                user_input=state.get("user_input", ""),
                intent=intent_info.get("intent_type", "") + " - " + intent_info.get("reasoning", ""),
                memory_context=memory_context if memory_context else "无历史记忆"
            )
            
            # 调用LLM
            llm_start = datetime.now()
            
            payload = {
                "model": self.llm_model,
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"分析这个请求需要哪些工具: {state.get('user_input', '')}"}
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "response_format": {"type": "json_object"}
            }
            
            # Qwen配置
            payload["thinking"] = self.enable_thinking
            
            llm_response: LLMResponse = send_llm_request(
                payload=payload,
                provider=self.llm_provider,
                api_key=self.llm_api_key,
                task_id=state.get("_execution_id"),  # 添加 task_id
                user_id=state.get("user_id"),       # 添加 user_id
                request_type="graph-tool_dispatch"  # 标准化 request_type
            )
            
            llm_latency_ms = (datetime.now() - llm_start).total_seconds() * 1000
            
            # 解析响应
            content = llm_response.content.strip()
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()
            
            decision = json.loads(content)
            
            # 记录LLM调用
            llm_record: LLMCallRecord = {
                "model": self.llm_model,
                "provider": self.llm_provider,
                "prompt_tokens": llm_response.usage.get("input_tokens", 0),
                "completion_tokens": llm_response.usage.get("output_tokens", 0),
                "total_tokens": llm_response.usage.get("total_tokens", 0),
                "latency_ms": llm_latency_ms,
                "timestamp": datetime.now().isoformat()
            }
            
            # 记录prompt（如果启用）
            if os.getenv("RECORD_LLM_PROMPTS", "false").lower() == "true":
                llm_record["prompt"] = payload
            
            # 更新性能指标
            output["performance"]["llm_calls"] += 1
            output["performance"]["total_tokens"] += llm_record["total_tokens"]
            output["performance"]["llm_call_records"].append(llm_record)
            
            # 构建结果
            result: ToolAnalysisResult = {
                "needs_tools": bool(decision.get("needs_tools", False)),
                "tools_needed": decision.get("tools", []),
                "analysis_reasoning": decision.get("reason", ""),
                "llm_latency_ms": llm_latency_ms,
                "llm_tokens_used": llm_record["total_tokens"]
            }
            
            print(f"📋 [TOOL_DISPATCH] Analysis complete: {len(result['tools_needed'])} tools needed")
            for tool in result["tools_needed"]:
                print(f"  - {tool.get('name', 'unknown')}: {tool.get('args', {})}")
            
            return result
            
        except Exception as e:
            print(f"❌ [TOOL_DISPATCH] Analysis failed: {e}")
            output["error"]["error_phase"] = "analysis"
            raise
    
    async def _execute_tools(self, analysis: ToolAnalysisResult, output: Dict[str, Any]) -> Optional[ToolExecutionResult]:
        """
        Phase 2: 执行工具
        """
        try:
            tools_to_execute = analysis.get("tools_needed", [])
            if not tools_to_execute:
                return None
            
            print(f"🚀 [TOOL_DISPATCH] Executing {len(tools_to_execute)} tools")
            
            registry = self._load_task_registry()
            if not registry:
                raise ValueError("Task registry not available")
            
            # 定义执行单个工具的函数
            async def execute_single_tool(tool_info: Dict) -> Tuple[str, Any, Optional[str], float]:
                """执行单个工具，返回(工具名, 结果, 错误, 耗时)"""
                tool_start = datetime.now()
                tool_name = tool_info.get("name", "")
                tool_args = tool_info.get("args", {})
                
                try:
                    # 验证参数
                    validated_args = registry.validate_parameters(tool_name, tool_args)
                    
                    # 使用graph_worker的Celery应用发送任务到task_worker
                    from graph_worker.celery_app import celery_app
                    celery_task_name = f"tasks.{tool_name}"
                    print(f"📤 [TOOL_DISPATCH] Submitting '{tool_name}' to Celery as '{celery_task_name}'")
                    async_result = celery_app.send_task(
                        celery_task_name,
                        kwargs=validated_args,
                        queue='task_worker'
                    )
                    
                    # 等待Celery任务完成（使用轮询避免阻塞）
                    max_wait_time = 180  # 最大等待3分钟
                    poll_interval = 0.1  # 100ms轮询一次
                    elapsed = 0
                    
                    while elapsed < max_wait_time:
                        if async_result.ready():
                            # 任务完成，获取结果
                            if async_result.successful():
                                result = async_result.result
                                execution_time = (datetime.now() - tool_start).total_seconds() * 1000
                                print(f"✅ [TOOL_DISPATCH] Tool '{tool_name}' completed via Celery in {execution_time:.2f}ms")
                                return tool_name, result, None, execution_time
                            else:
                                # 任务失败
                                error_msg = str(async_result.info)
                                execution_time = (datetime.now() - tool_start).total_seconds() * 1000
                                print(f"❌ [TOOL_DISPATCH] Tool '{tool_name}' failed in Celery: {error_msg}")
                                return tool_name, None, error_msg, execution_time
                        
                        # 继续等待
                        await asyncio.sleep(poll_interval)
                        elapsed += poll_interval
                    
                    # 超时
                    execution_time = (datetime.now() - tool_start).total_seconds() * 1000
                    error_msg = f"Celery task timeout after {max_wait_time}s"
                    print(f"⏱️ [TOOL_DISPATCH] Tool '{tool_name}' timeout: {error_msg}")
                    
                    # 尝试取消任务
                    try:
                        async_result.revoke(terminate=True)
                    except:
                        pass
                    
                    return tool_name, None, error_msg, execution_time
                    
                except Exception as e:
                    execution_time = (datetime.now() - tool_start).total_seconds() * 1000
                    error_msg = str(e)
                    print(f"❌ [TOOL_DISPATCH] Tool '{tool_name}' failed: {error_msg}")
                    return tool_name, None, error_msg, execution_time
            
            # 并行执行所有工具
            tasks = [execute_single_tool(tool) for tool in tools_to_execute]
            results = await asyncio.gather(*tasks)
            
            # 整理结果
            result: ToolExecutionResult = {
                "tool_results_map": {},
                "tool_errors": {},
                "tools_completed": [],
                "failed_tools": [],
                "execution_time_ms": {}
            }
            
            total_tool_time = 0.0
            for tool_name, tool_result, error, exec_time in results:
                result["execution_time_ms"][tool_name] = exec_time
                total_tool_time += exec_time
                
                if error:
                    result["tool_errors"][tool_name] = error
                    result["failed_tools"].append(tool_name)
                else:
                    result["tool_results_map"][tool_name] = tool_result
                    result["tools_completed"].append(tool_name)
            
            # 更新性能指标
            output["performance"]["tool_execution_time_ms"] = total_tool_time
            
            print(f"📊 [TOOL_DISPATCH] Execution complete: {len(result['tools_completed'])} succeeded, "
                  f"{len(result['failed_tools'])} failed")
            
            return result
            
        except Exception as e:
            print(f"❌ [TOOL_DISPATCH] Execution failed: {e}")
            output["error"]["error_phase"] = "execution"
            raise
    
    async def _summarize_results(self, execution: ToolExecutionResult, user_input: str, output: Dict[str, Any]) -> Optional[ToolSummaryResult]:
        """
        Phase 3: 总结工具执行结果
        """
        try:
            # 准备工具结果描述
            results_parts = []
            
            # 成功的工具
            for tool_name in execution.get("tools_completed", []):
                result = execution["tool_results_map"].get(tool_name, {})
                results_parts.append(f"✅ {tool_name}:\n{json.dumps(result, ensure_ascii=False, indent=2)}")
            
            # 失败的工具
            for tool_name in execution.get("failed_tools", []):
                error = execution["tool_errors"].get(tool_name, "Unknown error")
                results_parts.append(f"❌ {tool_name}: {error}")
            
            if not results_parts:
                return {
                    "summary": "没有工具执行结果",
                    "formatted_results": [],
                    "llm_latency_ms": 0.0,
                    "llm_tokens_used": 0
                }
            
            tool_results_str = "\n\n".join(results_parts)
            
            # 构建prompt
            prompt = TOOL_SUMMARY_TEMPLATE.format(
                tool_results=tool_results_str,
                user_input=user_input
            )
            
            # 调用LLM
            llm_start = datetime.now()
            
            payload = {
                "model": self.llm_model,
                "messages": [
                    {"role": "system", "content": "你是一个工具结果总结助手，请简洁地总结工具执行结果。"},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.2,  # 降低温度以获得更稳定的总结
                "max_tokens": 300
            }
            
            # Qwen配置
            payload["thinking"] = self.enable_thinking
            
            llm_response: LLMResponse = send_llm_request(
                payload=payload,
                provider=self.llm_provider,
                api_key=self.llm_api_key,
                task_id=state.get("_execution_id"),  # 添加 task_id
                user_id=state.get("user_id"),       # 添加 user_id
                request_type="graph-tool_dispatch"  # 标准化 request_type
            )
            
            llm_latency_ms = (datetime.now() - llm_start).total_seconds() * 1000
            
            # 记录LLM调用
            llm_record: LLMCallRecord = {
                "model": self.llm_model,
                "provider": self.llm_provider,
                "prompt_tokens": llm_response.usage.get("input_tokens", 0),
                "completion_tokens": llm_response.usage.get("output_tokens", 0),
                "total_tokens": llm_response.usage.get("total_tokens", 0),
                "latency_ms": llm_latency_ms,
                "timestamp": datetime.now().isoformat()
            }
            
            # 记录prompt（如果启用）
            if os.getenv("RECORD_LLM_PROMPTS", "false").lower() == "true":
                llm_record["prompt"] = payload
            
            # 更新性能指标
            output["performance"]["llm_calls"] += 1
            output["performance"]["total_tokens"] += llm_record["total_tokens"]
            output["performance"]["llm_call_records"].append(llm_record)
            
            # 构建结果
            summary = llm_response.content.strip()
            
            result: ToolSummaryResult = {
                "summary": summary,
                "formatted_results": results_parts,
                "llm_latency_ms": llm_latency_ms,
                "llm_tokens_used": llm_record["total_tokens"]
            }
            
            print(f"📝 [TOOL_DISPATCH] Summary generated ({len(summary)} chars)")
            
            return result
            
        except Exception as e:
            print(f"❌ [TOOL_DISPATCH] Summary failed: {e}")
            output["error"]["error_phase"] = "summary"
            # 即使总结失败，也返回基本结果
            return {
                "summary": "工具执行完成，但总结生成失败",
                "formatted_results": results_parts if 'results_parts' in locals() else [],
                "llm_latency_ms": 0.0,
                "llm_tokens_used": 0
            }
    
    def _prepare_memory_context(self, memory_output: Optional[Dict]) -> str:
        """准备记忆上下文"""
        if not memory_output:
            return ""
        
        memory = memory_output.get("memory", {})
        conversations = memory.get("conversations", [])
        
        if not conversations:
            return ""
        
        # 只取最近3条对话
        recent = conversations[:3]
        context_parts = []
        
        for conv in recent:
            user_input = conv.get("user_input", "")
            response = conv.get("response", "")
            if len(user_input) > 100:
                user_input = user_input[:100] + "..."
            if len(response) > 100:
                response = response[:100] + "..."
            context_parts.append(f"用户: {user_input}\nAI: {response}")
        
        return "\n\n".join(context_parts)


# ============================================================================
# Graph Node Function
# ============================================================================

async def tool_dispatch_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Tool Dispatch节点函数 - 供LangGraph调用
    
    Args:
        state: 当前图状态（只读）
        
    Returns:
        Dict: 本节点的输出数据
    """
    # 创建并执行tool dispatch节点
    dispatcher = ToolDispatchNode()
    return await dispatcher.execute(state)


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    import asyncio
    
    async def test_tool_dispatch():
        # 模拟状态
        test_state = {
            "user_id": "test_user",
            "user_input": "北京天气怎么样",
            "judge_node": {
                "intent": {
                    "intent_type": "task",
                    "reasoning": "用户询问天气信息"
                }
            },
            "memory_retrieval_node": {
                "memory": {
                    "conversations": []
                }
            }
        }
        
        dispatcher = ToolDispatchNode()
        result = await dispatcher.execute(test_state)
        
        print("\n测试结果:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    
    asyncio.run(test_tool_dispatch())