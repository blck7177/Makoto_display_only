"""
DEPRECATED 🚫  — Judge Node is no longer used in the current graph.

保留此文件仅为历史兼容和单元测试，主图 (graph_worker/graph.py) 已删除对 Judge
节点的调用逻辑，所有意图判断/工具分流均改由 Memory → Ego 直接完成，或
由 ego_rational + task_dispatcher_node 触发。

‼️ 任何新的开发请勿再依赖此节点。
"""

import os
import json
from datetime import datetime
from typing import Dict, Any, List, Optional, TypedDict

# Import centralized LLM client and config
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from utils.llm_client import send_llm_request, LLMResponse
from utils.llm_config import get_llm_config


# ===========================
# State定义 - 本节点专用
# ===========================

class JudgeNodeInput(TypedDict):
    """Judge节点的输入state"""
    # 必需字段
    user_id: str                    # 用户唯一标识
    user_input: str                  # 用户当前输入
    
    # 可选字段 - 从memory_retrieval_node获取
    memory_retrieval_node: Optional[Dict[str, Any]]  # Memory节点的输出
    mental_state: Optional[Dict[str, Any]]           # 心理状态


class IntentClassification(TypedDict):
    """意图分类结果"""
    intent_type: str                 # 意图类型: chat/knowledge/task/personal_opinion/clarify
    intent_category: str             # 细分类别
    confidence: float                # 置信度 0-1
    reasoning: str                   # 判断理由
    search_query: Optional[str]      # 搜索查询（knowledge用于web搜索，personal_opinion用于What is格式）


class JudgeMetadata(TypedDict):
    """判断元数据"""
    decision_time: str               # 决策时间
    llm_model: str                   # 使用的模型
    llm_provider: str               # LLM提供商
    memory_context_used: bool        # 是否使用了记忆上下文
    tasks_available_count: int       # 可用任务数量
    task_matched: bool              # 是否成功匹配到任务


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


class NodeError(TypedDict):
    """节点错误信息"""
    has_error: bool
    error_message: Optional[str]
    error_type: Optional[str]


class JudgeNodeOutput(TypedDict):
    """Judge节点的标准输出格式"""
    intent: IntentClassification     # 意图分类结果
    metadata: JudgeMetadata          # 元数据
    performance: NodePerformance     # 性能指标
    error: NodeError                 # 错误信息


# ============================================================================
# Constants
# ============================================================================

# 意图类型常量
INTENT_TYPE_CHAT = "chat"                       # 闲聊对话
INTENT_TYPE_KNOWLEDGE = "knowledge"             # 知识问答
INTENT_TYPE_TASK = "task"                       # 任务执行
INTENT_TYPE_PERSONAL_OPINION = "personal_opinion"  # 个人观点
INTENT_TYPE_CLARIFY = "clarify"                 # 需要澄清

# LLM判断提示词模板 - 包含5种意图类型
INTENT_DETECTION_TEMPLATE = """你是一个精准的用户意图分析器。分析用户输入并判断其意图类型。

## 意图类型定义

1. **chat** - 闲聊对话
   - 打招呼、日常寒暄、情感表达
   - 社交性质的对话，如"你好"、"今天天气不错"、"我很开心"
   - 不需要具体信息或执行任务的轻松交流
   
2. **knowledge** - 知识问答
   - 寻求客观事实、信息或解释
   - 关于概念、定义、历史、科学等知识性问题
   - 例如："什么是人工智能？"、"地球有多大？"、"Python是什么时候发明的？"
   - 可以通过知识库或搜索回答的问题
   
3. **task** - 任务执行
   - 需要执行具体操作或调用工具
   - 明确的动作指令，如查询天气、搜索信息、执行计算等
   - 例如："北京天气怎么样"、"帮我查一下明天的天气"、"上海今天多少度"
   - 需要调用外部工具或API完成的任务
   
4. **personal_opinion** - 个人观点
   - 询问AI的个人看法、偏好或主观评价
   - 关于价值判断、审美、推荐等主观性问题
   - 例如："你觉得哪个编程语言最好？"、"你喜欢什么音乐？"、"你认为未来会怎样？"
   - 注意：这与knowledge的区别在于，knowledge寻求客观事实，而personal_opinion寻求主观看法
   
5. **clarify** - 需要澄清
   - 输入模糊不清、信息不足或有歧义
   - 缺少关键信息无法准确理解用户意图
   - 例如："那个"、"帮我弄一下"、"昨天那件事"（缺少上下文）
   - 需要进一步确认或补充信息

## 最近对话历史
{memory_context}

## 当前用户输入
"{user_input}"

## 分析要求

严格基于用户的原始输入内容和历史上下文，输出JSON格式的意图分析结果。

重要判断规则：
1. knowledge vs personal_opinion：
   - 如果用户问"什么是X"或"X的定义"→ knowledge
   - 如果用户问"你觉得X怎么样"或"你认为"→ personal_opinion
   
2. chat vs task：
   - 如果只是社交性对话无具体要求 → chat
   - 如果有明确的执行指令（查询、搜索、计算等动作） → task

3. search_query字段生成规则（重要）：
   - **knowledge类型**：生成适合网络搜索的查询语句，用于获取客观信息
     例如：用户问"什么是量子计算？" → search_query: "量子计算 原理 应用"
   - **personal_opinion类型**：使用"...是什么"格式，用于从智能体的知识体系中检索观点
     例如：用户问"你最喜欢的美剧是哪个？" → search_query: "美剧是什么"
   - 其他类型：search_query为null

4. 当输入模糊时才选择clarify，尽量从上下文推断意图

输出格式：
```json
{{
  "intent_type": "chat|knowledge|task|personal_opinion|clarify",
  "intent_category": "具体细分类别",
  "confidence": 0.95,
  "reasoning": "基于用户输入'{user_input}'的判断理由",
  "search_query": "根据intent_type生成的查询语句或null"
}}
```

注意：
- reasoning必须引用用户的原始输入
- confidence: 0-1之间的浮点数
- search_query: knowledge用于web搜索，personal_opinion用于What is格式的知识体系查询"""


# ============================================================================
# Judge Node Implementation
# ============================================================================

class JudgeNode:
    """Judge节点 - 判断用户意图"""
    
    def __init__(self):
        # 使用新的配置系统
        self.llm_config = get_llm_config("judge")
        self.llm_provider = self.llm_config["provider"]
        self.llm_model = self.llm_config["model"]
        self.llm_api_key = self.llm_config["api_key"]
        
        # Judge节点特定的设置（覆盖默认值）
        self.temperature = 0.3  # Judge需要更确定的输出
        self.max_tokens = 256   # Judge输出较短
        self.enable_thinking = False  # 禁用thinking模式以提高速度
        
        # 对话历史配置
        self.max_conversation_history = int(os.getenv("JUDGE_MAX_CONVERSATION_HISTORY", "5"))
        self.max_input_length = int(os.getenv("JUDGE_MAX_INPUT_LENGTH", "100"))
        self.max_response_length = int(os.getenv("JUDGE_MAX_RESPONSE_LENGTH", "150"))
        
    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行判断节点
        
        分析用户输入，判断意图类型（5种），为后续节点提供决策依据
        
        Args:
            state: 输入状态字典
            
        Returns:
            包含judge_node输出的字典
        """
        start_time = datetime.now()
        
        # 初始化输出结构
        judge_output: JudgeNodeOutput = {
            "intent": {
                "intent_type": INTENT_TYPE_CHAT,
                "intent_category": "general",
                "confidence": 1.0,
                "reasoning": "",
                "search_query": None
            },
            "metadata": {
                "decision_time": datetime.now().isoformat(),
                "llm_model": self.llm_model,
                "llm_provider": self.llm_provider,
                "memory_context_used": False,
                "tasks_available_count": 0,  # 将在router节点中更新
                "task_matched": False  # 将在router节点中更新
            },
            "performance": {
                "execution_time_ms": 0.0,
                "llm_calls": 0,
                "total_tokens": 0,
                "llm_call_records": []
            },
            "error": {
                "has_error": False,
                "error_message": None,
                "error_type": None
            }
        }
        
        try:
            # 验证必需字段
            if "user_input" not in state:
                raise ValueError("Missing required field: user_input")
            
            user_input = state.get("user_input", "")
            
            # 获取memory节点的输出（修复字段名不一致）
            memory_node_output = state.get("memory_retrieval_node", {})
            retrieved_memories = memory_node_output.get("memory", {}) if memory_node_output else {}
            
            # 准备记忆上下文
            memory_context = self._prepare_memory_context(retrieved_memories)
            if memory_context:
                judge_output["metadata"]["memory_context_used"] = True
            
            print(f"🎯 [JUDGE] 分析用户输入: '{user_input}'")
            print(f"🎯 [JUDGE] 使用LLM: {self.llm_provider}/{self.llm_model}")
            
            # LLM意图检测
            llm_start = datetime.now()
            intent_result, llm_record = await self._detect_intent_with_llm(
                user_input=user_input,
                memory_context=memory_context,
                state=state
            )
            llm_latency_ms = (datetime.now() - llm_start).total_seconds() * 1000
            
            # 更新LLM调用记录
            llm_record["latency_ms"] = llm_latency_ms
            llm_record["timestamp"] = datetime.now().isoformat()
            
            # 更新输出
            judge_output["intent"] = intent_result
            judge_output["performance"]["llm_calls"] = 1
            judge_output["performance"]["total_tokens"] = llm_record["total_tokens"]
            judge_output["performance"]["llm_call_records"] = [llm_record]
            
            print(f"🎯 [JUDGE] 意图判断完成: type={intent_result['intent_type']}, "
                  f"confidence={intent_result['confidence']:.2f}")
            
        except Exception as e:
            judge_output["error"]["has_error"] = True
            judge_output["error"]["error_message"] = str(e)
            judge_output["error"]["error_type"] = type(e).__name__
            print(f"❌ [JUDGE] 错误: {e}")
        
        # 计算总执行时间
        end_time = datetime.now()
        judge_output["performance"]["execution_time_ms"] = (end_time - start_time).total_seconds() * 1000
        
        # 返回符合GraphState定义的输出
        return {"judge_node": judge_output}
    
    async def _detect_intent_with_llm(
        self,
        user_input: str,
        memory_context: str,
        state: Dict[str, Any]
    ) -> tuple[IntentClassification, LLMCallRecord]:
        """
        使用LLM检测用户意图（5种类型）
        
        Returns:
            (意图分类结果, LLM调用记录)
        """
        # 构建prompt - 包含用户原始输入
        prompt = INTENT_DETECTION_TEMPLATE.format(
            memory_context=memory_context if memory_context else "无历史对话",
            user_input=user_input  # 在prompt中包含原始输入
        )
        
        # 构建统一的payload格式
        payload = {
            "model": self.llm_model,
            "messages": [
                {
                    "role": "system", 
                    "content": prompt
                },
                {
                    "role": "user",
                    "content": f"请分析这个输入的意图：{user_input}"
                }
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"}  # 要求JSON输出
        }
        
        # 为Qwen添加thinking参数
        if self.llm_provider == "qwen":
            payload["thinking"] = self.enable_thinking  # False for faster response
        
        try:
            # 使用统一的LLM客户端
            llm_response: LLMResponse = send_llm_request(
                payload=payload,
                provider=self.llm_provider,
                api_key=self.llm_api_key,
                task_id=state.get("_execution_id"),  # 添加 task_id（从state获取）
                user_id=state.get("user_id"),       # 添加 user_id（从state获取）
                request_type="graph-judge"          # 标准化 request_type
            )
            
            # 解析响应
            content = llm_response.content.strip()
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()
            
            intent_result = json.loads(content)
            
            # 确保所有必需字段存在，并验证intent_type
            valid_intent_types = [
                INTENT_TYPE_CHAT,
                INTENT_TYPE_KNOWLEDGE,
                INTENT_TYPE_TASK,
                INTENT_TYPE_PERSONAL_OPINION,
                INTENT_TYPE_CLARIFY
            ]
            
            intent_type = intent_result.get("intent_type", INTENT_TYPE_CHAT)
            if intent_type not in valid_intent_types:
                print(f"[JUDGE] 无效的intent_type: {intent_type}, 使用默认值: {INTENT_TYPE_CHAT}")
                intent_type = INTENT_TYPE_CHAT
            
            intent_classification: IntentClassification = {
                "intent_type": intent_type,
                "intent_category": intent_result.get("intent_category", "general"),
                "confidence": float(intent_result.get("confidence", 0.5)),
                "reasoning": intent_result.get("reasoning", ""),
                "search_query": intent_result.get("search_query", None)
            }
            
            # 构建LLM调用记录
            llm_record: LLMCallRecord = {
                "model": self.llm_model,
                "provider": self.llm_provider,
                "prompt_tokens": llm_response.usage.get("input_tokens", 0),
                "completion_tokens": llm_response.usage.get("output_tokens", 0),
                "total_tokens": llm_response.usage.get("total_tokens", 0),
                "latency_ms": 0.0,  # 将在外部设置
                "timestamp": ""      # 将在外部设置
            }
            
            # 记录prompt（如果启用）
            if os.getenv("RECORD_LLM_PROMPTS", "false").lower() == "true":
                llm_record["prompt"] = payload
            
            return intent_classification, llm_record
            
        except Exception as e:
            print(f"[JUDGE] LLM调用失败: {e}")
            # 返回默认值
            default_intent: IntentClassification = {
                "intent_type": INTENT_TYPE_CHAT,
                "intent_category": "error",
                "confidence": 0.0,
                "reasoning": f"LLM调用失败: {str(e)}",
                "search_query": None
            }
            
            default_record: LLMCallRecord = {
                "model": self.llm_model,
                "provider": self.llm_provider,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "latency_ms": 0.0,
                "timestamp": ""
            }
            
            return default_intent, default_record
    
    def _prepare_memory_context(self, retrieved_memories: Dict) -> str:
        """准备记忆上下文字符串 - 只包含对话历史"""
        if not retrieved_memories:
            return ""
            
        context_parts = []
        
        # 只添加最近对话历史，移除不必要的字段
        if conversations := retrieved_memories.get("conversations"):
            # 获取最近N条对话（可配置）
            recent = conversations[:self.max_conversation_history]
            
            for i, conv in enumerate(recent, 1):
                # 只提取必要的字段：user_input 和 response
                user_input = conv.get('user_input', '')
                ai_response = conv.get('response', '')
                
                # 截断过长的内容（避免token过多）
                if len(user_input) > self.max_input_length:
                    user_input = user_input[:self.max_input_length] + "..."
                if len(ai_response) > self.max_response_length:
                    ai_response = ai_response[:self.max_response_length] + "..."
                
                context_parts.append(
                    f"[对话{i}] 用户: {user_input}\nAI: {ai_response}"
                )
        
        return "\n\n".join(context_parts) if context_parts else "无历史对话"


# ============================================================================
# Graph Node Function
# ============================================================================

async def judge_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Judge节点函数 - 供LangGraph调用
    
    Args:
        state: 当前图状态（只读）
        
    Returns:
        Dict: 本节点的输出数据
    """
    # 创建并执行judge节点
    judge = JudgeNode()
    return await judge.execute(state)


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    import asyncio
    
    async def test_judge_node():
        # 测试数据 - 模拟memory_node的输出格式
        test_state = {
            "user_id": "test_user_123",
            "user_input": "今天天气怎么样？",
            "memory_retrieval_node": {
                "memory": {
                    "conversations": [
                        {
                            "user_input": "你好",
                            "response": "你好！很高兴见到你。"
                        }
                    ],
                    "user_profile": {
                        "profile_data": {
                            "name": "测试用户",
                            "preferences": ["天气", "新闻"]
                        }
                    }
                }
            }
        }
        
        # 创建Judge节点
        judge = JudgeNode()
        
        # 执行基本测试
        result = await judge.execute(test_state)
        
        print("\n测试结果：")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        
        # 测试5种不同类型的输入
        test_cases = [
            ("你好，很高兴认识你", INTENT_TYPE_CHAT),
            ("什么是人工智能？", INTENT_TYPE_KNOWLEDGE),  # 应生成web搜索query
            ("帮我搜索最新的科技新闻", INTENT_TYPE_TASK),
            ("你觉得Python和Java哪个更好？", INTENT_TYPE_PERSONAL_OPINION),  # 应生成What is格式
            ("那个东西", INTENT_TYPE_CLARIFY),
            ("地球的直径是多少？", INTENT_TYPE_KNOWLEDGE),  # 应生成web搜索query
            ("你喜欢什么类型的音乐？", INTENT_TYPE_PERSONAL_OPINION),  # 应生成What is music
            ("计算 123 + 456", INTENT_TYPE_TASK),
            ("早上好！", INTENT_TYPE_CHAT),
            ("你认为AI会取代人类吗？", INTENT_TYPE_PERSONAL_OPINION),  # 应生成What is AI
            ("你最喜欢的美剧是哪个？", INTENT_TYPE_PERSONAL_OPINION),  # 应生成What is american drama
            ("量子计算的原理是什么？", INTENT_TYPE_KNOWLEDGE)  # 应生成web搜索query
        ]
        
        print("\n" + "="*60)
        print("测试5种意图类型识别：")
        print("="*60)
        
        for user_input, expected_type in test_cases:
            test_state["user_input"] = user_input
            result = await judge.execute(test_state)
            judge_output = result.get("judge_node", {})
            intent = judge_output.get("intent", {})
            
            # 判断是否正确
            is_correct = "✅" if intent.get('intent_type') == expected_type else "❌"
            
            print(f"\n{is_correct} 输入: '{user_input}'")
            print(f"   判断: {intent.get('intent_type')} (期望: {expected_type})")
            print(f"   置信度: {intent.get('confidence', 0):.2f}")
            print(f"   搜索查询: {intent.get('search_query', 'null')}")
            print(f"   理由: {intent.get('reasoning', '')[:80]}...")
    
    # 运行测试
    asyncio.run(test_judge_node())