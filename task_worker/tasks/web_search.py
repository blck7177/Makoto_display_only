"""
web_search tool (Tavily-backed)

参考 v4 实现：使用 Tavily API 进行网络搜索；如果缺少依赖或密钥，返回错误信息。
"""

from typing import Dict, List, Any
from ..task_registry import task_registry
import os


@task_registry.register(
    name="web_search",
    description="使用 Tavily API 在网络上搜索与查询相关的信息",
    category="search",
    parameters={
        'query': {
            'type': 'str',
            'required': True,
            'description': '搜索关键词或问题',
            'example': 'OpenAI news'
        },
        'num_results': {
            'type': 'int',
            'required': False,
            'default': 5,
            'min': 1,
            'max': 10,
            'description': '返回结果数量（1-10）',
            'example': 5
        }
    },
    returns={
        'type': 'dict',
        'description': '包含搜索结果列表（title/snippet/url）'
    },
    examples=[
        {
            'input': {'query': 'OpenAI news', 'num_results': 3},
            'output': {'results': [{'title': 'Example', 'url': 'https://example.com'}]}
        }
    ],
    tags=['tool', 'search'],
    version='0.2.0',
    author='system'
)
def web_search(query: str, num_results: int = 5) -> Dict[str, Any]:
    """
    使用 Tavily API 进行网络搜索。
    返回：{'query': str, 'results': List[{'title','snippet','url'}]} 或 {'error': str}
    """
    # 延迟导入，避免未安装依赖时导入阶段报错
    try:
        from tavily import TavilyClient  # type: ignore
    except Exception:
        return {"error": "缺少 tavily-python 依赖，请安装并重试 (pip install tavily-python)"}

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return {"error": "未配置 Tavily API 密钥 (TAVILY_API_KEY)"}

    try:
        client = TavilyClient(api_key=api_key)
        resp = client.search(
            query=query,
            max_results=max(1, min(int(num_results or 5), 10)),
            search_depth="basic",
        )

        items = resp.get("results", []) if isinstance(resp, dict) else []
        results: List[Dict[str, str]] = []
        for item in items:
            title = item.get("title", "No title")
            snippet = item.get("content", "No content")
            url = item.get("url", "")
            results.append({"title": title, "snippet": snippet, "url": url})

        if not results:
            return {"query": query, "results": [], "warning": "搜索无结果"}

        return {"query": query, "results": results}
    except Exception as e:
        return {"error": f"搜索失败: {str(e)}"}


