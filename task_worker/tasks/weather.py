"""
Weather task using OpenWeatherMap API (支持当前和未来7天天气)
"""
from typing import Dict, Optional
import os
import requests
from ..task_registry import task_registry


# --- City Name Translation Table (rule-based fallback) ----------------------
# PR-3.0   2025-06-30
# OpenWeatherMap 仅支持英文/拼音城市名；这里提供一份常用中文 → 英文映射，
# 并在 get_weather() 入口做一次无状态转换，避免因中文输入导致 404。
#
# ⚠️ 该表并不追求完备性；若未命中则直接回退原值，让上游 API
#     按既有逻辑处理（可能报错 404，但业务方会据此提示"未知城市"）。
_CITY_TRANSLATION: dict[str, str] = {
    "北京": "Beijing",
    "北京市": "Beijing",
    "上海": "Shanghai",
    "上海市": "Shanghai",
    "广州": "Guangzhou",
    "广州市": "Guangzhou",
    "深圳": "Shenzhen",
    "深圳市": "Shenzhen",
    "杭州": "Hangzhou",
    "杭州市": "Hangzhou",
    "南京": "Nanjing",
    "南京市": "Nanjing",
    "天津": "Tianjin",
    "天津市": "Tianjin",
    "重庆": "Chongqing",
    "重庆市": "Chongqing",
    "成都": "Chengdu",
    "成都市": "Chengdu",
    "西安": "Xi'an",
    "西安市": "Xi'an",
    "武汉": "Wuhan",
    "武汉市": "Wuhan",
    "苏州": "Suzhou",
    "苏州市": "Suzhou",
    "长沙": "Changsha",
    "长沙市": "Changsha",
}


def _translate_city_name(city: str) -> str:
    """Return an English city name understood by OWM. If not found, fallback to original."""
    if not city:
        return city

    # 直接命中表
    if city in _CITY_TRANSLATION:
        return _CITY_TRANSLATION[city]

    # 去掉可能的"市"后缀再次尝试
    if city.endswith("市") and city[:-1] in _CITY_TRANSLATION:
        return _CITY_TRANSLATION[city[:-1]]

    return city


@task_registry.register(
    name="weather",
    description="查询指定城市的天气信息",
    category="weather",
    parameters={
        'city': {
            'type': 'str',
            'required': True,
            'description': '城市名称，支持英文',
            'example': 'Beijing'
        },
        'days': {
            'type': 'int',
            'required': False,
            'default': 1,
            'min': 1,
            'max': 7,
            'description': '查询天数(1-7)，1表示今日，2-7表示未来几天',
            'example': 1
        }
    },
    returns={
        'type': 'dict',
        'description': '包含城市名、天气状况、温度等信息'
    },
    examples=[
        {
            'input': {'city': '北京', 'days': 1},
            'output': {'city': 'Beijing', 'weather': '晴', 'temperature': 25}
        },
        {
            'input': {'city': 'Shanghai', 'days': 3},
            'output': {'city': 'Shanghai', 'forecast': [{'day': 1, 'weather': '多云', 'temperature': 22}]}
        }
    ],
    tags=['weather', 'api', 'query', 'tool'],
    version='1.0.0',
    author='system'
)
def weather(city: str, days: int = 1) -> Dict:
    """
    查询指定城市的实时天气或未来7天天气预报（使用 OpenWeatherMap API）。
    
    Args:
        city: 城市名称，支持中文或英文
        days: 查询天数 (1-7)，1 表示今日
    
    Returns:
        包含天气信息的字典
    """
    # 新增：城市中文名 → 英文名转换（rule-based fallback）
    city = _translate_city_name(city.strip())

    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return {"error": "未配置 OpenWeatherMap API 密钥 (OPENWEATHER_API_KEY)"}
    
    # 先查经纬度
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&lang=zh_cn&units=metric"
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            return {"error": f"无法获取天气信息: {resp.text}"}
        data = resp.json()
        lat = data.get("coord", {}).get("lat")
        lon = data.get("coord", {}).get("lon")
        city_name = data.get("name", city)
        if not lat or not lon:
            return {"error": "无法获取城市经纬度"}
        
        if days <= 1:
            weather = data.get("weather", [{}])[0].get("description", "未知")
            temp = data.get("main", {}).get("temp", "未知")
            return {
                "city": city_name,
                "weather": weather,
                "temperature": temp
            }
        
        # 查7天预报
        url2 = f"https://api.openweathermap.org/data/2.5/onecall?lat={lat}&lon={lon}&exclude=minutely,hourly,alerts&appid={api_key}&lang=zh_cn&units=metric"
        resp2 = requests.get(url2, timeout=10)
        if resp2.status_code != 200:
            return {"error": f"无法获取未来天气: {resp2.text}"}
        data2 = resp2.json()
        forecast = []
        for i, day in enumerate(data2.get("daily", [])[:days]):
            desc = day.get("weather", [{}])[0].get("description", "未知")
            temp = day.get("temp", {}).get("day", "未知")
            forecast.append({"day": i+1, "weather": desc, "temperature": temp})
        return {
            "city": city_name,
            "forecast": forecast
        }
    except Exception as e:
        return {"error": f"天气查询失败: {str(e)}"}