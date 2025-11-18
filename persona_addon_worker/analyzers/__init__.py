"""
Persona Addon 分析器模块
使用延迟导入避免模块级别的导入错误
"""

__all__ = [
    'MentalStateAnalyzer',
    'SuperegoReflector',
    'ContextTrimAnalyzer'
]

def __getattr__(name):
    """延迟导入，只在实际使用时才导入"""
    if name == 'MentalStateAnalyzer':
        from .mental_state import MentalStateAnalyzer
        return MentalStateAnalyzer
    elif name == 'SuperegoReflector':
        from .superego import SuperegoReflector
        return SuperegoReflector
    elif name == 'ContextTrimAnalyzer':
        from .context_trim import ContextTrimAnalyzer
        return ContextTrimAnalyzer
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")