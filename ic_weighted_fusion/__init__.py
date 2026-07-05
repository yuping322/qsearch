"""IC Weighted Fusion — 滚动IC加权融合策略

核心思想：F7(52周新高) + F15(资金流强度) + F3/F4(低波动) + F10(Anti-Beta)
通过滚动IC加权动态调节因子权重，因子有效则权重高。
"""
__version__ = "2.0.0"
