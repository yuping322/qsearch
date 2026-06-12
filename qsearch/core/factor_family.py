"""FactorFamilyTree — 因子家族树

对应深化设计 §2.2.2。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class GenealogyNode:
    """因子谱系节点"""
    expr: str
    parent_expr: str | None = None
    mutation_type: str = ""
    similarity: float = 0.0
    created_at: str = ""


@dataclass
class ConvergenceGroup:
    """收敛群体 — 多个独立搜索路径收敛到相似表达式"""
    members: list[str] = field(default_factory=list)
    avg_similarity: float = 0.0
    n_paths: int = 0


class FactorFamilyTree:
    """因子家族树 — 追踪因子之间的演化关系"""

    def __init__(self):
        self._nodes: dict[str, GenealogyNode] = {}  # expr -> node
        self._children: dict[str, list[str]] = {}    # parent_expr -> [child_exprs]

    def add_genealogy(self, parent_expr: str, child_expr: str, mutation: str = ""):
        """记录因子演化关系（parent → child via mutation）"""
        node = GenealogyNode(
            expr=child_expr,
            parent_expr=parent_expr,
            mutation_type=mutation,
            created_at=datetime.now().isoformat(),
        )
        self._nodes[child_expr] = node

        if parent_expr not in self._children:
            self._children[parent_expr] = []
        self._children[parent_expr].append(child_expr)

        # 确保父节点也存在
        if parent_expr not in self._nodes:
            self._nodes[parent_expr] = GenealogyNode(
                expr=parent_expr,
                created_at=datetime.now().isoformat(),
            )

    def get_lineage(self, expr: str) -> list[GenealogyNode]:
        """获取因子的完整谱系（从根到当前）"""
        lineage = []
        current = expr
        visited = set()

        while current and current not in visited:
            visited.add(current)
            node = self._nodes.get(current)
            if node:
                lineage.append(node)
                current = node.parent_expr
            else:
                break

        return list(reversed(lineage))

    def get_children(self, expr: str) -> list[str]:
        """获取直接子因子"""
        return self._children.get(expr, [])

    def get_descendants(self, expr: str) -> list[str]:
        """获取所有后代因子"""
        descendants = []
        queue = [expr]
        while queue:
            current = queue.pop(0)
            children = self._children.get(current, [])
            descendants.extend(children)
            queue.extend(children)
        return descendants

    def find_convergence(self, threshold: float = 0.9) -> list[ConvergenceGroup]:
        """发现收敛群体 — 多个独立搜索路径收敛到相似表达式

        简化实现：基于谱系结构检测
        """
        # 找到有多个子节点的节点（表示多个路径收敛）
        groups = []
        for parent, children in self._children.items():
            if len(children) >= 2:
                # 检查这些子节点是否来自不同的搜索路径
                # 简化：直接按父节点分组
                group = ConvergenceGroup(
                    members=children,
                    n_paths=len(children),
                )
                groups.append(group)
        return groups

    def get_all_nodes(self) -> dict[str, GenealogyNode]:
        """获取所有节点"""
        return dict(self._nodes)

    def size(self) -> int:
        """树的大小"""
        return len(self._nodes)
