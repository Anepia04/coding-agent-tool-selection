"""Oracle 消融实验：直接把预标注工具集提供给模型，绕过检索与选择。

用于测量「候选工具集一定给对」时工具提供策略的上限：检索缺陷被完全消除，
剩余的失败只可能来自模型执行本身，剩余的 Token 差异只来自候选集大小。

注入方式与 ``run_fixed_topk`` 一致——临时替换 ``agent.retriever`` / ``agent.selector``，
运行结束（含异常）后恢复。``AgentController`` 只通过这两个对象决定工具集，
因此本入口不需要改动 controller 或 ``config.EXPERIMENT_MODES``。

负责成员：成员 C
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Sequence

from retrieval.tfidf_retriever import RetrievedTool

if TYPE_CHECKING:
    from agent.controller import AgentController, AgentRunResult


class _PinnedRetriever:
    """把检索结果钉死为给定工具列表，顺序即入参顺序。"""

    def __init__(self, tools: Sequence[str]) -> None:
        self._tools = list(tools)

    def retrieve(self, task_info: Any, top_k: Optional[int] = None) -> List[RetrievedTool]:
        ranked = [
            RetrievedTool(tool_name=name, score=1.0 / (index + 1), rank=index + 1)
            for index, name in enumerate(self._tools)
        ]
        return ranked if top_k is None else ranked[:top_k]


class _PinnedSelector:
    """原样返回检索结果，不按 K 或复杂度截断。"""

    def select(
        self,
        ranked_tools: Sequence[RetrievedTool],
        complexity: Optional[str] = None,
        strategy: str = "fixed",
    ) -> List[str]:
        return [tool.tool_name for tool in ranked_tools]


def run_oracle(
    agent: "AgentController",
    task: Any,
    tools: Sequence[str],
) -> "AgentRunResult":
    """使用指定工具集执行任务，完全绕过 TF-IDF 检索与 Top-K 选择。

    Args:
        agent: 已装配 tool_registry 的 AgentController。
        task: benchmark 任务字典（与三个正式实验入口共用同一份任务语义）。
        tools: 要提供给模型的工具名，通常来自 expected_tools 标注。

    Returns:
        AgentRunResult: ``selected_tools`` 恰为 ``tools``（去重后）。

    Raises:
        ValueError: 工具集为空，或含未注册的工具名。
    """
    names = list(dict.fromkeys(tools))
    if not names:
        raise ValueError("oracle 工具集不能为空")
    unknown = [name for name in names if name not in agent.tool_registry.tool_names]
    if unknown:
        raise ValueError(f"oracle 工具集含未注册工具: {unknown}")

    retriever, selector = agent.retriever, agent.selector
    agent.retriever = _PinnedRetriever(names)
    agent.selector = _PinnedSelector()
    try:
        return agent.run(task, mode="fixed_topk")
    finally:
        agent.retriever, agent.selector = retriever, selector


__all__ = ["run_oracle"]