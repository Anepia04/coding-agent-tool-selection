"""实验指标计算。

六项指标分两类：
- **执行代价**：Token 消耗、执行耗时、工具调用次数，直接取自运行结果；
- **工具集合质量**：Recall（required_tools 被选中的比例）与 Precision
  （选中工具中属于 required ∪ optional 的比例），只用于评价检索 / 选择模块。

任务成功判定不使用 Expected Tools：Expected Tools 是「人类会怎么做」的标注，
不是任务正确性的依据。``evaluate_task_success`` 以工作副本的客观状态为准：
流程无错误 + 工作区改动方向符合 ``expects_workspace_change`` + 全部测试通过。
``collect_success_evidence`` 额外返回逐项证据与失败归因，用于区分装置限制
（输出截断 / 轮数上限）与任务本身未完成。

负责成员：成员 C（指标实现）、成员 D（汇总与可视化）
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, Mapping, Optional, Sequence, Union

from .workspace import (
    resolve_path,
    run_workspace_tests,
    task_source_dir,
    workspace_changed,
)

if TYPE_CHECKING:
    from agent.controller import AgentRunResult

    from .schemas import ExperimentResult

logger = logging.getLogger(__name__)

#: Token 统计字段
_TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens")


def evaluate_task_success(
    result: Union["ExperimentResult", "AgentRunResult"],
    task: Optional[Mapping[str, Any]] = None,
) -> bool:
    """判断单个任务是否成功（等价于 ``collect_success_evidence(...)["success"]``）。

    判定规则（依次短路）：

    1. 流程失败（``error_message`` 非空、``termination_reason == "error"`` 或
       ``task_success`` 为假）直接判失败；
    2. 未提供 ``task`` 时无法核验代码状态，退化为流程级结论；
    3. 提供 ``task`` 时，在待评价工作区（``task["workspace_dir"]``，缺省回退到
       ``project_path``）上核验工作区改动方向：
       ``task["expects_workspace_change"]``（缺省 ``True``）为真时要求确有改动，
       为假时（只读分析任务）反而要求**没有**改动；
    4. 最后要求全部测试通过（``run_tests`` 的 ``ok`` 为真且确实发现了测试）。

    ``success_criteria`` 中超出测试覆盖范围的语义要求（如「函数复杂度下降」）
    无法自动判定，需人工复核；本函数只给出可自动核验的客观部分。

    Args:
        result: 单次运行结果（AgentRunResult 或 ExperimentResult）。
        task: 任务定义，可含 ``workspace_dir`` / ``project_path`` / ``success_criteria``。

    Returns:
        任务是否成功。
    """
    return bool(collect_success_evidence(result, task)["success"])


def collect_success_evidence(
    result: Union["ExperimentResult", "AgentRunResult"],
    task: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """采集成功判定的全部客观证据，并给出失败归因。

    与 ``evaluate_task_success`` 共用同一套短路顺序，因此结论完全一致；区别是
    本函数把中间证据（终止原因、工作区是否改动、测试逐项计数）一并返回，
    用于区分「实验装置限制导致的失败」与「任务本身没完成」：

    - ``output_truncated``：工具参数 JSON 被 ``LLM_MAX_TOKENS`` 截断；
    - ``step_limit``：撞上 ``AGENT_MAX_STEPS`` 轮数上限，流程未自然结束；
    - ``no_change`` / ``readonly_violation`` / ``tests_failed``：装置无关，
      属于模型确实没做对。

    短路之后未核验的字段保持 ``None``，表示「没走到这一步」，而不是「核验通过」。
    """
    evidence: Dict[str, Any] = {
        "flow_ok": not _flow_failed(result),
        "termination_reason": getattr(result, "termination_reason", None),
        "error_message": getattr(result, "error_message", None),
        "expects_workspace_change": bool(
            (task or {}).get("expects_workspace_change", True)
        ),
        "workspace_changed": None,
        "tests_ok": None,
        "tests_passed": 0,
        "tests_failed": 0,
        "tests_total": 0,
        "no_tests_found": None,
        "success": False,
        "failure_cause": "",
    }

    if not evidence["flow_ok"]:
        evidence["failure_cause"] = (
            "output_truncated"
            if "不是合法 JSON" in str(evidence["error_message"] or "")
            else "runtime_error"
        )
        return evidence
    if task is None:
        evidence["success"] = True
        return evidence

    workspace = _evaluation_workspace(task)
    if workspace is None or not workspace.is_dir():
        logger.warning("任务 %s 缺少可评价的工作区，判定为失败", task.get("task_id"))
        evidence["failure_cause"] = "no_workspace"
        return evidence

    initial = task_source_dir(task)
    if initial.is_dir() and initial.resolve() != workspace.resolve():
        changed = workspace_changed(workspace, initial)
        evidence["workspace_changed"] = changed
        # expects_workspace_change 缺省为 True：绝大多数任务要求产出代码/文档改动。
        # 只读分析类任务（如「审计工作区状态」「复核未提交差异」）把它置为 false，
        # 此时判定反过来——不改动才算正确，动了文件说明越界了。
        if evidence["expects_workspace_change"]:
            if not changed:
                logger.info(
                    "任务 %s 要求改动工作区，但工作区未产生任何改动，判定为未完成",
                    task.get("task_id"),
                )
                evidence["failure_cause"] = _limit_or(evidence, "no_change")
                return evidence
        elif changed:
            logger.info(
                "任务 %s 不要求改动工作区，但工作区被修改，判定为失败",
                task.get("task_id"),
            )
            evidence["failure_cause"] = _limit_or(evidence, "readonly_violation")
            return evidence

    try:
        report = run_workspace_tests(workspace)
    except Exception as exc:  # 测试无法执行（路径 / 超时 / 环境异常）视为未通过
        logger.warning("任务 %s 的测试执行失败: %s", task.get("task_id"), exc)
        evidence["failure_cause"] = _limit_or(evidence, "tests_unrunnable")
        return evidence

    evidence["tests_passed"] = int(report.get("passed") or 0)
    evidence["tests_failed"] = int(report.get("failed") or 0) + int(report.get("errors") or 0)
    evidence["tests_total"] = int(report.get("total") or 0)
    evidence["no_tests_found"] = bool(report.get("no_tests_found"))
    evidence["tests_ok"] = bool(report.get("ok"))

    success = evidence["tests_ok"] and not evidence["no_tests_found"]
    evidence["success"] = success
    if not success:
        evidence["failure_cause"] = _limit_or(
            evidence, "no_tests_found" if evidence["no_tests_found"] else "tests_failed"
        )
    logger.info(
        "任务 %s 测试判定: success=%s passed=%s failed=%s",
        task.get("task_id"), success, report.get("passed"), report.get("failed"),
    )
    return evidence


def _limit_or(evidence: Mapping[str, Any], task_cause: str) -> str:
    """装置性原因优先：撞上轮数上限时，失败先归因于上限而非任务本身。

    原始证据仍保留在 evidence 中，便于复核「即使放宽上限是否也做不对」。
    """
    if evidence.get("termination_reason") == "max_steps":
        return "step_limit"
    return task_cause


def calculate_token_usage(
    result: Union["ExperimentResult", "AgentRunResult"],
) -> Dict[str, int]:
    """统计单次任务的 Token 消耗。

    Returns:
        ``{"input_tokens": ..., "output_tokens": ..., "total_tokens": ...}``；
        运行结果已按轮次累加，total 缺失时按 input + output 补齐。
    """
    usage = {name: int(getattr(result, name, 0) or 0) for name in _TOKEN_FIELDS}
    if usage["total_tokens"] == 0:
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
    return usage


def calculate_execution_time(
    result: Union["ExperimentResult", "AgentRunResult"],
) -> float:
    """统计单次任务的执行耗时（秒）。"""
    return float(getattr(result, "execution_time", 0.0) or 0.0)


def calculate_tool_call_count(
    result: Union["ExperimentResult", "AgentRunResult"],
) -> int:
    """统计单次任务的工具调用次数（含执行失败的调用）。"""
    return int(getattr(result, "tool_call_count", 0) or 0)


def calculate_tool_recall(
    selected_tools: Sequence[str],
    expected_tools: Iterable[str],
) -> float:
    """计算工具召回率：required_tools 中被选中的比例。

    Args:
        selected_tools: 实际提供给模型的工具名。
        expected_tools: 人工标注的 required_tools。

    Returns:
        ``|selected ∩ required| / |required|``，取值 [0, 1]；
        required 为空时约定返回 1.0（没有必需工具，视为全部满足）。
    """
    required = set(expected_tools)
    if not required:
        return 1.0
    return len(set(selected_tools) & required) / len(required)


def calculate_tool_precision(
    selected_tools: Sequence[str],
    expected_tools: Iterable[str],
) -> float:
    """计算工具精确率：选中工具中属于 required ∪ optional 的比例。

    Args:
        selected_tools: 实际提供给模型的工具名。
        expected_tools: 人工标注的 required_tools ∪ optional_tools。

    Returns:
        ``|selected ∩ expected| / |selected|``，取值 [0, 1]；
        selected 为空时约定返回 0.0（没有提供任何工具，精确率无从谈起）。
    """
    selected = set(selected_tools)
    if not selected:
        return 0.0
    return len(selected & set(expected_tools)) / len(selected)


def _flow_failed(result: Any) -> bool:
    """运行流程本身是否失败（与任务最终正确性无关）。"""
    if getattr(result, "error_message", None):
        return True
    if getattr(result, "termination_reason", None) == "error":
        return True
    return not bool(getattr(result, "task_success", False))


def _evaluation_workspace(task: Mapping[str, Any]) -> Optional[Path]:
    """确定待评价的工作区：优先实验副本，其次任务初始工作区。"""
    for key in ("workspace_dir", "project_path"):
        value = task.get(key)
        if value:
            return resolve_path(value)
    task_id = task.get("task_id")
    return task_source_dir(task) if task_id else None


__all__ = [
    "evaluate_task_success",
    "collect_success_evidence",
    "calculate_token_usage",
    "calculate_execution_time",
    "calculate_tool_call_count",
    "calculate_tool_recall",
    "calculate_tool_precision",
]