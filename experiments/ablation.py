"""消融二：Oracle 工具提供实验（直接把预标注工具集交给模型）。

用标注的工具集替代 TF-IDF + Top-K 的筛选结果，测量「候选工具集一定给对」时
工具提供策略的上限：

- ``oracle_required``：只给 required_tools（最紧的正确集合，Token 下界）；
- ``oracle_expected``：给 required_tools ∪ optional_tools（宽松的正确集合）。

与主实验的三组对比即可把差异拆开：检索缺陷造成的损失 = oracle − adaptive，
候选集大小带来的成本差 = adaptive − oracle。判定口径、工作区隔离、重复重置、
落盘列全部复用主 runner，因此 oracle 结果可与第二轮结果直接并列比较。

注意：默认工作副本根目录与主实验分开（``.ablation_workspaces``），
``prepare_workspace`` 会先删除同名目标目录，共用根目录会破坏已保留的复核证据。

用法::

    python -m experiments.ablation --repeats 3
    python -m experiments.ablation --variants oracle_required --task-id task_012 task_020

负责成员：成员 C
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from agent.controller import AgentController
from config import get_settings
from tools.implementations import configure_workspace

from .evaluate import (
    calculate_execution_time,
    calculate_token_usage,
    calculate_tool_call_count,
    calculate_tool_precision,
    calculate_tool_recall,
    collect_success_evidence,
)
from .oracle import run_oracle
from .runner import (
    RunRecord,
    _error_record,
    _freeze_task,
    _print_attribution,
    _print_summary,
    build_agent,
    load_expected_tools,
    load_tasks,
    write_diagnostics,
    write_raw_results,
    write_summary,
)
from .schemas import ExperimentResult
from .workspace import (
    DEFAULT_WORK_ROOT,
    prepare_workspace,
    resolve_path,
    task_source_dir,
    workspace_ready,
)

logger = logging.getLogger(__name__)

#: Oracle 变体：名称 -> 使用标注的哪一部分
VARIANTS: Tuple[str, ...] = ("oracle_required", "oracle_expected")

#: 默认工作副本根目录，与主实验隔离，避免覆盖已保留的复核副本
DEFAULT_ABLATION_WORK_ROOT: Path = DEFAULT_WORK_ROOT.parent / ".ablation_workspaces"


@dataclass(frozen=True)
class AblationConfig:
    """一轮 Oracle 消融实验的运行配置。

    Attributes:
        variants: 参与的 Oracle 变体，取值见 ``VARIANTS``。
        repeats: 每个「任务 × 变体」的重复次数（每次都从干净副本开始）。
        max_steps: Agent 最大执行轮数，为空时取 ``settings.agent.max_steps``。
        work_root: 工作副本根目录，为空时用 ``DEFAULT_ABLATION_WORK_ROOT``。
        keep_workspaces: 运行结束后是否保留副本。
        tasks_file / expected_tools_file: benchmark 数据文件路径。
        raw_results_file / summary_file / diagnostics_file: 结果输出路径。
    """

    variants: Tuple[str, ...] = VARIANTS
    repeats: int = 3
    max_steps: Optional[int] = None
    work_root: Optional[Path] = None
    keep_workspaces: bool = True
    tasks_file: Optional[Path] = None
    expected_tools_file: Optional[Path] = None
    raw_results_file: Optional[Path] = None
    summary_file: Optional[Path] = None
    diagnostics_file: Optional[Path] = None

    def __post_init__(self) -> None:
        if not self.variants:
            raise ValueError("variants 不能为空")
        unknown = [name for name in self.variants if name not in VARIANTS]
        if unknown:
            raise ValueError(f"不支持的 Oracle 变体: {unknown}，可选值: {VARIANTS}")
        if self.repeats <= 0:
            raise ValueError("repeats 必须为正整数")


def oracle_tools(variant: str, annotation: Mapping[str, Sequence[str]]) -> List[str]:
    """按变体从标注构造工具集（去重并保持标注顺序）。"""
    required = list(annotation.get("required_tools") or [])
    if variant == "oracle_required":
        names = required
    else:
        names = required + list(annotation.get("optional_tools") or [])
    return list(dict.fromkeys(names))


def run_ablation(
    config: Optional[AblationConfig] = None,
    agent: Optional[AgentController] = None,
    tasks: Optional[Sequence[Mapping[str, Any]]] = None,
    expected_tools: Optional[Mapping[str, Mapping[str, Sequence[str]]]] = None,
) -> List[RunRecord]:
    """运行一轮 Oracle 消融实验，返回每次运行的评价记录。

    Args:
        config: 运行配置，为空时使用默认值。
        agent: 已装配的 AgentController；为空时按配置装配（需要真实 API Key）。
        tasks: 任务列表，为空时从 ``config.tasks_file`` 读取。
        expected_tools: 标注，为空时从 ``config.expected_tools_file`` 读取。

    Returns:
        按「任务 → 变体 → 重复序号」排列的 RunRecord 列表。
    """
    config = config or AblationConfig()
    settings = get_settings()
    max_steps = config.max_steps if config.max_steps is not None else settings.agent.max_steps
    work_root = config.work_root if config.work_root is not None else DEFAULT_ABLATION_WORK_ROOT
    task_list = list(tasks) if tasks is not None else load_tasks(config.tasks_file)
    annotations = (
        dict(expected_tools)
        if expected_tools is not None
        else load_expected_tools(config.expected_tools_file)
    )
    controller = agent if agent is not None else build_agent(settings)

    records: List[RunRecord] = []
    for task in task_list:
        task_id = str(task.get("task_id", ""))
        if not workspace_ready(task_source_dir(task)):
            logger.warning("跳过任务 %s：初始工作区尚未就绪", task_id)
            continue

        try:
            frozen = _freeze_task(task, controller)
        except Exception as exc:
            logger.error("任务 %s 无法确定统一任务语义: %s", task_id, exc)
            records.extend(
                _error_record(task_id, variant, repeat, exc)
                for variant in config.variants
                for repeat in range(1, config.repeats + 1)
            )
            continue

        annotation = annotations.get(task_id) or {}
        required = list(annotation.get("required_tools") or [])
        acceptable = required + list(annotation.get("optional_tools") or [])

        for variant in config.variants:
            tools = oracle_tools(variant, annotation)
            if not tools:
                logger.warning("任务 %s 缺少工具标注，跳过变体 %s", task_id, variant)
                continue
            for repeat in range(1, config.repeats + 1):
                try:
                    records.append(
                        _run_oracle_once(
                            controller, frozen, variant, repeat, tools,
                            max_steps=max_steps, work_root=work_root,
                            keep_workspaces=config.keep_workspaces,
                            required=required, acceptable=acceptable,
                        )
                    )
                except Exception as exc:
                    # 与主 runner 一致：单次装置故障不能带走整轮已付费的结果
                    logger.error(
                        "任务 %s 变体 %s 第 %d 次运行失败: %s", task_id, variant, repeat, exc
                    )
                    records.append(_error_record(task_id, variant, repeat, exc))
    return records


def _run_oracle_once(
    agent: AgentController,
    task: Mapping[str, Any],
    variant: str,
    repeat: int,
    tools: Sequence[str],
    *,
    max_steps: int,
    work_root: Path,
    keep_workspaces: bool,
    required: Sequence[str],
    acceptable: Sequence[str],
) -> RunRecord:
    """在独立工作副本上用固定标注工具集运行一次任务。"""
    task_id = str(task.get("task_id", ""))
    workspace = prepare_workspace(task, work_root, mode=variant, repeat=repeat)
    agent.default_max_steps = max_steps

    configure_workspace(str(workspace))
    try:
        run_result = run_oracle(agent, task, tools)
    finally:
        configure_workspace(None)

    evidence = collect_success_evidence(run_result, dict(task, workspace_dir=str(workspace)))
    usage = calculate_token_usage(run_result)
    selected = list(run_result.selected_tools)
    result = ExperimentResult(
        task_id=task_id or run_result.task_id,
        experiment_mode=variant,
        task_success=bool(evidence["success"]),
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        total_tokens=usage["total_tokens"],
        execution_time=round(calculate_execution_time(run_result), 4),
        tool_call_count=calculate_tool_call_count(run_result),
        selected_tools=selected,
        error_message=run_result.error_message,
    )
    record = RunRecord(
        result=result,
        tool_recall=calculate_tool_recall(selected, required),
        tool_precision=calculate_tool_precision(selected, acceptable),
        termination_reason=run_result.termination_reason,
        repeat=repeat,
        evidence=evidence,
    )
    logger.info(
        "%s/%s r%d: success=%s tools=%d calls=%d tokens=%d time=%.2fs recall=%.2f precision=%.2f (%s/%s)",
        task_id, variant, repeat, result.task_success, len(selected), result.tool_call_count,
        result.total_tokens, result.execution_time, record.tool_recall, record.tool_precision,
        record.termination_reason, evidence.get("failure_cause") or "-",
    )

    if not keep_workspaces:
        shutil.rmtree(workspace, ignore_errors=True)
    return record


def _output_paths(config: AblationConfig) -> Dict[str, Path]:
    """确定三个输出路径，默认落在 ``results/ablation_oracle/``。"""
    base = get_settings().results.raw_results_file.parent / "ablation_oracle"
    return {
        "raw": resolve_path(config.raw_results_file) if config.raw_results_file else base / "raw_results.csv",
        "summary": resolve_path(config.summary_file) if config.summary_file else base / "summary.csv",
        "diagnostics": (
            resolve_path(config.diagnostics_file) if config.diagnostics_file
            else base / "run_diagnostics.csv"
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行入口：``python -m experiments.ablation``。

    退出码：0 成功；2 缺少 API Key 或参数不合法；3 没有可运行的任务。
    """
    parser = argparse.ArgumentParser(description="Oracle 消融：直接提供预标注工具集")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS),
                        help="参与的 Oracle 变体")
    parser.add_argument("--task-id", nargs="+", default=None, help="只运行指定任务 ID")
    parser.add_argument("--tasks", type=Path, default=None, help="任务清单路径")
    parser.add_argument("--expected-tools", type=Path, default=None, help="Expected Tools 路径")
    parser.add_argument("--repeats", type=int, default=3, help="每个任务×变体的重复次数")
    parser.add_argument("--max-steps", type=int, default=None, help="Agent 最大执行轮数")
    parser.add_argument("--work-root", type=Path, default=None, help="工作副本根目录")
    parser.add_argument("--drop-workspaces", action="store_true", help="运行后删除工作副本")
    parser.add_argument("--raw-out", type=Path, default=None, help="raw_results.csv 输出路径")
    parser.add_argument("--summary-out", type=Path, default=None, help="summary.csv 输出路径")
    parser.add_argument("--diagnostics-out", type=Path, default=None, help="判定证据输出路径")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    if not settings.model.api_key:
        print("错误：缺少 LLM_API_KEY，请在项目根目录 .env 中配置后重试。", file=sys.stderr)
        return 2

    config = AblationConfig(
        variants=tuple(args.variants),
        repeats=args.repeats,
        max_steps=args.max_steps,
        work_root=args.work_root,
        keep_workspaces=not args.drop_workspaces,
        tasks_file=args.tasks,
        expected_tools_file=args.expected_tools,
        raw_results_file=args.raw_out,
        summary_file=args.summary_out,
        diagnostics_file=args.diagnostics_out,
    )

    tasks = load_tasks(config.tasks_file)
    if args.task_id:
        wanted = set(args.task_id)
        unknown = wanted - {str(task.get("task_id")) for task in tasks}
        if unknown:
            print(f"错误：任务清单中不存在这些 task_id: {sorted(unknown)}", file=sys.stderr)
            return 3
        tasks = [task for task in tasks if str(task.get("task_id")) in wanted]

    print(f"模型: {settings.model.model}；变体: {', '.join(config.variants)}；"
          f"max_steps={config.max_steps or settings.agent.max_steps}；repeats={config.repeats}")
    print(f"装置参数: LLM_MAX_TOKENS={settings.model.max_tokens}；"
          f"AGENT_ALLOW_SHELL={settings.agent.allow_shell}")
    records = run_ablation(config, tasks=tasks)
    if not records:
        print("没有可运行的任务：初始工作区未就绪、缺少标注或任务被过滤。", file=sys.stderr)
        return 3

    paths = _output_paths(config)
    write_raw_results(records, paths["raw"])
    write_summary(records, paths["summary"])
    write_diagnostics(records, paths["diagnostics"])
    _print_summary(records)
    _print_attribution(records)
    print()
    print(f"原始结果: {paths['raw']}")
    print(f"汇总结果: {paths['summary']}")
    print(f"判定证据: {paths['diagnostics']}")
    if config.keep_workspaces:
        print(f"工作副本保留在: {resolve_path(config.work_root) if config.work_root else DEFAULT_ABLATION_WORK_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "VARIANTS",
    "DEFAULT_ABLATION_WORK_ROOT",
    "AblationConfig",
    "oracle_tools",
    "run_ablation",
    "main",
]