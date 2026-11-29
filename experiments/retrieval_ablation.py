"""消融一：工具检索 / 选择策略的有效性（离线，零 API 成本）。

以 ``benchmark/expected_tools.json`` 的人工标注为金标准，评价「提供给模型的工具集」
本身的质量，而不涉及模型执行。除 Recall / Precision 外，重点看两项：

- **full_coverage**：required_tools 是否被全部选中。task_012 已证明漏选一个必需工具
  会直接导致任务失败（模型手上没有任何可写文件的工具），因此全覆盖率比平均 Recall
  更能预测成功率；
- **required_mean_rank**：必需工具在完整检索排名中的平均位次，衡量检索本身的排序
  质量，与 K 的取值无关。

同时给出 K=1..max_k 的固定选择扫描，用于观察「候选集大小 → 覆盖率 / 噪声」的权衡，
以及 baseline（全部工具）作为参照上界。

用法::

    python -m experiments.retrieval_ablation
    python -m experiments.retrieval_ablation --max-k 8 --out results/ablation_retrieval.csv

负责成员：成员 C
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from config import get_settings
from retrieval.adaptive_selector import AdaptiveSelector, SelectionConfig
from retrieval.tfidf_retriever import TFIDFRetriever
from tools.registry import build_default_registry

from .runner import load_expected_tools, load_tasks
from .workspace import resolve_path

logger = logging.getLogger(__name__)

#: 逐任务明细的列顺序
RETRIEVAL_CSV_FIELDS: tuple[str, ...] = (
    "task_id",
    "strategy",
    "selected_count",
    "recall",
    "precision",
    "full_coverage",
    "required_count",
    "missing_required",
    "noise_tools",
    "required_mean_rank",
    "selected_tools",
)

#: 按策略聚合的列顺序
RETRIEVAL_SUMMARY_FIELDS: tuple[str, ...] = (
    "strategy",
    "task_count",
    "avg_selected_count",
    "avg_recall",
    "avg_precision",
    "full_coverage_rate",
    "avg_required_mean_rank",
)


def evaluate_selection(
    selected: Sequence[str],
    required: Sequence[str],
    optional: Sequence[str],
    ranked_tools: Sequence[Any],
) -> Dict[str, Any]:
    """用金标准标注评价一个工具集，返回逐项指标。

    Args:
        selected: 实际提供给模型的工具名。
        required: 标注的必需工具。
        optional: 标注的可选工具。
        ranked_tools: 完整检索排名（``RetrievedTool`` 序列），用于算必需工具的平均位次。

    Returns:
        含 recall / precision / full_coverage / missing_required / noise_tools /
        required_mean_rank 的字典。required 为空时 recall 与 full_coverage 记为 1.0 / True。
    """
    chosen = set(selected)
    need = set(required)
    acceptable = need | set(optional)
    missing = sorted(need - chosen)
    ranks = {tool.tool_name: tool.rank for tool in ranked_tools}
    required_ranks = [ranks[name] for name in sorted(need) if name in ranks]
    return {
        "selected_count": len(chosen),
        "recall": 1.0 if not need else len(chosen & need) / len(need),
        "precision": 0.0 if not chosen else len(chosen & acceptable) / len(chosen),
        "full_coverage": not missing,
        "required_count": len(need),
        "missing_required": missing,
        "noise_tools": sorted(chosen - acceptable),
        "required_mean_rank": (
            sum(required_ranks) / len(required_ranks) if required_ranks else 0.0
        ),
    }


def build_rows(
    tasks: Sequence[Mapping[str, Any]],
    expected: Mapping[str, Mapping[str, Any]],
    *,
    max_k: int = 8,
    selector_config: Optional[SelectionConfig] = None,
) -> List[Dict[str, Any]]:
    """对每个任务计算 baseline / fixed@1..max_k / adaptive 的工具集质量。"""
    settings = get_settings()
    registry = build_default_registry()
    retriever = TFIDFRetriever().fit(registry.get_all_tools())
    base = selector_config or SelectionConfig(
        top_k=settings.retrieval.top_k,
        min_k=settings.retrieval.adaptive_min_k,
        max_k=settings.retrieval.adaptive_max_k,
    )

    rows: List[Dict[str, Any]] = []
    for task in tasks:
        task_id = str(task.get("task_id", ""))
        query = str(task.get("retrieval_query") or "").strip()
        if not query:
            logger.warning("任务 %s 缺少 retrieval_query，跳过", task_id)
            continue
        annotation = expected.get(task_id) or {}
        required = list(annotation.get("required_tools") or [])
        optional = list(annotation.get("optional_tools") or [])
        ranking = retriever.retrieve(query)

        strategies: List[tuple[str, List[str]]] = [("baseline", list(registry.tool_names))]
        for k in range(1, max_k + 1):
            selector = AdaptiveSelector(replace(base, top_k=k))
            strategies.append((f"fixed@{k}", selector.select(ranking, strategy="fixed")))
        adaptive = AdaptiveSelector(base)
        strategies.append((
            "adaptive",
            adaptive.select(ranking, complexity=task.get("complexity", "medium"), strategy="adaptive"),
        ))

        for strategy, selected in strategies:
            metrics = evaluate_selection(selected, required, optional, ranking)
            rows.append({
                "task_id": task_id,
                "strategy": strategy,
                **metrics,
                "selected_tools": list(selected),
            })
    return rows


def summarize(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """按策略聚合，顺序保持策略首次出现的顺序。"""
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["strategy"]), []).append(row)

    summary = []
    for strategy, group in groups.items():
        count = len(group)
        summary.append({
            "strategy": strategy,
            "task_count": count,
            "avg_selected_count": _mean(row["selected_count"] for row in group),
            "avg_recall": _mean(row["recall"] for row in group),
            "avg_precision": _mean(row["precision"] for row in group),
            "full_coverage_rate": _mean(1.0 if row["full_coverage"] else 0.0 for row in group),
            "avg_required_mean_rank": _mean(row["required_mean_rank"] for row in group),
        })
    return summary


def missing_tool_counts(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, int]]:
    """统计每个策略下各必需工具被漏选的任务数（定位系统性检索缺陷）。"""
    counts: Dict[str, Dict[str, int]] = {}
    for row in rows:
        bucket = counts.setdefault(str(row["strategy"]), {})
        for name in row["missing_required"]:
            bucket[name] = bucket.get(name, 0) + 1
    return counts


def _mean(values: Any) -> float:
    items = list(values)
    return round(sum(items) / len(items), 4) if items else 0.0


def write_rows(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """写出逐任务明细（列表列序列化为 JSON 数组字符串）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RETRIEVAL_CSV_FIELDS))
        writer.writeheader()
        for row in rows:
            payload = dict(row)
            for key in ("missing_required", "noise_tools", "selected_tools"):
                payload[key] = json.dumps(payload[key], ensure_ascii=False)
            writer.writerow(payload)
    logger.info("已写出 %d 条检索消融明细: %s", len(rows), path)
    return path


def write_summary(summary: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """写出按策略聚合的结果。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RETRIEVAL_SUMMARY_FIELDS))
        writer.writeheader()
        writer.writerows(summary)
    logger.info("已写出 %d 个策略的检索消融汇总: %s", len(summary), path)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行入口：``python -m experiments.retrieval_ablation``（不需要 API Key）。"""
    parser = argparse.ArgumentParser(description="用 expected_tools 金标准评价工具检索/选择策略")
    parser.add_argument("--tasks", type=Path, default=None, help="任务清单路径")
    parser.add_argument("--expected-tools", type=Path, default=None, help="Expected Tools 路径")
    parser.add_argument("--max-k", type=int, default=8, help="固定 K 扫描上限（从 1 开始）")
    parser.add_argument("--out", type=Path, default=None, help="逐任务明细输出路径")
    parser.add_argument("--summary-out", type=Path, default=None, help="按策略汇总输出路径")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.max_k <= 0:
        print("错误：--max-k 必须为正整数", file=sys.stderr)
        return 2

    results_dir = get_settings().results.raw_results_file.parent
    out = resolve_path(args.out) if args.out else results_dir / "ablation_retrieval.csv"
    summary_out = (
        resolve_path(args.summary_out) if args.summary_out
        else results_dir / "ablation_retrieval_summary.csv"
    )

    rows = build_rows(load_tasks(args.tasks), load_expected_tools(args.expected_tools), max_k=args.max_k)
    if not rows:
        print("没有可评价的任务：缺少 retrieval_query 预标注。", file=sys.stderr)
        return 3
    summary = summarize(rows)
    write_rows(rows, out)
    write_summary(summary, summary_out)

    print()
    print(f"{'strategy':<12}{'tasks':<7}{'avg_K':<8}{'recall':<9}{'precision':<11}"
          f"{'全覆盖率':<12}{'必需工具平均位次'}")
    for row in summary:
        print(f"{row['strategy']:<12}{row['task_count']:<7}{row['avg_selected_count']:<8.2f}"
              f"{row['avg_recall']:<9.3f}{row['avg_precision']:<11.3f}"
              f"{row['full_coverage_rate']:<12.2%}{row['avg_required_mean_rank']:.2f}")

    print()
    print("系统性漏选（策略 -> 工具: 漏选任务数）")
    for strategy, bucket in missing_tool_counts(rows).items():
        if bucket:
            detail = ", ".join(f"{name}={n}" for name, n in sorted(bucket.items(), key=lambda kv: -kv[1]))
            print(f"  {strategy:<12}{detail}")
    print()
    print(f"明细: {out}")
    print(f"汇总: {summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "RETRIEVAL_CSV_FIELDS",
    "RETRIEVAL_SUMMARY_FIELDS",
    "evaluate_selection",
    "build_rows",
    "summarize",
    "missing_tool_counts",
    "write_rows",
    "write_summary",
    "main",
]