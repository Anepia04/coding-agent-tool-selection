"""在终端展示同一 Benchmark 任务在三种策略下的运行结果。"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import textwrap
from pathlib import Path
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TRACE_DIR = ROOT / ".devlogs" / "demo"
MODES = {
    "baseline": "全量工具",
    "fixed_topk": "固定 Top-K",
    "adaptive_topk": "自适应 Top-K",
}
TERMINATION = {"completed": "正常结束", "max_steps": "达到轮数上限", "error": "运行错误"}


def load_task(task_id):
    tasks = json.loads((ROOT / "benchmark" / "tasks.json").read_text(encoding="utf-8"))
    for task in tasks:
        if task["task_id"] == task_id:
            return task
    raise ValueError(f"Benchmark 中找不到任务 {task_id}。")


def archive_rows(filename, task_id):
    with (RESULTS / filename).open(encoding="utf-8-sig", newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            mode = row["experiment_mode"]
            if row["task_id"] != task_id or mode not in MODES:
                continue
            if mode in rows:
                raise ValueError(f"{filename} 中 {task_id}/{mode} 有多条记录，演示需要第二轮单次归档。")
            rows[mode] = row
        return rows


def load_archive(task_id):
    results = archive_rows("raw_results.csv", task_id)
    diagnostics = archive_rows("run_diagnostics.csv", task_id)
    if any(mode not in results or mode not in diagnostics for mode in MODES):
        raise ValueError(f"{task_id} 缺少完整的第二轮归档数据。")

    runs = []
    for mode in MODES:
        row, evidence = results[mode], diagnostics[mode]
        runs.append({
            "mode": mode,
            "selected_tools": json.loads(row["selected_tools"]),
            "success": row["task_success"].lower() == "true",
            "tests_passed": int(evidence["tests_passed"]),
            "tests_total": int(evidence["tests_total"]),
            "termination_reason": evidence["termination_reason"],
            "failure_cause": evidence["failure_cause"],
            "tool_calls": int(row["tool_call_count"]),
            "total_tokens": int(row["total_tokens"]),
            "seconds": float(row["execution_time"]),
        })
    return runs


def summarize_step(step):
    """只保留工具调用、目标路径和结果摘要。"""
    arguments = step.tool_arguments
    target = next((str(arguments[key]) for key in ("path", "file_path", "test_path")
                   if arguments.get(key)), "")
    result = step.tool_result if isinstance(step.tool_result, dict) else {}
    if step.error_message:
        outcome = "调用失败"
    elif step.tool_name == "run_tests" and result:
        outcome = ("未发现测试" if result.get("no_tests_found") else
                   f"测试通过 {result.get('passed', 0)}/{result.get('total', 0)}")
    else:
        outcome = "调用失败" if result.get("ok") is False else "已执行"
    return {"tool": step.tool_name, "target": " ".join(target.split())[:120], "outcome": outcome}


def run_live(task, trace_path):
    # 延迟导入，让归档展示和轨迹回放可以只用 Python 标准库。
    from config import get_settings

    settings = get_settings()
    if not settings.model.api_key:
        raise ValueError("请先在本地 .env 或环境变量中设置 LLM_API_KEY，再使用 --live。")

    from experiments.evaluate import collect_success_evidence
    from experiments.runner import build_agent
    from experiments.workspace import prepare_workspace
    from tools.implementations import configure_workspace

    agent = build_agent(settings)
    trace_dir = trace_path.parent.resolve()
    trace_dir.mkdir(parents=True, exist_ok=True)
    root = trace_dir / f"session-{uuid4().hex}"
    root.mkdir()
    capture = {"task_id": task["task_id"], "model": settings.model.model, "runs": []}
    try:
        for mode, label in MODES.items():
            print(f"运行 {label}…", flush=True)
            workspace = prepare_workspace(task, root / "workspaces", mode=mode)
            configure_workspace(str(workspace))
            try:
                result = agent.run(task, mode=mode)
            finally:
                configure_workspace(None)

            evidence = collect_success_evidence(result, dict(task, workspace_dir=str(workspace)))
            capture["runs"].append({
                "mode": mode,
                "selected_tools": result.selected_tools,
                "success": evidence["success"],
                "tests_passed": evidence["tests_passed"],
                "tests_total": evidence["tests_total"],
                "termination_reason": result.termination_reason,
                "failure_cause": evidence["failure_cause"],
                "tool_calls": result.tool_call_count,
                "total_tokens": result.total_tokens,
                "seconds": result.execution_time,
                "steps": [summarize_step(step) for step in result.steps if step.step_type == "tool"],
            })
        staged = root / "trace.json"
        staged.write_text(json.dumps(capture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(trace_path)
    finally:
        if root.resolve().parent == trace_dir:
            shutil.rmtree(root)
    return capture


def print_demo(task, runs, source):
    print(f"\n{task['task_id']} / {task['task_type']} / {task['complexity']}")
    print(task["description"])
    print(source)
    for run in runs:
        tools = run["selected_tools"]
        print(f"\n{MODES[run['mode']]}（{len(tools)} 个候选工具）")
        print(textwrap.fill(", ".join(tools), width=87, initial_indent="  ",
                            subsequent_indent="  ", break_long_words=False,
                            break_on_hyphens=False))
        for position, step in enumerate(run.get("steps", ()), start=1):
            target = f" {step['target']}" if step["target"] else ""
            print(f"  {position:2}. {step['tool']}{target}  {step['outcome']}")
        status = "任务通过" if run["success"] else "任务未通过"
        reason = TERMINATION.get(run["termination_reason"], run["termination_reason"] or "未知")
        tests = (f"测试 {run['tests_passed']}/{run['tests_total']} 通过"
                 if run["tests_total"] else "未记录通过用例")
        failure = f"，失败归因 {run['failure_cause']}" if run["failure_cause"] else ""
        print(f"  {status}，{tests}，{reason}{failure}")

    print("\n策略                 工具调用    总 Token    耗时（秒）")
    for run in runs:
        print(f"{run['mode']:<20}{run['tool_calls']:>6}{run['total_tokens']:>13,}"
              f"{run['seconds']:>12.2f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="展示三种工具选择策略在同一任务上的运行结果。")
    parser.add_argument("--task-id", default="task_001", help="Benchmark 任务 ID")
    parser.add_argument("--live", action="store_true", help="调用已配置的模型并录制工具轨迹")
    args = parser.parse_args(argv)
    try:
        task = load_task(args.task_id)
        trace_path = TRACE_DIR / f"{task['task_id']}.json"
        if args.live:
            capture = run_live(task, trace_path)
            print_demo(task, capture["runs"], f"本次实跑（模型 {capture['model']}）")
            print(f"\n轨迹已保存到 {trace_path.relative_to(ROOT)}")
        elif trace_path.is_file():
            capture = json.loads(trace_path.read_text(encoding="utf-8"))
            print_demo(task, capture["runs"], f"本地实跑轨迹回放（模型 {capture['model']}）")
        else:
            print_demo(task, load_archive(task["task_id"]), "第二轮归档结果（单任务）")
            print("\n归档提供候选工具和结果指标。使用 --live 可录制逐步工具轨迹。")
    except ModuleNotFoundError as exc:
        parser.error(f"实跑需要安装 requirements.txt 中的依赖（缺少 {exc.name}）。")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
