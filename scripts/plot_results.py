"""根据仓库中已归档的 CSV 生成实验图表。"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker


RESULTS = Path(__file__).resolve().parents[1] / "results"
FIGURES = RESULTS / "figures"
INK = "#182A40"
MUTED = "#53667A"
GRID = "#E1E8EF"
BASELINE, FIXED, ADAPTIVE = "#586C83", "#4B59A5", "#087C70"
MAIN_MODES = ("baseline", "fixed_topk", "adaptive_topk")
MAIN_LABELS = ("全量工具", "固定 Top-5", "自适应 Top-K")
MAIN_COLORS = (BASELINE, FIXED, ADAPTIVE)
ORACLE_MODES = ("oracle_required", "oracle_expected")
ORACLE_LABELS = ("仅必需工具", "必需＋可选工具")
ORACLE_COLORS = (ADAPTIVE, FIXED)


def configure_style():
    families = (
        "Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "PingFang SC",
        "SimHei", "WenQuanYi Zen Hei",
    )
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((family for family in families if family in available), None)
    if font is None:
        raise RuntimeError("绘图需要支持中文的字体，例如 Noto Sans CJK SC 或微软雅黑。")
    plt.rcParams.update({
        "font.family": [font],
        "font.size": 13,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
    })


def read_results(path):
    with (RESULTS / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def figure(rows, columns, title, subtitle, source, *, left=0.17):
    fig, axes = plt.subplots(rows, columns, figsize=(13.33, 7.5), squeeze=False)
    fig.subplots_adjust(left=left, right=0.96, bottom=0.16, top=0.75,
                        wspace=0.56, hspace=0.72)
    fig.text(0.063, 0.93, title, size=28, weight="bold", va="top")
    fig.text(0.063, 0.847, subtitle, size=13, color=MUTED, va="top")
    fig.text(0.063, 0.056, source, size=11, color=MUTED, va="bottom")
    return fig, axes.flat


def save(fig, filename):
    fig.savefig(FIGURES / filename, dpi=200)
    plt.close(fig)


def percent(value):
    return f"{100 * value:.1f}".removesuffix(".0") + "%"


def bars(ax, title, values, labels, colors, data_labels, *, limit, ticks, tick_format):
    positions = range(len(labels))
    ax.set_title(title, loc="left", pad=14, size=16, weight="bold", color=INK)
    ax.barh(positions, values, color=colors, height=0.46, zorder=3)
    ax.set_yticks(positions, labels, color=INK)
    ax.set_ylim(len(labels) - 0.52, -0.48)
    ax.set_xticks(ticks)
    ax.set_xlim(0, limit)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(tick_format))
    ax.grid(axis="x", color=GRID, lw=0.9)
    ax.tick_params(length=0, pad=8, labelsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for y, (value, label) in enumerate(zip(values, data_labels)):
        ax.text(value + limit * 0.022, y, label, va="center", size=12, weight="bold")


def format_number(value, _):
    return f"{value:g}"


def format_percent(value, _):
    return f"{100 * value:.0f}%"


def plot_outcomes(rows, labels, colors, title, subtitle, source, filename):
    fig, (success_ax, token_ax) = figure(1, 2, title, subtitle, source)
    counts = [(int(row["success_count"]), int(row["task_count"])) for row in rows]
    rates = [succeeded / runs for succeeded, runs in counts]
    count_labels = [f"{percent(rate)} ({succeeded}/{runs})"
                    for rate, (succeeded, runs) in zip(rates, counts)]
    tokens = [float(row["avg_total_tokens"]) for row in rows]
    step = 20_000 if max(tokens) > 40_000 else 10_000
    bars(success_ax, "任务成功率", rates, labels, colors, count_labels,
         limit=1.43, ticks=(0, 0.25, 0.5, 0.75, 1), tick_format=format_percent)
    bars(token_ax, "平均总 Token / 次", tokens, labels, colors,
         [f"{value:,.0f}" for value in tokens], limit=max(tokens) * 1.28,
         ticks=range(0, int(max(tokens)) + 1, step),
         tick_format=lambda value, _: f"{value / 1000:g}k" if value else "0")
    save(fig, filename)


def plot_execution_metrics(rows):
    fig, axes = figure(
        2, 2, "第二轮主实验的执行与检索指标",
        "执行代价按每次任务运行平均，检索指标按人工标注的工具集合计算。",
        "数据来源  results/summary.csv，每种策略 22 次运行",
    )
    metrics = (
        ("avg_execution_time", "平均执行耗时（秒）", 27, range(0, 26, 5), format_number),
        ("avg_tool_call_count", "平均工具调用次数", 27, range(0, 26, 5), format_number),
        ("avg_tool_recall", "平均 Recall", 1.27, (0, .25, .5, .75, 1), format_percent),
        ("avg_tool_precision", "平均 Precision", 1.27, (0, .25, .5, .75, 1), format_percent),
    )
    for ax, (key, title, limit, ticks, tick_format) in zip(axes, metrics):
        values = [float(row[key]) for row in rows]
        value_labels = ([percent(value) for value in values] if tick_format is format_percent
                        else [f"{value:.2f}" for value in values])
        bars(ax, title, values, MAIN_LABELS, MAIN_COLORS, value_labels,
             limit=limit, ticks=ticks, tick_format=tick_format)
    save(fig, "02_main_execution_retrieval.png")


def plot_retrieval(rows):
    fixed = sorted((row for row in rows if row["strategy"].startswith("fixed@")),
                   key=lambda row: int(row["strategy"].split("@")[1]))
    ks = [int(row["strategy"].split("@")[1]) for row in fixed]
    by_strategy = {row["strategy"]: row for row in rows}
    adaptive = by_strategy["adaptive"]
    coverage = [float(row["full_coverage_rate"]) for row in fixed]
    fig, (ax,) = figure(
        1, 1, "离线消融的必需工具全覆盖率",
        f"全覆盖率衡量拿齐所有必需工具的任务比例。共 {adaptive['task_count']} 个任务。",
        "数据来源  results/ablation_retrieval_summary.csv，离线计算",
        left=0.12,
    )
    fig.subplots_adjust(right=0.94, bottom=0.19, top=0.72)
    ax.plot(ks, coverage, color=FIXED, lw=2.9, marker="o", ms=7,
            label="固定 Top-K 全覆盖率", zorder=4)
    ax.plot(ks, [float(row["avg_recall"]) for row in fixed], color=BASELINE,
            lw=1.6, linestyle="--", label="固定 Top-K 平均 Recall")
    ax.plot(ks, [float(row["avg_precision"]) for row in fixed], color="#965226",
            lw=1.75, linestyle=":", label="固定 Top-K 平均 Precision")
    adaptive_rate = float(adaptive["full_coverage_rate"])
    ax.axhline(adaptive_rate, color=ADAPTIVE, lw=1.6, linestyle="-.",
               label=f"自适应全覆盖率 {percent(adaptive_rate)}")
    for k, offset, alignment in [(5, (13, -23), "left"), (8, (0, 10), "center")]:
        row = by_strategy.get(f"fixed@{k}")
        if row is None:
            continue
        rate, total = float(row["full_coverage_rate"]), int(row["task_count"])
        ax.annotate(f"{percent(rate)} ({round(rate * total)}/{total})", (k, rate),
                    xytext=offset, textcoords="offset points", ha=alignment,
                    color=FIXED, size=12, weight="bold")
    ax.set(xlim=(min(ks) - 0.35, max(ks) + 0.45), ylim=(-0.04, 1.125), xlabel="固定 K")
    ax.set_xticks(ks)
    ax.set_yticks((0, .25, .5, .75, 1))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(format_percent))
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.tick_params(length=0, pad=7, labelsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="lower right", ncol=2, frameon=False, fontsize=11)
    save(fig, "03_retrieval_ablation.png")


def plot_failure_recheck():
    main = read_results("run_diagnostics.csv")
    recheck = read_results("recheck/run_diagnostics.csv")
    oracle = read_results("ablation_oracle/run_diagnostics.csv")
    fig, (ax,) = figure(
        1, 1, "失败任务复核与 Oracle 结果",
        "Top-K 合并主实验和追加复核。Oracle 使用人工标注工具集，每个变体各执行三次。",
        "数据来源  主实验、recheck 与 ablation_oracle 的 run_diagnostics.csv。单元格为成功次数 / 总运行次数。",
        left=0.063,
    )
    fig.subplots_adjust(top=0.76, bottom=0.17)
    ax.set(xlim=(0, 5.2), ylim=(0, 3))
    ax.set_axis_off()
    xs = (1.65, 2.65, 3.65, 4.65)
    columns = ("固定 Top-5", "自适应 Top-K", "Oracle 必需", "Oracle 必需＋可选")
    modes = MAIN_MODES[1:] + ORACLE_MODES
    for x, label in zip(xs, columns):
        ax.text(x, 2.66, label, ha="center", va="center", size=14, weight="bold")
    for y in (2.33, 1.26, 0.19):
        ax.axhline(y, color=GRID, lw=1.1)
    tasks = (("task_012", "更新项目 README"), ("task_020", "移动测试并更新导入"))
    for y, (task_id, task_name) in zip((1.80, 0.73), tasks):
        ax.text(0.02, y + 0.17, task_id, size=16, weight="bold", va="center")
        ax.text(0.02, y - 0.17, task_name, size=12, color=MUTED, va="center")
        for x, mode in zip(xs, modes):
            source = oracle if mode in ORACLE_MODES else main + recheck
            runs = [row for row in source if row["task_id"] == task_id
                    and row["experiment_mode"] == mode]
            wins = sum(row["task_success"].lower() == "true" for row in runs)
            color = ADAPTIVE if wins == len(runs) else ("#9B432F" if not wins else FIXED)
            ax.text(x, y + 0.10, f"{wins}/{len(runs)}", size=23, weight="bold",
                    color=color, ha="center", va="center")
            if len(runs) == 1:
                ax.text(x, y - 0.22, "单次主实验", size=11, color=MUTED,
                        ha="center", va="center")
    save(fig, "05_failure_recheck.png")


def main():
    configure_style()
    FIGURES.mkdir(parents=True, exist_ok=True)

    main_results = {row["experiment_mode"]: row for row in read_results("summary.csv")}
    main_rows = [main_results[mode] for mode in MAIN_MODES]
    plot_outcomes(
        main_rows, MAIN_LABELS, MAIN_COLORS, "第二轮主实验的成功率与 Token 成本",
        "22 个任务分别采用三种策略，每个任务与策略组合执行一次。",
        "数据来源  results/summary.csv。Token 采用运行总量。", "01_main_outcomes.png",
    )
    plot_execution_metrics(main_rows)
    plot_retrieval(read_results("ablation_retrieval_summary.csv"))

    oracle_results = {row["experiment_mode"]: row
                      for row in read_results("ablation_oracle/summary.csv")}
    oracle_rows = [oracle_results[mode] for mode in ORACLE_MODES]
    counts = [float(row["avg_selected_tools"]) for row in oracle_rows]
    plot_outcomes(
        oracle_rows, ORACLE_LABELS, ORACLE_COLORS, "Oracle 消融的成功率与 Token 成本",
        f"每个工具集运行 66 次，平均提供的候选工具数分别为 {counts[0]:.2f} 和 {counts[1]:.2f}。",
        "数据来源  results/ablation_oracle/summary.csv，每个任务与工具集组合重复三次。",
        "04_oracle_ablation.png",
    )
    plot_failure_recheck()


if __name__ == "__main__":
    main()
