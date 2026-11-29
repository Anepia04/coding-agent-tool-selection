# 架构与接口契约

本文档描述当前代码的真实架构、模块边界、统一数据结构与跨模块接口。任何跨模块接口变更都必须同步更新本文档与对应测试。

---

## 1. 系统总体架构

```text
┌──────────────────────────────────────────────────────────────┐
│ 数据层  benchmark/ tasks.json · expected_tools.json · workspaces/ │
└──────────────────────────────┬───────────────────────────────┘
                               │ 任务定义 / 初始代码
┌──────────────────────────────▼───────────────────────────────┐
│ 实验层  experiments/                                          │
│   runner.py 编排：工作副本 → 三模式 → 指标 → CSV              │
│   run_baseline / run_fixed_topk / run_adaptive_topk           │
│   evaluate.py 六项指标 · workspace.py 副本 · schemas.py 结构   │
└──────────────────────────────┬───────────────────────────────┘
                               │ AgentController.run(task, mode, max_steps)
┌──────────────────────────────▼───────────────────────────────┐
│ 编排层  agent/                                                │
│   TaskAnalyzer ──> TaskInfo                                   │
│   AgentController：选工具 → get_schemas → chat → 执行 → 回填   │
│   LLMClient：OpenAI 兼容接口封装                               │
└───────────────┬──────────────────────────────┬───────────────┘
                │ 检索 / 选择                   │ schema / 执行
┌───────────────▼──────────────┐  ┌────────────▼───────────────┐
│ 能力层  retrieval/            │  │ 能力层  tools/              │
│   TFIDFRetriever              │  │   ToolRegistry              │
│   AdaptiveSelector            │  │   definitions / implementations │
└───────────────┬──────────────┘  └────────────┬───────────────┘
                │ 配置 / 路径 / 环境变量        │ workspace 安全边界
┌───────────────▼──────────────────────────────▼───────────────┐
│ 基础设施  config.py（.env、路径、K、模式、workspace）          │
└──────────────────────────────────────────────────────────────┘
```

依赖方向自上而下：实验层依赖编排层，编排层依赖能力层与基础设施；`tools/` 与 `retrieval/` 不反向依赖 `agent/` 或 `experiments/`。

---

## 2. 模块职责与边界

| 文件 | 职责 | 边界 |
|---|---|---|
| `config.py` | 路径常量、枚举、分组配置、`.env` 加载、全局单例 | 不含业务逻辑；敏感信息只读环境变量 |
| `agent/llm_client.py` | 消息发送、工具透传、文本 / tool_calls / Token 解析 | 不执行工具、不做任务分析 |
| `agent/task_analyzer.py` | Prompt 约束 + JSON 解析 → `TaskInfo` | 不检索、不选择、不执行 |
| `agent/controller.py` | 任务解析、工具选择、多轮循环、轨迹记录 | 不实现 TF-IDF / Top-K / 工具业务 |
| `retrieval/tfidf_retriever.py` | 中文友好分词、TF-IDF 索引、Cosine 排序 | 不构造查询、不决定最终 K |
| `retrieval/query_utils.py` | 分析阶段的查询构造：否定约束清洗、正向关键词拼接 | 不检索、不选择工具 |
| `retrieval/adaptive_selector.py` | fixed / adaptive 两种选择策略 | 不检索打分 |
| `tools/definitions.py` | `ToolDefinition` 与 16 个工具元数据 | 不实现工具函数 |
| `tools/implementations.py` | 工具函数、路径围栏、命令白名单、输出截断 | 不决定暴露哪些工具 |
| `tools/registry.py` | 注册、查询、schema 生成、执行分发 | 参数业务校验由实现侧负责（当前为 TODO） |
| `experiments/baseline.py` 等 | 三个实验入口，只决定模式与 K，执行逻辑全部交给 Controller | 不实现 Agent 循环 |
| `experiments/evaluate.py` | 六项指标与任务成功判定 | 不执行 Agent、不修改工作区 |
| `experiments/workspace.py` | 工作副本复制 / 重置、改动快照、副本内测试执行 | 不决定成功标准 |
| `experiments/runner.py` | 对照实验编排、结果聚合与 CSV 落盘、CLI | 不绕过 Controller 调用工具 |
| `experiments/schemas.py` | `ExperimentConfig` / `ExperimentResult` / CSV 列 | 结构由 A 维护，C 使用 |
| `benchmark/` | 任务、工作区、Expected Tools | 当前 3 条占位任务 |
| `scripts/` | 检索诊断、任务预标注、真实 API 联调 | 手动执行，不进入 unittest |

---

## 3. 数据流

### 3.1 任务输入

`AgentController.run(task, mode, max_steps)` 支持三种任务输入：

```text
TaskInfo
  -> 直接使用

完整 benchmark 映射
  （含 task_id / description / task_type / language / complexity，
    以及预标注的 retrieval_query / negative_constraints）
  -> TaskInfo.from_dict(task)

自然语言字符串或不完整映射
  -> TaskAnalyzer.analyze(description, task_id) -> TaskInfo
```

预标注字段在实验前由一次性脚本生成并冻结；正式实验中三种模式都走 `TaskInfo.from_dict`，不会再调用 LLM 分析，避免任务语义漂移。若某个 `TaskInfo` 缺少 `retrieval_query`，controller 会在挑选工具前调用一次 TaskAnalyzer 补齐，保证检索器拿到的查询始终非空。

完整映射直接转换的目的是：三种实验模式共享同一份任务语义，避免每种模式重新调用 LLM 造成分析结果漂移。

### 3.2 完整执行链路

```text
task
  -> TaskInfo
  -> _select_tools(task_info, mode)
       baseline      : ToolRegistry.tool_names
       fixed_topk    : TFIDFRetriever.retrieve(task_info)
                       -> AdaptiveSelector.select(..., strategy="fixed")
       adaptive_topk : TFIDFRetriever.retrieve(task_info)
                       -> AdaptiveSelector.select(..., complexity=..., strategy="adaptive")
  -> ToolRegistry.get_schemas(selected_tools)
  -> messages = [system, user(description)]
  -> 循环（最多 max_steps 轮）：
       LLMClient.chat(messages, tools=schemas)
       -> 无 tool_calls：termination_reason="completed"，结束
       -> 有 tool_calls：
            messages += assistant(tool_calls)
            逐个 ToolRegistry.execute_tool(name, arguments)
            messages += tool(tool_call_id, name, result)
            继续下一轮
  -> AgentRunResult
```

### 3.3 会话消息格式

工具调用回填遵循 OpenAI 规范：

```text
assistant:
  {"role": "assistant", "content": ..., "tool_calls": [
      {"id": ..., "type": "function",
       "function": {"name": ..., "arguments": "<JSON 字符串>"}}]}

tool:
  {"role": "tool", "tool_call_id": ..., "name": ..., "content": "<文本结果>"}
```

一个响应中的多个 ToolCall 全部执行，并逐条按 `tool_call_id` 关联回填。

---

## 4. 统一数据结构

### 4.1 TaskInfo

定义于 `agent/task_analyzer.py`。

```text
task_id              str   任务唯一标识，与 benchmark tasks.json 对应
description          str   自然语言任务描述（发给模型；检索查询由分析阶段单独构造）
task_type            str   bug_fix / feature_add / refactor / test_write / doc
language             str   主要编程语言，未知为 unknown
retrieval_query      str   面向检索器的正向关键词；禁止否定词与工具名，缺失时由 controller 调 TaskAnalyzer 补齐
negative_constraints list[str]  任务明确禁止的操作，供评价 / 过滤 / 提示使用
complexity           str   simple / medium / complex（构造时校验）
```

提供 `to_dict()` / `from_dict()`。`retrieval_query` 与 `negative_constraints` 由预标注流程写入 `tasks.json`，实验运行时直接读取，不调用 LLM 重新分析。

### 4.2 ToolDefinition

定义于 `tools/definitions.py`。

```text
name          str   全局唯一工具名
description   str   面向模型的功能描述（进入 schema，有 Token 成本）
category      str   分类，见 config.TOOL_CATEGORIES
parameters    dict  JSON Schema（至少含 type）
function_name str   实现函数名，为空时默认等于 name
search_hints  list[str]  面向检索器的场景词 / 同义词（不进入 schema，零 Token 成本）
```

**描述职责划分**：`description` 只给模型看；`search_hints` 只给检索器看。TF-IDF 文档由 `name + category + search_hints` 构建；旧定义没有 hints 时才回退到 `description`。

### 4.3 RetrievedTool

定义于 `retrieval/tfidf_retriever.py`。

```text
tool_name  str    工具名
score      float  余弦相似度（越大越相关）
rank       int    排名，从 1 开始
```

### 4.4 AgentStep

定义于 `agent/controller.py`。

```text
step_index      int   步骤序号（从 0 开始）
step_type       str   "assistant" | "tool"
content         str   模型文本（assistant）
tool_name       str   工具名（tool）
tool_arguments  dict  工具参数
tool_result     Any   工具返回值
error_message   str   该步骤错误信息
```

### 4.5 AgentRunResult

定义于 `agent/controller.py`。

```text
task_id             str
mode                str   baseline / fixed_topk / adaptive_topk
task_success        bool  Agent 流程是否无错误（不代表任务最终正确性）
selected_tools      list[str]  提供给模型的工具
steps               list[AgentStep]
input_tokens        int
output_tokens       int
total_tokens        int
execution_time      float  秒
tool_call_count     int
error_message       str | None
termination_reason  str | None  completed / max_steps / error
```

### 4.6 ExperimentConfig / ExperimentResult

定义于 `experiments/schemas.py`。

```text
ExperimentConfig:
  mode: str, task_id: str, top_k: int | None, max_steps: int

ExperimentResult:
  task_id, experiment_mode, task_success,
  input_tokens, output_tokens, total_tokens,
  execution_time, tool_call_count, selected_tools, error_message
```

`RESULT_CSV_FIELDS` 与 `ExperimentResult` 字段顺序一致，用于 `results/raw_results.csv`。
落盘时 `selected_tools` 序列化为 JSON 数组字符串（读取时 `json.loads` 还原），`execution_time` 保留 4 位小数。

Recall / Precision 与 `termination_reason` 不在 `ExperimentResult` 中（raw 列契约由 A 冻结），
由 `experiments/runner.py` 的 `RunRecord` 承载，只进入 `summary.csv` 与日志。

`summary.csv` 按实验模式聚合，列顺序见 `runner.SUMMARY_CSV_FIELDS`：

```text
experiment_mode, task_count, success_count, success_rate,
avg_input_tokens, avg_output_tokens, avg_total_tokens,
avg_execution_time, avg_tool_call_count, avg_selected_tools,
avg_tool_recall, avg_tool_precision
```

`run_diagnostics.csv` 逐次记录判定证据与失败归因，列顺序见 `runner.DIAGNOSTICS_CSV_FIELDS`：

```text
task_id, experiment_mode, repeat, task_success, termination_reason, failure_cause,
expects_workspace_change, workspace_changed, tests_ok,
tests_passed, tests_failed, tests_total, no_tests_found, error_message
```

`failure_cause` 取值分两类：

- **装置 / 环境限制**（`runner.LIMIT_CAUSES`）：`output_truncated`（工具参数 JSON 被 `LLM_MAX_TOKENS` 截断）、`step_limit`（撞上 `AGENT_MAX_STEPS`）、`workspace_error`（副本准备等文件系统 / 环境故障，`OSError`）；
- **任务本身未完成**：`runtime_error`、`no_workspace`、`no_change`、`readonly_violation`、`tests_failed`、`no_tests_found`、`tests_unrunnable`。

单次运行的装置故障不会中断整轮实验：`run_experiment` 捕获后为该次运行留下 `workspace_error` / `runtime_error` 记录，其余运行的结果照常落盘。

短路之后未核验的三态字段（`workspace_changed / tests_ok / no_tests_found`）写空串，表示「没走到这一步」，不是「核验通过」。成功运行的 `failure_cause` 为空串。

### 4.7 跨模块契约

```text
AgentRunResult（运行期轨迹）
  -> experiments.evaluate 抽取：task_success / tokens / 耗时 / 调用次数 / selected_tools
  -> ExperimentResult（可落盘结果）+ RunRecord（Recall / Precision / 终止原因 / 判定证据）
  -> results/raw_results.csv（逐次运行）
  -> results/summary.csv（按模式聚合）
  -> results/run_diagnostics.csv（逐次判定证据与失败归因）
```

`AgentRunResult.task_success` 与最终任务成功是两个概念：前者只看 Agent 流程是否报错，后者由 `experiments/evaluate.py` 结合工作副本状态（改动方向 + 测试结果）判定。

---

## 5. 接口定义

### 5.1 LLMClient

```python
class LLMClient:
    def __init__(self, model: str, api_key: str | None = None,
                 base_url: str | None = None, **options) -> None
    def chat(self, messages: Sequence[Message],
             tools: Sequence[dict] | None = None, **kwargs) -> LLMResponse
```

- Key 优先级：显式参数 → `LLM_API_KEY` → `OPENAI_API_KEY`；
- `LLMResponse`：`content / tool_calls / input_tokens / output_tokens / total_tokens / raw`；
- 统一异常 `LLMClientError`；缺少 Key 抛 `ValueError`。

### 5.2 TaskAnalyzer

```python
class TaskAnalyzer:
    def __init__(self, llm_client: LLMClient | None = None) -> None
    def analyze(self, task_description: str, task_id: str | None = None) -> TaskInfo
```

异常：`TaskAnalysisError`（调用失败、非 JSON、字段缺失或枚举非法）。输出除基础字段外，还包含 `retrieval_query`（正向检索关键词）与 `negative_constraints`（禁止操作），供预标注流程写入 `tasks.json`。

### 5.3 TFIDFRetriever

```python
class TFIDFRetriever:
    def fit(self, tool_definitions: Sequence[ToolDefinition]) -> TFIDFRetriever
    def retrieve(self, task_info: TaskInfo | str,
                 top_k: int | None = None) -> list[RetrievedTool]
```

- 分词：英文标识符整体 + 下划线子词；中文连续片段输出单字 + 相邻双字；
- 只消费已构造查询：`TaskInfo` 必须包含非空 `retrieval_query`，为空直接抛 `ValueError`；检索器不读 description，也不做否定清洗；
- 查询词由分析阶段构造（`retrieval/query_utils.py`）：清洗否定约束后作为检索查询；
- 排序稳定，同分保持注册顺序；
- 未 `fit` 调用 `retrieve` 抛 `RuntimeError`；空工具库 / 空词表抛 `ValueError`。

否定清洗是分析阶段的规则启发式，不处理复杂隐含否定；若 `TaskInfo` 缺少 `retrieval_query`，由 `AgentController` 调用一次 TaskAnalyzer 补齐，而不是在检索器里静默回退。

### 5.4 AdaptiveSelector

```python
class AdaptiveSelector:
    def __init__(self, config: SelectionConfig | dict | None = None) -> None
    def select(self, ranked_tools: Sequence[RetrievedTool],
               complexity: str | None = None,
               strategy: str = "fixed") -> list[str]
```

- `fixed`：取前 `config.top_k`；
- `adaptive`：`simple→3 / medium→5 / complex→7`，再用 `[min_k, max_k]` 夹取；
- 实际数量不超过候选工具数；空列表返回 `[]`。

### 5.5 ToolRegistry

```python
class ToolRegistry:
    def register_tool(self, definition: ToolDefinition, implementation: Callable) -> None
    def get_tool(self, name: str) -> tuple[ToolDefinition, Callable]
    def get_all_tools(self) -> list[ToolDefinition]
    def get_tools_by_names(self, names: Iterable[str]) -> list[ToolDefinition]
    def get_schemas(self, names: Iterable[str] | None = None) -> list[dict]
    def execute_tool(self, name: str, arguments: dict | None = None) -> Any
    @property
    def tool_names(self) -> list[str]
```

`get_schemas(None)` 返回全部工具；schema 形如：

```json
{"type": "function",
 "function": {"name": "...", "description": "...", "parameters": {...}}}
```

### 5.6 AgentController

```python
class AgentController:
    def __init__(self, llm_client, task_analyzer, tool_registry,
                 retriever=None, selector=None, default_max_steps=8) -> None
    def run(self, task: TaskInfo | Mapping | str,
            mode: str = "baseline",
            max_steps: int | None = None) -> AgentRunResult
```

- `baseline` 不需要 retriever / selector；
- `fixed_topk` / `adaptive_topk` 缺少依赖时在调用模型前抛 `ValueError`；
- 工具集合在整次任务中保持不变，schema 只获取一次。

### 5.7 experiments

三个实验入口只决定「模式与 K」，执行逻辑全部由 `AgentController` 承担：

```python
run_baseline(agent, task) -> AgentRunResult
run_fixed_topk(agent, task, top_k=5) -> AgentRunResult
run_adaptive_topk(agent, task) -> AgentRunResult
```

- `run_fixed_topk`：临时把 `agent.selector` 换成 `top_k` 生效的 `AdaptiveSelector`，运行结束（含异常）后恢复原对象，避免污染同一 agent 上的其他实验组；`top_k <= 0` 抛 `ValueError`；
- `run_adaptive_topk`：不覆盖 K，实际 K 即 `len(result.selected_tools)`。

指标接口（前四项同时接受 `AgentRunResult` 与 `ExperimentResult`）：

```python
evaluate_task_success(result, task=None) -> bool
collect_success_evidence(result, task=None) -> dict   # 逐项证据 + failure_cause
calculate_token_usage(result) -> dict[str, int]   # input / output / total
calculate_execution_time(result) -> float
calculate_tool_call_count(result) -> int
calculate_tool_recall(selected_tools, expected_tools) -> float
calculate_tool_precision(selected_tools, expected_tools) -> float
```

`evaluate_task_success` 等价于 `collect_success_evidence(...)["success"]`，二者共用同一套短路顺序：

1. 流程失败（`error_message` 非空 / `termination_reason == "error"` / `task_success` 为假）→ False，归因 `output_truncated`（错误信息含「不是合法 JSON」）或 `runtime_error`；
2. 未提供 `task` → 退化为流程级结论；
3. 提供 `task` → 在待评价工作区（`task["workspace_dir"]`，缺省回退 `project_path`）上核验**改动方向**：
   `task["expects_workspace_change"]`（缺省 True）为真时要求相对初始工作区确有改动，为假时（只读分析任务）反而要求没有改动，违反则归因 `no_change` / `readonly_violation`；
4. 最后要求**全部测试通过**（`run_tests` 的 `ok` 为真且 `no_tests_found` 为假）。

第 3、4 步失败时，若 `termination_reason == "max_steps"`，归因优先记为 `step_limit`（装置限制），原始证据仍保留在 evidence 中，便于复核「放宽上限是否也做不对」。

`success_criteria` 中超出测试覆盖的语义要求（如「函数复杂度下降」）需人工复核。
Expected Tools 只用于 Recall / Precision，**不参与成功判定**。

空集合约定：`recall` 的 `expected_tools` 为空 → 1.0（无必需工具）；`precision` 的 `selected_tools` 为空 → 0.0（未提供工具）。

编排与落盘接口（`experiments/runner.py`）：

```python
RunnerConfig(modes, top_k, max_steps, repeats, work_root, keep_workspaces,
             tasks_file, expected_tools_file, raw_results_file, summary_file,
             diagnostics_file)
run_experiment(config=None, agent=None, tasks=None, expected_tools=None) -> list[RunRecord]
build_agent(settings=None, llm_client=None) -> AgentController
load_tasks(path=None) -> list[dict]
load_expected_tools(path=None) -> dict[str, dict]
write_raw_results(records, path=None) -> Path
write_summary(records, path=None) -> Path
write_diagnostics(records, path=None) -> Path
failure_cause_counts(records) -> dict[str, int]   # 只统计失败运行
```

命令行：`python -m experiments.runner [--modes ...] [--task-id ...] [--top-k N] [--max-steps N] [--repeats N] [--keep-workspaces] [--diagnostics-out PATH]`，
退出码 0 成功 / 2 缺少 API Key / 3 无可运行任务。运行结束打印按模式聚合的对照表与失败归因（装置限制 vs 任务未完成）。

### 5.8 工具实现

`tools/implementations.py` 提供 16 个函数：`read_file / write_file / list_files / file_info / edit_file / apply_patch / delete_path / move_path / search_code / find_symbol / list_todos / run_tests / check_syntax / git_status / git_diff / run_command`。

实验侧可通过 `configure_workspace(path)` 在同一进程内切换工具根目录（不同任务工作副本）。

---

## 6. 三种实验模式的执行流程

三种模式共用同一入口、同一循环、同一结果结构，唯一差异是工具选择：

### baseline

```text
selected = tool_registry.tool_names
```

不做任何检索与筛选，schema 成本最高，作为对照组。

### fixed_topk

```text
ranked = retriever.retrieve(task_info)          # 全部工具已排序
selected = selector.select(ranked, strategy="fixed")
```

固定 K（默认 5，受 `SelectionConfig.top_k` 控制），不随任务复杂度变化。

### adaptive_topk

```text
ranked = retriever.retrieve(task_info)
selected = selector.select(ranked,
                           complexity=task_info.complexity,
                           strategy="adaptive")
```

K 由任务复杂度决定（simple→3 / medium→5 / complex→7），并夹在配置区间 `[min_k, max_k]` 内。

### 共同部分

```text
get_schemas(selected) -> chat -> [执行 tool_calls -> 回填 -> chat] -> AgentRunResult
```

selected_tools、schema、循环轮数上限与结果记录方式完全一致，保证对照公平。

### 编排流程（experiments/runner.py）

```text
run_experiment(config, agent, tasks, expected_tools)
  -> load_tasks / load_expected_tools（未显式传入时）
  -> 逐任务：
       workspace_ready：初始工作区只有 .gitkeep 等占位时跳过并告警（不计入成功率）
       _freeze_task：缺 retrieval_query 时只调用一次 TaskAnalyzer 补齐，
                     三种模式与多次重复共用同一份任务语义
  -> 逐「模式 × 重复序号」：
       prepare_workspace：复制 benchmark/workspaces/<task_id> 到
                          .experiment_workspaces/<task_id>/<mode>_r<n>（已存在先删除）
                          并把副本内的 .gitdata 还原为 .git（初始目录保持原名）
       configure_workspace(副本)
         -> run_baseline / run_fixed_topk / run_adaptive_topk
       configure_workspace(None)
       evaluate_task_success(run_result, task + workspace_dir=副本)
       六项指标 -> ExperimentResult + RunRecord
       默认删除副本（keep_workspaces=True 时保留供人工复核）
  -> write_raw_results（逐次运行） / write_summary（按模式聚合）
```

`configure_workspace` 是**进程级**开关，因此实验串行执行；每次运行与每次评价都在
`try/finally` 中取消覆盖（回到 config 配置），避免副本路径泄漏到后续任务。

---

## 7. 执行与终止语义

| 情况 | task_success | termination_reason | 说明 |
|---|---|---|---|
| 模型返回纯文本 | True | `completed` | 正常结束 |
| 达到 max_steps 仍未结束 | True | `max_steps` | 非流程错误 |
| 工具执行失败 | 仍可为 True | 由后续轮次决定 | 错误以 tool 消息回填，模型可修复 |
| 分析 / 检索 / 模型 / 控制器异常 | False | `error` | `error_message` 记录原因 |

工具失败只写入对应 `AgentStep.error_message`，不直接判定任务失败；最终正确性由评价层判定。

---

## 8. 安全边界

由 `tools/implementations.py` 实现（成员 B）：

1. **路径围栏**：所有路径必须是相对路径，解析后必须落在 `AGENT_WORKSPACE_DIR` 内；拒绝绝对路径、盘符、`..`、越界符号链接；
2. **命令执行受开关与白名单双重约束**：`AGENT_ALLOW_SHELL` 缺省为 `true`（`.env` 可覆盖）；置 `false` 时 `run_command` 抛 `PermissionError`，开启后也仅允许白名单程序，且不经过 shell 解析；
3. **输出截断**：工具输出限制在 `MAX_TOOL_OUTPUT_CHARS`，避免撑爆上下文；
4. **敏感环境隔离**：子进程不继承名称含 `API_KEY / TOKEN / SECRET / PASSWORD` 等变量；
5. **工作副本**：实验层（`experiments/workspace.py`）把 `benchmark/workspaces/<task_id>` 复制到 `.experiment_workspaces/<task_id>/<mode>_r<n>` 后运行，避免组间污染；该目录为运行时产物，不进入版本库。Benchmark 为避免嵌套仓库把任务仓库存为 `.gitdata`（见 `benchmark/workspaces/README.md`），`prepare_workspace` 只在**副本内**还原为 `.git`，初始目录保持原名；
6. **快照排除版本库元数据**：`snapshot_workspace` 跳过 `SNAPSHOT_IGNORED_DIR_NAMES`（含 `.git` 与 `.gitdata`）。否则 git 工具写入的元数据、以及「初始叫 `.gitdata` / 副本叫 `.git`」的命名差异，都会让 `workspace_changed` 恒为真，把「什么都没做」误判为成功。

---

## 9. 四人协作关系

| 成员 | 负责范围 | 对外契约 |
|---|---|---|
| A | `agent/`、`retrieval/`、`config.py`、`scripts/`（联调）、共享数据结构协调 | `LLMClient`、`TaskAnalyzer`、`AgentController`、`TFIDFRetriever`、`AdaptiveSelector`、`AgentRunResult` |
| B | `tools/`、`benchmark/` | `ToolDefinition`（含 description / search_hints）、`ToolRegistry`、工具实现、任务工作区 |
| C | `experiments/` | 三个 `run_*` 入口、六项指标、实验结果字段消费 |
| D | `results/`、`docs/`、`demo/`、`presentation/` | 结果文件、图表、文档与展示 |

变更规则：

1. 跨模块接口变更必须同步修改本文档与相关测试；
2. `description` / `search_hints` 的内容由 B 维护，检索逻辑由 A 维护；新增工具必须提供 hints；
3. `benchmark/tasks.json` 的 `project_path` 必须指向 `benchmark/workspaces/<task_id>`；
4. 实验层只消费 `AgentRunResult`，不得绕过 `AgentController` 直接调用工具；
5. 真实 API Key、`.env`、`.devlogs/` 不进入版本库；
6. 任务预标注由 B 执行：`retrieval_query` 只能从 `description` 生成（不得参考 `expected_tools`、不得含否定词或工具名），否定要求写入 `negative_constraints`；默认只补缺失字段，人工复核后提交，描述变更时需重新生成。

---

## 10. 测试与联调现状

| 项目 | 状态 |
|---|---|
| 单元测试 | 195 项，`python -m unittest discover -s tests -v` 全部通过 |
| 覆盖范围 | LLMClient（Mock）、TaskAnalyzer、TF-IDF、AdaptiveSelector、AgentController（单轮 / 多轮 / 异常）、Benchmark 结构、工具注册与 schema、实验入口 / 六项指标 / 工作副本 / 编排落盘 / 失败归因（`tests/test_experiments.py`） |
| 真实 Qwen4-Max | 已完成文本调用与三种模式 Function Calling 冒烟（`scripts/test_qwen_api.py`、`scripts/test_qwen_agent.py`） |
| 检索诊断 | `scripts/probe_retrieval.py`：排名、交集词、recall@K、跨工具噪声词 |
| 实验入口 | 已实现（成员 C）：`run_baseline / run_fixed_topk / run_adaptive_topk` |
| 指标计算 | 已实现（成员 C）：六项指标 + 基于工作副本的成功判定 |
| 正式对照实验 | 已运行两轮（成员 C），模型 `deepseek-flash`。第二轮为当前口径：22 任务 × 3 模式 × 1 重复 = 66 次，291 万 tokens / 18.8 分钟，结果见 `results/raw_results.csv`、`results/summary.csv`、`results/run_diagnostics.csv`；首轮存档在 `results/round1/` |

### 10.1 第二轮（当前口径）

装置参数：`LLM_MAX_TOKENS=8192`、`AGENT_MAX_STEPS=16`、`AGENT_ALLOW_SHELL=true`。
22 个任务全部纳入（`task_017 / 018 / 022` 由 `expects_workspace_change=false` 正确表达只读语义；`task_021` 改为 zipapp 交付，`python -m zipapp` 在白名单内）。

| 模式 | 成功率 | 平均 Token | 平均耗时(s) | 平均调用次数 | 平均工具数 | Recall | Precision |
|---|---|---|---|---|---|---|---|
| baseline | 22/22 = 100% | 64475 | 20.89 | 21.41 | 16.0 | 1.000 | 0.398 |
| fixed_topk | 21/22 = 95.45% | 37482 | 16.01 | 14.23 | 5.0 | 0.938 | 0.827 |
| adaptive_topk | 20/22 = 90.91% | 30144 | 14.43 | 13.91 | 5.27 | 0.943 | 0.813 |

**失败归因（`run_diagnostics.csv`）**：`output_truncated` 0 次、`step_limit` 0 次、`workspace_error` 0 次。
4 次运行撞上 16 轮上限但**全部判定成功**，说明放宽后的上限已足够。3 次失败全部归因于任务本身：

- `task_012`（fixed / adaptive）：`no_change`，检索出的 Top-5 缺 `edit_file`，模型无法改 README，自然结束但工作区无改动；
- `task_020`（adaptive）：`no_tests_found`，同样缺 `edit_file`，移动测试文件后未能同步导入路径，`unittest discover` 找不到测试。

即**装置限制已不再是失败来源**，剩余失败可追溯到检索质量（`edit_file` 的 `search_hints` / 分词），属成员 A 的调优范围。

**与首轮相比结论反转**：首轮 adaptive_topk 成功率最高（83.3% vs baseline 77.8%），第二轮 baseline 最高（100% vs adaptive 90.9%）。
首轮的「动态选择更成功」是装置偏差——`LLM_MAX_TOKENS=2048` 与 `AGENT_MAX_STEPS=8` 对工具更多的 baseline 惩罚更重。
放宽后 baseline 的工具完备性（Recall 恒为 1.0）转化为成功率优势，动态选择的收益体现在**代价**而非成功率：
adaptive_topk 省 53.2% Token、耗时少 31%、Precision 约 2 倍，代价是 9.1 个百分点的成功率。

### 10.2 数据来源与口径限制（引用数字前必读）

第二轮运行到 `task_022` 时，Windows 杀毒/索引服务短暂占用刚复制出的 `.gitdata`，改名抛 `PermissionError` 中断了整轮实验；
当时落盘在循环之后，已完成的 63 次运行未写入 CSV。已修复：`_restore_git_dir` 退避重试、单次运行故障不再中断整轮实验。

`results/raw_results.csv` 的 66 行由以下方式恢复，**六项指标与失败归因均为真实值**：

1. 运行日志记录的真实 `task_success / total_tokens / execution_time / tool_call_count / termination_reason / failure_cause`；
2. `selected_tools` 与 Recall / Precision 由 TF-IDF + Selector **离线确定性重算**（无 API 调用），逐条与日志比对，63 次 0 处不符；
3. `workspace_changed / tests_*` 等逐项证据在**保留的工作副本**上重新执行 `collect_success_evidence` 取回，63 次与当时日志 0 处不符；
4. `task_022` 三次为修复后真实补跑，数据完整。

**唯一缺失**：63 次运行的 `input_tokens` / `output_tokens` 拆分当时未落盘，无法恢复，这两列写 `0`。
因此 `summary.csv` 的 `avg_input_tokens` / `avg_output_tokens` **不可用于分析或绘图**（被 0 值稀释），
`avg_total_tokens` 及其余各列不受影响。需要输入/输出拆分时应重跑一轮。

### 10.3 首轮存档（`results/round1/`）

18 任务 × 3 模式 × 3 重复 = 162 次，318 万 tokens / 37.2 分钟，装置参数 `LLM_MAX_TOKENS=2048`、`AGENT_MAX_STEPS=8`、`AGENT_ALLOW_SHELL=false`。已知偏差：

- **排除 4 个任务**：`task_017 / 018 / 022` 的只读语义当时无法表达（现已由 `expects_workspace_change` 解决）；`task_021` 当时需要 flake8，不在白名单内（现已改为 zipapp）；
- **输出截断**：9 次运行因参数 JSON 被截断判 `error`；
- **轮数上限偏紧**：100/162 次以 `max_steps` 终止，三组成功率被整体压低、组间差异被压平；
- 剔除 9 次装置性错误后为 baseline 80.8% / fixed 80.0% / adaptive 88.2%，排序与含错误口径一致，但**该排序在第二轮被推翻**，不应作为结论引用。

真实 API 脚本手动执行、不进入 unittest；运行环境需可访问模型服务。
