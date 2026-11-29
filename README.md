# 面向 Coding Agent 的任务感知动态工具选择方法研究

**Task-Aware Dynamic Tool Selection for Coding Agents**

一个轻量级 Python Coding Agent 研究原型：根据当前编程任务，从工具库中动态选择合适工具子集提供给大模型，并通过对照实验比较不同工具提供策略在任务成功率、Token 消耗与执行效率上的差异。

---

## 1. 项目简介

Coding Agent 通常把全部工具 schema 随每轮请求发送给模型。工具数量增加后，这会带来两类问题：一是 schema 占用大量上下文 Token；二是无关工具干扰模型决策。本项目研究的问题是：

> 能否在每一轮任务开始前，根据任务语义与复杂度，只向模型提供"当前任务真正需要"的工具？

项目支持三种可对照的实验模式：

| 实验模式 | 工具提供策略 | 作用 |
|---|---|---|
| `baseline` | 提供工具库中的全部工具 | 对照组，衡量动态选择的收益 |
| `fixed_topk` | TF-IDF 检索后固定选择 Top-K | 验证"一定程度筛选"的效果 |
| `adaptive_topk` | TF-IDF 检索后按任务复杂度动态确定 K | 验证"任务感知"相对固定 K 的优势 |

三种模式共用同一套 Agent 执行逻辑，唯一差异是"进入循环前向模型暴露哪些工具"。

### 当前进度

| 状态 | 内容 |
|---|---|
| 已完成 | Agent 框架（多轮 Function Calling）、LLMClient（OpenAI 兼容）、TaskAnalyzer（含结构化检索字段）、TF-IDF 检索、AdaptiveSelector、工具库与安全边界、22 个 Benchmark 任务与预标注、**三组实验入口 + 工作副本隔离 + 六项指标 + 失败归因 + 结果落盘（成员 C）** |
| 待完成 | 结果统计与可视化、Demo 与汇报材料（成员 D）；检索效果持续调优（成员 A） |

---

## 2. 目录结构

```text
coding-agent-tool-selection/
├── agent/                     # Coding Agent 核心（成员 A）
│   ├── controller.py          # AgentController：任务编排与多轮工具调用循环
│   ├── llm_client.py          # LLMClient：OpenAI 兼容接口封装
│   └── task_analyzer.py       # TaskAnalyzer / TaskInfo：自然语言任务结构化
│
├── retrieval/                 # 动态工具选择（成员 A）
│   ├── tfidf_retriever.py     # TF-IDF + Cosine Similarity 工具检索
│   ├── query_utils.py         # 分析阶段查询构造：否定清洗 + 正向关键词
│   └── adaptive_selector.py   # Fixed / Adaptive Top-K 选择
│
├── tools/                     # 工具库（成员 B）
│   ├── definitions.py         # ToolDefinition 与 16 个工具元数据
│   ├── implementations.py     # 工具函数实现与工作区安全边界
│   └── registry.py            # ToolRegistry：注册、schema 生成、执行
│
├── benchmark/                 # 实验任务与标注（成员 B）
│   ├── tasks.json             # Benchmark 任务（22 条，含 retrieval_query 预标注）
│   ├── expected_tools.json    # required / optional 工具标注
│   └── workspaces/            # 每个任务独立的初始代码工作区（task_001 … task_022 全部就绪）
│       └── task_0NN/          # 任务仓库以 .gitdata 存放，实验副本内还原为 .git
│
├── experiments/               # 实验入口与评价（成员 C）
│   ├── baseline.py            # run_baseline：提供全部工具
│   ├── fixed_topk.py          # run_fixed_topk：检索后固定取 K 个
│   ├── adaptive_topk.py       # run_adaptive_topk：按复杂度动态确定 K
│   ├── evaluate.py            # 六项指标 + 任务成功判定 + 失败归因证据
│   ├── workspace.py           # 工作副本复制 / 重置 / 改动快照 / 副本内测试
│   ├── runner.py              # 对照实验编排、CSV 落盘、CLI 入口
│   ├── retrieval_ablation.py  # 消融一：以标注为金标准评价检索/选择（离线零成本）
│   ├── oracle.py              # run_oracle：直接提供指定工具集，绕过检索与选择
│   ├── ablation.py            # 消融二：Oracle 上限实验编排与 CLI
│   └── schemas.py             # ExperimentConfig / ExperimentResult
│
├── results/                   # 实验结果（成员 D）
│   ├── raw_results.csv        # 每次实验原始记录（列契约由成员 A 冻结）
│   ├── summary.csv            # 按模式聚合的汇总
│   ├── run_diagnostics.csv    # 逐次判定证据与失败归因（装置限制 vs 任务未完成）
│   ├── ablation_retrieval.csv / _summary.csv   # 消融一：检索质量与 required 全覆盖率
│   ├── ablation_oracle/       # 消融二：Oracle 工具提供的成功率 / Token 上限
│   ├── round1/                # 首轮运行存档（LLM_MAX_TOKENS=2048 / AGENT_MAX_STEPS=8）
│   ├── recheck/               # 失败可复现性探针：3 个失败配置各追加 2 次
│   └── figures/               # 统计图表
│
├── demo/                      # 单任务终端演示（成员 D）
│   └── cli.py                 # 三种策略的归档展示与实跑轨迹回放
│
├── scripts/                   # 联调与诊断脚本（手动执行）
│   ├── probe_retrieval.py     # TF-IDF 检索诊断：排名、交集词、召回、噪声词
│   ├── preanalyze_tasks.py    # 任务预标注：生成 retrieval_query / 约束
│   ├── plot_results.py        # 从实验结果 CSV 生成图表
│   ├── test_qwen_api.py       # 真实 API 连通性冒烟
│   └── test_qwen_agent.py     # 真实三种模式 Function Calling 联调
│
├── tests/                     # 单元测试（217 项）
├── docs/architecture.md       # 架构与接口契约
├── workspace/                 # 工具文件操作 / 命令执行的活动目录
├── .experiment_workspaces/    # 主实验工作副本（运行时生成，不进入版本库）
├── .ablation_workspaces/      # 消融实验工作副本（与主实验隔离）
│
├── config.py                  # 统一配置与 .env 加载
├── requirements.txt
├── .env.example               # 环境变量模板（复制为 .env 使用）
├── .gitignore
└── README.md
```

---

## 3. 技术栈

| 类别 | 选型 | 用途 |
|---|---|---|
| 语言 | Python 3.10+ | 全部模块（依赖 `dataclass`、`X | None` 等语法） |
| 检索 | scikit-learn | `TfidfVectorizer`、`cosine_similarity` |
| 模型调用 | openai SDK | 对接 Qwen、DeepSeek 等 OpenAI 兼容接口 |
| 配置 | python-dotenv | 自动加载项目根目录 `.env` |
| 测试 | 标准库 unittest | 不引入额外测试框架 |
| 可视化 | matplotlib（绘图时安装） | 实验结果图表 |

项目不引入 LangChain、AutoGen 等 Agent 框架，执行循环由 `AgentController` 自行实现。

---

## 4. 环境配置

```bash
# 1. 创建并激活虚拟环境（Windows PowerShell）
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. 安装依赖
pip install -r requirements.txt

# 3. 准备环境变量
copy .env.example .env
# 编辑 .env，至少填写 LLM_API_KEY
```

`.env` 已被 `.gitignore` 忽略，**禁止提交真实密钥**。系统环境变量优先于 `.env`，便于 CI 或临时覆盖。

### 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `LLM_MODEL` | `qwen4-max`（模板） | 模型名称 |
| `LLM_API_KEY` | 空 | API Key，仅从环境变量读取 |
| `LLM_BASE_URL` | 阿里云 MaaS 兼容地址（模板） | OpenAI 兼容接口地址 |
| `LLM_TEMPERATURE` | `0.0` | 采样温度 |
| `LLM_MAX_TOKENS` | `2048` | 单次回复上限 |
| `AGENT_MAX_STEPS` | `8` | Agent 最大执行轮数 |
| `AGENT_WORKSPACE_DIR` | `workspace` | 工具文件操作 / 命令执行的活动目录 |
| `AGENT_ALLOW_SHELL` | `true` | 是否允许 `run_command`（关闭时该工具抛 `PermissionError`；开启也仅允许白名单程序） |
| `RETRIEVAL_TOP_K` | `5` | Fixed Top-K 的 K |
| `ADAPTIVE_MIN_K` / `ADAPTIVE_MAX_K` | `3` / `8` | Adaptive Top-K 的取值区间 |
| `DEFAULT_EXPERIMENT_MODE` | `baseline` | 默认实验模式 |

---

## 5. 快速开始

### 5.1 装配一次 Agent 运行

```python
from agent.controller import AgentController
from agent.llm_client import LLMClient
from agent.task_analyzer import TaskAnalyzer, TaskInfo
from config import get_settings
from retrieval.adaptive_selector import AdaptiveSelector, SelectionConfig
from retrieval.tfidf_retriever import TFIDFRetriever
from tools.registry import build_default_registry

settings = get_settings()
llm = LLMClient(
    model=settings.model.model,
    api_key=settings.model.api_key,
    base_url=settings.model.base_url,
    temperature=settings.model.temperature,
)

registry = build_default_registry()
retriever = TFIDFRetriever().fit(registry.get_all_tools())
selector = AdaptiveSelector(SelectionConfig(top_k=5, min_k=3, max_k=8))

agent = AgentController(
    llm_client=llm,
    task_analyzer=TaskAnalyzer(llm),
    tool_registry=registry,
    retriever=retriever,
    selector=selector,
)

task = TaskInfo(
    task_id="demo",
    description="修复 calculator.py 的除零异常并补充测试，不要修改其他模块",
    task_type="bug_fix",
    language="python",
    retrieval_query="calculator 除零异常 修复 单元测试 代码",
    negative_constraints=["不修改其他模块"],
    complexity="simple",
)

for mode in ("baseline", "fixed_topk", "adaptive_topk"):
    result = agent.run(task, mode=mode, max_steps=8)
    print(mode, result.selected_tools, result.tool_call_count,
          result.total_tokens, result.termination_reason)
```

`task` 支持三种输入：

- `TaskInfo`：跳过分析，直接使用；
- 完整 benchmark 任务字典（含 `task_id / description / task_type / language / complexity`）：直接转 `TaskInfo`，保证三种模式使用同一份任务语义；
- 自然语言字符串：调用 `TaskAnalyzer.analyze()` 分析。

### 5.2 手动联调脚本

```bash
python scripts/test_qwen_api.py       # 文本请求 + Token usage
python scripts/test_qwen_agent.py     # 三种模式的真实 Function Calling
py scripts/probe_retrieval.py         # 检索排名 / 召回 / 噪声诊断
```

以上脚本需要真实 API Key，**不进入 unittest 自动流程**。

### 5.3 运行测试

```bash
python -m unittest discover -s tests -v
```

当前 217 项测试全部通过（含 `tests/test_experiments.py` 的实验入口、指标、工作副本、编排落盘与失败归因测试）。

### 5.4 运行三组对照实验

```bash
# 全部任务 × 三种模式（需要 .env 中的 LLM_API_KEY）
python -m experiments.runner

# 只跑指定任务，重复 3 次，保留工作副本便于人工复核
python -m experiments.runner --task-id task_001 --repeats 3 --keep-workspaces

# 自定义 K 与轮数上限
python -m experiments.runner --top-k 5 --max-steps 8

# 放宽装置限制跑全量（系统环境变量优先于 .env，无需改动密钥文件）
LLM_MAX_TOKENS=8192 AGENT_MAX_STEPS=16 AGENT_ALLOW_SHELL=true \
  python -m experiments.runner --repeats 1 --keep-workspaces
```

实验流程：复制 `benchmark/workspaces/<task_id>` 到 `.experiment_workspaces/<task_id>/<mode>_r<n>`
→ 在副本上运行 Agent → 以「工作区改动方向符合 `expects_workspace_change` + 全部测试通过」判定任务成功 → 写出
`results/raw_results.csv`（逐次运行）、`results/summary.csv`（按模式聚合）与
`results/run_diagnostics.csv`（逐次判定证据与失败归因）。

- 初始工作区尚未就绪的任务（只有 `.gitkeep` 占位）会被跳过并告警，不计入成功率；
- 正式实验前先执行 `python scripts/preanalyze_tasks.py` 冻结 `retrieval_query`，保证三种模式共用同一份任务语义；
- Expected Tools 只用于 Recall / Precision，不参与任务成功判定；
- **失败归因**：`run_diagnostics.csv` 的 `failure_cause` 区分装置/环境限制（`output_truncated` = 输出被 `LLM_MAX_TOKENS` 截断、`step_limit` = 撞上 `AGENT_MAX_STEPS`、`workspace_error` = 副本准备等环境故障）与任务本身未完成（`no_change` / `readonly_violation` / `tests_failed` 等）。运行结束会在终端打印按模式的归因统计。
- **当前数据的口径限制**：第二轮有 63 次运行因中断后从日志与保留副本精确重建，`input_tokens` / `output_tokens` 两列为 `0`（当时未落盘、无法恢复），故 `summary.csv` 的 `avg_input_tokens` / `avg_output_tokens` **不可用于分析或绘图**；`avg_total_tokens` 与其余各列均为真实值。详见 `docs/architecture.md` §10.2。

### 5.5 两个消融实验

```bash
# 消融一：检索/选择策略的有效性（离线确定性计算，不需要 API Key、零成本）
python -m experiments.retrieval_ablation --max-k 8

# 消融二：Oracle 上限——直接把预标注工具集交给模型（需要 API Key）
LLM_MAX_TOKENS=8192 AGENT_MAX_STEPS=16 AGENT_ALLOW_SHELL=true \
  python -m experiments.ablation --repeats 3
```

- **消融一**以 `expected_tools.json` 为金标准，评价 `baseline` / `fixed@1..8` / `adaptive` 共 10 个策略的工具集质量。关键指标是 **required 全覆盖率**（必需工具是否全被选中）而非平均 Recall：Recall 0.938 的 fixed@5 只有 77.3% 的任务拿全了必需工具，而漏一个可写文件的工具就直接等于任务失败。输出 `results/ablation_retrieval.csv` 与 `results/ablation_retrieval_summary.csv`。
- **消融二**用 `oracle_required`（只给必需工具）与 `oracle_expected`（必需 ∪ 可选）两个变体替代检索结果，测量「候选集一定给对」时省 Token / 提成功率的上限。`oracle − adaptive` 的差即检索缺陷造成的损失；在 oracle 下仍失败的任务与检索无关。输出 `results/ablation_oracle/`。
- **已跑完 132 次（22 × 2 × 3）的两条结论**：① 成功率上限 **95.45%**，失败全部集中在 `task_020`（0/3），而 `task_012` 在 oracle 下 3/3 成功——即 adaptive 与上限之间的缺口**全部**来自检索漏选 `edit_file`；② **把候选集压到比 Top-5 更小并不继续省 Token**：`oracle_required` 平均只给 3.64 个工具，平均 tokens 反而略高于 adaptive（31700 vs 30144），说明省 Token 的收益在 16→5 这一段就已兑现，5 以下趋于平坦。详见 `docs/architecture.md` §10.6。
- Oracle 实验的工作副本默认落在 `.ablation_workspaces/`，**与主实验隔离**——副本准备会先删除同名目录，共用根目录会破坏已保留的复核证据。

### 5.6 生成实验图表

```bash
python -m pip install "matplotlib>=3.8.0"
python scripts/plot_results.py
```

脚本离线读取已归档的 CSV，将第二轮主实验、两个消融和失败复核的 PNG 写入 `results/figures/`。图表使用总 Token，中文标签需要系统安装支持中文的字体（如微软雅黑或 Noto Sans CJK SC）。

### 5.7 演示任务一

```bash
python -m demo.cli --task-id task_001
```

终端展示三种策略的候选工具、测试判定、调用次数、总 Token 和耗时。默认展示本地保存的实跑轨迹，首次使用时展示第二轮归档结果。两种展示方式均可离线使用。

在本地配置好模型和 `LLM_API_KEY` 后，使用 `python -m demo.cli --task-id task_001 --live` 可以实际执行三种策略，并将逐步工具调用摘要保存到 `.devlogs/demo/task_001.json`。每种策略从独立任务副本开始，实跑结果与正式实验 CSV 分开保存。

---

## 6. 模块职责

| 模块 | 职责 | 不负责 |
|---|---|---|
| `agent/llm_client.py` | 消息发送、工具 schema 透传、文本 / tool_calls / Token 解析、异常统一 | 执行工具 |
| `agent/task_analyzer.py` | 自然语言 → `TaskInfo`，字段校验与 JSON 解析 | 检索、选择、执行 |
| `agent/controller.py` | 任务分析、工具选择、schema 获取、多轮工具调用、结果记录 | TF-IDF / Top-K 算法、工具业务逻辑 |
| `retrieval/tfidf_retriever.py` | 中文友好分词、工具索引、Cosine 相似度排序 | 构造查询、决定最终工具数量 |
| `retrieval/query_utils.py` | 分析阶段构造检索查询：清洗否定约束，保留正向关键词 | 检索打分、工具选择 |
| `retrieval/adaptive_selector.py` | Fixed / Adaptive Top-K 选择 | 检索打分 |
| `tools/definitions.py` | 工具元数据（模型描述 + 检索 hints） | 实现与注册 |
| `tools/implementations.py` | 工具函数、路径围栏、命令白名单、输出截断 | 决定暴露哪些工具 |
| `tools/registry.py` | 工具注册、查询、schema 转换、执行分发 | 工具业务逻辑 |
| `experiments/` | 三组实验入口、工作副本隔离、指标计算、结果落盘 | Agent 执行逻辑 |
| `benchmark/` | 任务清单、初始工作区、Expected Tools 标注 | 实验执行 |
| `results/` | 原始结果、汇总结果、图表 | 采集逻辑 |
| `config.py` | 全局配置、`.env` 加载、路径常量 | 业务逻辑 |

---

## 7. 四人分工

| 成员 | 负责内容 | 代码目录 |
|---|---|---|
| 成员 A | 项目架构、Agent 框架、任务分析、动态工具选择算法、系统接口设计与集成 | `agent/`、`retrieval/`、`config.py`、`scripts/`（联调脚本） |
| 成员 B | 工具库设计与实现、Benchmark 任务与工作区、Expected Tools 标注 | `tools/`、`benchmark/` |
| 成员 C | 三组实验设计与执行、实验入口、自动化评估 | `experiments/` |
| 成员 D | 实验结果统计与可视化、项目文档、Demo 与最终汇报 | `results/`、`docs/`、`demo/`、（后续）`presentation/` |

协作约定：

- 成员 A 负责总体架构与跨模块接口协调（`experiments/schemas.py` 等共享数据结构由 A 定义），但不代替其他成员实现业务模块；
- `experiments/schemas.py` 位于成员 C 目录，但字段契约由 A 维护，修改需同步更新 `docs/architecture.md`；
- 工具使用两条描述：`description` 面向模型（进 schema，有 Token 成本），`search_hints` 面向检索器（零 Token 成本），由成员 B 维护。

---

## 8. 后续开发计划

| 阶段 | 工作内容 | 负责成员 |
|---|---|---|
| 1 | ✅ 已完成：22 个 Benchmark 任务、对应工作区与 Expected Tools 全部就绪，`retrieval_query` 已预标注 | B |
| 2 | ✅ 已完成：`run_baseline / run_fixed_topk / run_adaptive_topk` + 工作副本复制 / 重置（`experiments/workspace.py`） | C |
| 3 | ✅ 已完成：`evaluate.py` 六项指标（成功率、Token、耗时、调用次数、Recall、Precision）+ `runner.py` 编排与 CSV 落盘 | C |
| 4 | ✅ 已运行两轮：首轮 18 任务 × 3 模式 × 3 重复 = 162 次（存档 `results/round1/`）；**第二轮为当前口径**，22 任务 × 3 模式 × 1 重复 = 66 次，`LLM_MAX_TOKENS=8192` / `AGENT_MAX_STEPS=16` / `AGENT_ALLOW_SHELL=true`，装置性失败归零。成功率 baseline 100% / fixed 95.5% / adaptive 90.9%，adaptive 省 53.2% Token。**结论与首轮反转**，口径与数据来源限制见 `docs/architecture.md` §10 | C |
| 5 | 结果统计、图表、Demo 与汇报材料 | D |
| 6 | 持续维护接口契约、检索效果调优（hints / 分词）、回归测试 | A |
| 4b | ✅ 已完成两个消融：消融一（离线零成本）`fixed@5` 的 required 全覆盖率仅 77.3%、`adaptive` 81.8%、`fixed@8` 100%，漏选集中在 `edit_file`；消融二 Oracle 132 次（22 × 2 × 3）成功率上限 95.45%，`task_012` 可救 / `task_020` 不可救，且候选集压到 5 以下不再省 Token。见 `docs/architecture.md` §10.5–10.6 | C |

---

## 9. 开发约定

- 不硬编码模型名、路径与 K 值，统一走 `config.py`；
- API Key 只从环境变量读取，不打印、不提交；
- 工具文件操作与命令执行限定在 `workspace`（或实验工作副本）内，`run_command` 默认关闭；
- 新增或修改跨模块接口时，同步更新 `docs/architecture.md` 与 `tests/`；
- 真实 API 联调脚本手动执行，不加入 unittest。
