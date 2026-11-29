"""消融实验测试（成员 C）：Oracle 工具提供入口、离线检索质量评价与编排落盘。

全部使用 Mock / 脚本化 LLM 与临时工作区，不调用真实 API、不写正式 results 文件。
运行方式（项目根目录）：
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import csv
import unittest
from unittest.mock import MagicMock, patch

from agent.controller import AgentController
from agent.task_analyzer import TaskInfo
from experiments import ablation, retrieval_ablation
from experiments.oracle import run_oracle
from experiments.runner import write_summary
from experiments.workspace import DEFAULT_WORK_ROOT
from retrieval.adaptive_selector import AdaptiveSelector, SelectionConfig
from tools.registry import build_default_registry

from tests.test_experiments import (
    FixingLLM,
    TempDirTestCase,
    build_controller,
    build_ranking,
    task_dict,
    write_project,
)


class TestOracleEntry(unittest.TestCase):
    """run_oracle：工具集被钉死为入参，且不影响后续实验组。"""

    def test_oracle_uses_exact_tool_set(self) -> None:
        controller, mocks = build_controller(top_k=2)

        result = run_oracle(controller, task_dict(), ["write_file", "run_tests"])

        self.assertEqual(result.selected_tools, ["write_file", "run_tests"])
        mocks["retriever"].retrieve.assert_not_called()

    def test_oracle_ignores_top_k_and_complexity(self) -> None:
        controller, _ = build_controller(top_k=1, min_k=1, max_k=1)
        names = ["read_file", "write_file", "run_tests", "git_diff"]

        result = run_oracle(controller, task_dict(complexity="simple"), names)

        self.assertEqual(result.selected_tools, names)

    def test_oracle_deduplicates_preserving_order(self) -> None:
        controller, _ = build_controller()

        result = run_oracle(controller, task_dict(), ["run_tests", "write_file", "run_tests"])

        self.assertEqual(result.selected_tools, ["run_tests", "write_file"])

    def test_oracle_restores_dependencies(self) -> None:
        controller, _ = build_controller()
        retriever, selector = controller.retriever, controller.selector

        run_oracle(controller, task_dict(), ["write_file"])

        self.assertIs(controller.retriever, retriever)
        self.assertIs(controller.selector, selector)

    def test_oracle_restores_dependencies_after_failure(self) -> None:
        controller, mocks = build_controller()
        retriever, selector = controller.retriever, controller.selector
        mocks["llm"].chat.side_effect = RuntimeError("api down")

        result = run_oracle(controller, task_dict(), ["write_file"])

        self.assertFalse(result.task_success)
        self.assertIs(controller.retriever, retriever)
        self.assertIs(controller.selector, selector)

    def test_oracle_rejects_empty_tool_set(self) -> None:
        controller, _ = build_controller()
        with self.assertRaises(ValueError):
            run_oracle(controller, task_dict(), [])

    def test_oracle_rejects_unregistered_tool(self) -> None:
        controller, _ = build_controller()
        with self.assertRaises(ValueError):
            run_oracle(controller, task_dict(), ["write_file", "not_a_tool"])


class TestOracleTools(unittest.TestCase):
    """oracle_tools：两种口径的工具集构造。"""

    def setUp(self) -> None:
        self.annotation = {
            "required_tools": ["read_file", "write_file"],
            "optional_tools": ["run_tests", "write_file"],
        }

    def test_required_variant(self) -> None:
        self.assertEqual(
            ablation.oracle_tools("oracle_required", self.annotation),
            ["read_file", "write_file"],
        )

    def test_expected_variant_unions_and_deduplicates(self) -> None:
        self.assertEqual(
            ablation.oracle_tools("oracle_expected", self.annotation),
            ["read_file", "write_file", "run_tests"],
        )

    def test_empty_annotation(self) -> None:
        self.assertEqual(ablation.oracle_tools("oracle_required", {}), [])


class TestRetrievalAblation(unittest.TestCase):
    """离线检索质量评价：以标注为金标准，不触碰模型。"""

    def setUp(self) -> None:
        self.ranking = build_ranking(
            ["read_file", "search_code", "edit_file", "run_tests", "list_files", "git_diff"]
        )

    def test_full_coverage_and_noise(self) -> None:
        metrics = retrieval_ablation.evaluate_selection(
            ["read_file", "search_code", "edit_file"],
            required=["read_file", "edit_file"],
            optional=["run_tests"],
            ranked_tools=self.ranking,
        )

        self.assertTrue(metrics["full_coverage"])
        self.assertEqual(metrics["missing_required"], [])
        self.assertEqual(metrics["noise_tools"], ["search_code"])
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["required_mean_rank"], 2.0)  # ranks 1 与 3

    def test_missing_required_breaks_full_coverage(self) -> None:
        metrics = retrieval_ablation.evaluate_selection(
            ["read_file", "search_code"],
            required=["read_file", "edit_file"],
            optional=[],
            ranked_tools=self.ranking,
        )

        self.assertFalse(metrics["full_coverage"])
        self.assertEqual(metrics["missing_required"], ["edit_file"])
        self.assertAlmostEqual(metrics["recall"], 0.5)

    def test_empty_required_counts_as_covered(self) -> None:
        metrics = retrieval_ablation.evaluate_selection(
            ["read_file"], required=[], optional=[], ranked_tools=self.ranking
        )

        self.assertTrue(metrics["full_coverage"])
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["required_mean_rank"], 0.0)

    def test_build_rows_sweeps_k_and_matches_selector(self) -> None:
        tasks = [task_dict(complexity="simple"), task_dict(task_id="task_002", complexity="complex")]
        expected = {
            "task_001": {"required_tools": ["read_file", "edit_file"], "optional_tools": ["run_tests"]},
            "task_002": {"required_tools": ["run_tests"], "optional_tools": []},
        }

        rows = retrieval_ablation.build_rows(
            tasks, expected, max_k=4, selector_config=SelectionConfig(top_k=5, min_k=3, max_k=8)
        )

        strategies = [row["strategy"] for row in rows if row["task_id"] == "task_001"]
        self.assertEqual(strategies, ["baseline", "fixed@1", "fixed@2", "fixed@3", "fixed@4", "adaptive"])
        baseline_row = next(row for row in rows if row["strategy"] == "baseline")
        self.assertEqual(baseline_row["selected_count"], len(build_default_registry()))
        self.assertTrue(baseline_row["full_coverage"])
        adaptive_rows = [row for row in rows if row["strategy"] == "adaptive"]
        self.assertEqual([row["selected_count"] for row in adaptive_rows], [3, 7])

    def test_summary_and_missing_counts(self) -> None:
        rows = [
            {"strategy": "fixed@1", "selected_count": 1, "recall": 0.5, "precision": 1.0,
             "full_coverage": False, "required_mean_rank": 2.0, "missing_required": ["edit_file"]},
            {"strategy": "fixed@1", "selected_count": 1, "recall": 0.5, "precision": 1.0,
             "full_coverage": False, "required_mean_rank": 4.0, "missing_required": ["edit_file"]},
            {"strategy": "baseline", "selected_count": 16, "recall": 1.0, "precision": 0.4,
             "full_coverage": True, "required_mean_rank": 3.0, "missing_required": []},
        ]

        summary = retrieval_ablation.summarize(rows)

        self.assertEqual([row["strategy"] for row in summary], ["fixed@1", "baseline"])
        self.assertAlmostEqual(summary[0]["full_coverage_rate"], 0.0)
        self.assertAlmostEqual(summary[0]["avg_required_mean_rank"], 3.0)
        self.assertAlmostEqual(summary[1]["full_coverage_rate"], 1.0)
        self.assertEqual(
            retrieval_ablation.missing_tool_counts(rows), {"fixed@1": {"edit_file": 2}, "baseline": {}}
        )


class TestAblationRunner(TempDirTestCase):
    """run_ablation：工作副本隔离、变体标注与 CSV 落盘。"""

    def setUp(self) -> None:
        super().setUp()
        self.initial = self.root / "initial"
        write_project(self.initial)
        self.task = task_dict(project_path=str(self.initial))
        self.expected = {
            "task_001": {
                "required_tools": ["write_file", "run_tests"],
                "optional_tools": ["read_file"],
            }
        }
        self.work_root = self.root / "ablation_copies"

    def build_agent(self, llm=None):
        registry = build_default_registry()
        # 故意让检索结果不含 write_file：oracle 必须绕过它才能成功
        names = ["read_file", "search_code", "list_files", "run_tests", "git_diff"]
        remaining = [name for name in registry.tool_names if name not in names]
        retriever = MagicMock()
        retriever.retrieve.return_value = build_ranking(names + remaining)
        analyzer = MagicMock()
        analyzer.analyze.return_value = TaskInfo(
            task_id="task_001", description=self.task["description"],
            task_type="bug_fix", language="python",
            retrieval_query="除零异常 修复 单元测试", complexity="simple",
        )
        return AgentController(
            llm_client=llm if llm is not None else FixingLLM(),
            task_analyzer=analyzer,
            tool_registry=registry,
            retriever=retriever,
            selector=AdaptiveSelector(SelectionConfig(top_k=5, min_k=3, max_k=8)),
        )

    def config(self, **overrides) -> ablation.AblationConfig:
        defaults = dict(work_root=self.work_root, repeats=1)
        defaults.update(overrides)
        return ablation.AblationConfig(**defaults)

    def test_variants_use_annotated_tools_and_succeed(self) -> None:
        agent = self.build_agent()

        records = ablation.run_ablation(
            self.config(), agent=agent, tasks=[self.task], expected_tools=self.expected
        )

        self.assertEqual(
            [record.result.experiment_mode for record in records],
            ["oracle_required", "oracle_expected"],
        )
        self.assertEqual(records[0].result.selected_tools, ["write_file", "run_tests"])
        self.assertEqual(records[1].result.selected_tools, ["write_file", "run_tests", "read_file"])
        for record in records:
            self.assertTrue(record.result.task_success, record.result.error_message)
            self.assertAlmostEqual(record.tool_recall, 1.0)
            self.assertAlmostEqual(record.tool_precision, 1.0)
            self.assertEqual(record.termination_reason, "completed")

    def test_summary_accepts_oracle_labels(self) -> None:
        agent = self.build_agent()
        records = ablation.run_ablation(
            self.config(), agent=agent, tasks=[self.task], expected_tools=self.expected
        )

        path = write_summary(records, self.root / "summary.csv")
        with open(path, encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        self.assertEqual([row["experiment_mode"] for row in rows], list(ablation.VARIANTS))
        self.assertTrue(all(row["success_rate"] == "1.0" for row in rows))

    def test_repeats_and_variant_copies_are_isolated(self) -> None:
        agent = self.build_agent()

        records = ablation.run_ablation(
            self.config(repeats=2), agent=agent, tasks=[self.task], expected_tools=self.expected
        )

        self.assertEqual(len(records), 4)
        self.assertEqual([record.repeat for record in records], [1, 2, 1, 2])
        for variant in ablation.VARIANTS:
            for repeat in (1, 2):
                self.assertTrue((self.work_root / "task_001" / f"{variant}_r{repeat}").is_dir())
        self.assertTrue(all(record.result.task_success for record in records))

    def test_default_work_root_does_not_collide_with_main_runner(self) -> None:
        self.assertNotEqual(ablation.DEFAULT_ABLATION_WORK_ROOT, DEFAULT_WORK_ROOT)

    def test_missing_annotation_skips_variant(self) -> None:
        agent = self.build_agent()

        records = ablation.run_ablation(
            self.config(), agent=agent, tasks=[self.task], expected_tools={"task_001": {}}
        )

        self.assertEqual(records, [])

    def test_single_run_failure_does_not_abort_ablation(self) -> None:
        agent = self.build_agent()
        original = ablation.prepare_workspace
        calls = {"n": 0}

        def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise PermissionError("[WinError 5] 拒绝访问")
            return original(*args, **kwargs)

        with patch.object(ablation, "prepare_workspace", flaky):
            records = ablation.run_ablation(
                self.config(), agent=agent, tasks=[self.task], expected_tools=self.expected
            )

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].evidence["failure_cause"], "workspace_error")
        self.assertTrue(records[1].result.task_success)

    def test_ablation_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            ablation.AblationConfig(variants=())
        with self.assertRaises(ValueError):
            ablation.AblationConfig(variants=("baseline",))
        with self.assertRaises(ValueError):
            ablation.AblationConfig(repeats=0)


if __name__ == "__main__":
    unittest.main()