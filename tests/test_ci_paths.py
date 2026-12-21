"""Unit tests for the affected-path CI classifier and workflow."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ci_paths.py"
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def _load_ci_paths():
    spec = importlib.util.spec_from_file_location("ci_paths", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CiPathsClassificationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ci_paths = _load_ci_paths()

    def classify(self, *paths):
        return self.ci_paths.classify(list(paths))

    def test_docs_only_markdown_assets_recipes(self):
        for paths in (
            ["README.md"],
            ["docs/CLI_REFERENCE.md"],
            ["assets/logo.png"],
            ["recipes/qwen4/dgx-spark.sh"],
            ["LICENSE"],
            [".github/ISSUE_TEMPLATE/bug_report.yml"],
            ["README.md", "docs/CI.md", "assets/a.png"],
        ):
            with self.subTest(paths=paths):
                self.assertTrue(self.classify(*paths)["docs_only"])

    def test_docs_only_false_when_code_changes(self):
        for paths in (
            ["README.md", "src/main.cpp"],
            ["src/metal/metal_smallbox.hpp"],
            ["Makefile"],
            ["tests/test_host.cpp"],
            ["scripts/ci_paths.py"],
        ):
            with self.subTest(paths=paths):
                self.assertFalse(self.classify(*paths)["docs_only"])

    def test_host_shared_code(self):
        for path in (
            "src/main.cpp",
            "src/server.hpp",
            "src/models/qwen4/config.hpp",
            "tests/test_host.cpp",
            "tests/test_spec16_host.cpp",
            "tools/warpgrid_tui.cpp",
            "third_party/stb_image.h",
            "Makefile",
        ):
            with self.subTest(path=path):
                self.assertTrue(self.classify(path)["host"])

    def test_python_only_paths(self):
        combined = self.classify("scripts/fleet_e2e.py", "bench/tests/test_fleet_e2e.py")
        self.assertTrue(combined["python"])
        for category in ("docs_only", "host", "metal", "cuda", "rocm", "vulkan", "windows", "workflows"):
            self.assertFalse(combined[category], f"expected {category}=False for Python-only PR")

        for path in (
            "scripts/fleet_e2e.py",
            "scripts/e2e_hardening_suite.py",
            "scripts/qwen4/check.py",
            "bench/tests/test_fleet_e2e.py",
            "bench/tests/test_run.py",
            "bench/run.py",
            "bench/suite.toml",
            "configs/fleet_e2e.example.toml",
            "configs/qwen4_00_baseline.json",
        ):
            with self.subTest(path=path):
                res = self.classify(path)
                self.assertTrue(res["python"])
                for category in ("docs_only", "host", "metal", "cuda", "rocm", "vulkan", "windows", "workflows"):
                    self.assertFalse(res[category], f"expected {category}=False for {path}")

    def test_python_excludes_ci_paths_and_docs(self):
        ci_paths_res = self.classify("scripts/ci_paths.py")
        self.assertTrue(ci_paths_res["workflows"])
        self.assertFalse(ci_paths_res["python"])
        self.assertFalse(ci_paths_res["host"])
        self.assertFalse(ci_paths_res["docs_only"])

        bench_doc_res = self.classify("bench/README.md")
        self.assertTrue(bench_doc_res["docs_only"])
        self.assertFalse(bench_doc_res["python"])
        self.assertFalse(bench_doc_res["host"])

    def test_mixed_cpp_and_python_paths(self):
        for paths in (
            ["src/main.cpp", "scripts/fleet_e2e.py"],
            ["src/server.hpp", "bench/tests/test_run.py", "configs/fleet_e2e.example.toml"],
        ):
            with self.subTest(paths=paths):
                res = self.classify(*paths)
                self.assertTrue(res["host"])
                self.assertTrue(res["python"])
                self.assertFalse(res["docs_only"])

    def test_host_platform_dependencies(self):
        for path in (
            "src/metal/metal_smallbox.hpp",
            "src/models/inkling/cuda/model.hpp",
            "src/models/ergo/cuda/cpu_expert.hpp",
            "src/models/qwen4/rocm/nvfp4_gfx11.hpp",
            "src/models/qwen4/rocm/cold_moe_offload.hpp",
            "src/vulkan/spv_builder.hpp",
            "src/vulkan/vulkan_mobile_plan.hpp",
        ):
            with self.subTest(path=path):
                self.assertTrue(self.classify(path)["host"])

    def test_platform_paths(self):
        cases = {
            "metal": [
                "src/metal/metal_smallbox.hpp",
                "src/models/qwen4/metal/model.mm",
                "tests/test_metal_kernels.mm",
            ],
            "cuda": [
                "src/cuda/kernels_gguf.cu",
                "src/models/qwen4/cuda/kernels.cu",
                "tests/test_dflash2_cuda.cu",
                "src/sealkv.cu",
            ],
            "rocm": [
                "src/models/qwen4/rocm/kernels.hip",
                "tests/test_rocm_kernels.hip",
            ],
            "vulkan": [
                "src/vulkan/vulkan_kernels.hpp",
                "tests/test_vulkan_kernels.cpp",
            ],
            "windows": [
                "src/win32_compat.hpp",
                "src/vulkan/vulkan_win32_loader.hpp",
            ],
            "workflows": [".github/workflows/ci.yml"],
        }
        for category, paths in cases.items():
            for path in paths:
                with self.subTest(category=category, path=path):
                    self.assertTrue(self.classify(path)[category])

    def test_platform_paths_do_not_leak(self):
        self.assertFalse(self.classify("src/models/qwen4/metal/model.mm")["cuda"])
        self.assertFalse(self.classify("src/metal/kernels.metal")["host"])
        self.assertTrue(self.classify("src/metal/kernels.metal")["metal"])
        self.assertFalse(self.classify("src/rocm/kernels.hip")["host"])
        self.assertTrue(self.classify("src/rocm/kernels.hip")["rocm"])
        self.assertFalse(self.classify("src/models/qwen4/cuda/kernels.cu")["metal"])
        self.assertFalse(self.classify("src/models/qwen4/rocm/kernels.hip")["cuda"])
        self.assertFalse(self.classify("src/vulkan/vulkan_kernels.hpp")["metal"])

    def test_empty_paths(self):
        result = self.classify()
        self.assertFalse(result["docs_only"])
        for category in ("host", "python", "metal", "cuda", "rocm", "vulkan", "windows", "workflows"):
            self.assertFalse(result[category])

    def test_full_matrix(self):
        result = self.ci_paths.full_matrix()
        self.assertFalse(result["docs_only"])
        for category in ("host", "python", "metal", "cuda", "rocm", "vulkan", "windows", "workflows"):
            self.assertTrue(result[category])


class CiWorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import yaml

            cls.workflow = yaml.safe_load(WORKFLOW.read_text())
        except ModuleNotFoundError:
            import json
            import subprocess

            out = subprocess.check_output(
                [
                    "ruby",
                    "-ryaml",
                    "-rjson",
                    "-e",
                    "puts JSON.generate(YAML.safe_load(File.read(ARGV[0])))",
                    str(WORKFLOW),
                ],
                text=True,
            )
            cls.workflow = json.loads(out)

    def test_yaml_syntax(self):
        self.assertIsInstance(self.workflow, dict)
        self.assertEqual(self.workflow["name"], "ci")

    def test_triggers(self):
        on = self.workflow.get("on") or self.workflow.get(True) or self.workflow.get("true")
        self.assertIn("pull_request", on)
        self.assertIn("workflow_dispatch", on)
        self.assertEqual(on["push"]["branches"], ["main"])

    def test_changes_job_outputs(self):
        changes = self.workflow["jobs"]["changes"]
        for category in (
            "docs_only",
            "host",
            "python",
            "metal",
            "cuda",
            "rocm",
            "vulkan",
            "windows",
            "workflows",
        ):
            self.assertIn(category, changes["outputs"])

    def test_platform_jobs_need_changes(self):
        jobs = self.workflow["jobs"]
        for name in (
            "python-tests",
            "linux-nocuda",
            "macos-host",
            "linux-asan",
            "linux-coverage",
            "macos-coverage",
            "windows-mingw",
            "linux-rocm-compile",
        ):
            with self.subTest(job=name):
                self.assertIn("changes", jobs[name]["needs"])
                self.assertIn("needs.changes.outputs", jobs[name]["if"])

    def test_python_tests_job_config(self):
        job = self.workflow["jobs"]["python-tests"]
        self.assertIn("needs.changes.outputs.python == 'true'", job["if"])
        self.assertIn("needs.changes.outputs.docs_only != 'true'", job["if"])
        self.assertNotIn("needs.changes.outputs.host", job["if"])
        run_cmds = "\n".join(step.get("run", "") for step in job["steps"])
        self.assertIn("make bench-test", run_cmds)
        self.assertNotIn("test-nocuda", run_cmds)

    def test_aggregate_gate(self):
        gate = self.workflow["jobs"]["ci-gate"]
        self.assertEqual(gate["if"], "always()")
        for name in (
            "changes",
            "python-tests",
            "linux-nocuda",
            "macos-host",
            "linux-asan",
            "linux-coverage",
            "macos-coverage",
            "windows-mingw",
            "linux-rocm-compile",
        ):
            self.assertIn(name, gate["needs"])


if __name__ == "__main__":
    unittest.main()
