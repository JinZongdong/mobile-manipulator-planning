"""Filesystem safety and compatibility contract tests for the new launcher."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("workspace_launcher", PROJECT / "project.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class LauncherContract(unittest.TestCase):
    def setUp(self):
        parent = PROJECT / "code/maintenance/.test_workspaces"
        parent.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="contract_", dir=parent)
        self.root = Path(self.temp.name).resolve()
        self.assertTrue(self.root.is_relative_to(PROJECT))
        self.source = self.root / "code/example"
        self.source.mkdir(parents=True)
        (self.source / "probe.py").write_text(
            "from pathlib import Path\nimport sys\n"
            "r=Path(__file__).resolve().parent\n"
            "assert r==Path.cwd()\n"
            "assert (r/'scene.xml').read_text()=='model'\n"
            "assert (r/'README.md').read_text()=='frozen readme'\n"
            "raise SystemExit(7)\n", encoding="utf-8")
        (self.source / "scene.xml").write_text("model", encoding="utf-8")
        (self.source / "README.md").write_text("frozen readme", encoding="utf-8")
        (self.root / "README.md").write_text("current navigation", encoding="utf-8")
        maintenance = self.root / "code/maintenance"
        maintenance.mkdir()
        self.manifest = maintenance / "layout_manifest.json"
        self.manifest.write_text(json.dumps({"entries": [
            {"original": name, "organized": "code/example/" + name}
            for name in ("probe.py", "scene.xml", "README.md")],
            "runtime_overlay_allowlist": ["README.md"]}), encoding="utf-8")
        state_dir = maintenance / ".runtime"
        self.patcher = patch.multiple(launcher, ROOT=self.root, MANIFEST=self.manifest,
                                     STATE_DIR=state_dir, STATE=state_dir / "active.json")
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        self.temp.cleanup()

    def test_real_child_failure_preserves_source_and_restores_navigation(self):
        with launcher.compatibility() as state:
            self.assertEqual(launcher.execute("probe.py", [], state, python=sys.executable), 7)
        self.assertFalse((self.root / "probe.py").exists())
        self.assertFalse((self.root / "scene.xml").exists())
        self.assertEqual((self.root / "README.md").read_text(), "current navigation")
        self.assertTrue((self.source / "probe.py").is_file())
        self.assertFalse(launcher.STATE.exists())

    def test_latest_canonical_edit_used_on_next_run(self):
        (self.source / "probe.py").write_text("edited source", encoding="utf-8")
        with launcher.compatibility():
            self.assertEqual((self.root / "probe.py").read_text(), "edited source")
        self.assertEqual((self.source / "probe.py").read_text(), "edited source")

    def test_live_progress_logs_output_and_preserves_failure_exit(self):
        (self.source / "probe.py").write_text(
            "import time,sys\nprint('准备规划',flush=True)\ntime.sleep(.25)\n"
            "print('开始执行',flush=True)\nsys.exit(3)\n", encoding="utf-8")
        with launcher.compatibility() as state:
            result = launcher.execute("probe.py", [], state, python=sys.executable,
                                      show_status=True, status_interval=.05)
            self.assertEqual(result, 3)
        logs = list((self.root / "results/manual/logs").glob("*.console.log"))
        self.assertEqual(len(logs), 1)
        text = logs[0].read_text(encoding="utf-8")
        self.assertIn("准备规划", text)
        self.assertIn("开始执行", text)
        self.assertIn("[运行状态]", text)
        self.assertFalse((self.root / "probe.py").exists())

    def test_unregistered_root_file_never_overwritten(self):
        (self.root / "probe.py").write_text("unregistered work", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            with launcher.compatibility():
                self.fail("must not execute")
        self.assertEqual((self.root / "probe.py").read_text(), "unregistered work")

    def test_changed_runtime_copy_retained_for_review(self):
        with self.assertRaisesRegex(RuntimeError, "被修改"):
            with launcher.compatibility():
                # On Windows a hidden file cannot be truncated with ordinary
                # open("w"); simulate a deliberate editor change after reveal.
                launcher.hidden(self.root / "probe.py", False)
                (self.root / "probe.py").write_text("runtime edit", encoding="utf-8")
        self.assertEqual((self.root / "probe.py").read_text(), "runtime edit")
        self.assertTrue(launcher.STATE.is_file())
        self.assertNotEqual((self.source / "probe.py").read_text(), "runtime edit")

    def test_stale_completed_worker_is_recovered(self):
        launcher.STATE_DIR.mkdir()
        target = self.root / "probe.py"
        target.write_bytes((self.source / "probe.py").read_bytes())
        launcher.save_state({"worker_pid": None, "files": [
            {"original": "probe.py", "runtime_sha256": launcher.digest(target)}]})
        with launcher.compatibility():
            self.assertTrue(target.exists())
        self.assertFalse(target.exists())
        self.assertFalse(launcher.STATE.exists())

    def test_second_launch_is_refused_while_first_holds_lock(self):
        with launcher.exclusive():
            with self.assertRaises(RuntimeError):
                with launcher.exclusive():
                    self.fail("must not share a compatibility workspace")

    def test_path_traversal_is_refused(self):
        with self.assertRaises(ValueError):
            launcher.inside("../../outside.txt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
