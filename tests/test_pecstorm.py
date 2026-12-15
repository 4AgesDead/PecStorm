"""Тесты единой команды `pecstorm` (без запуска тяжёлых стадий)."""

import unittest

import pecstorm


class TestPecstormCLI(unittest.TestCase):
    def test_commands_declared(self):
        for name in ("detect", "reconstruct", "evaluate", "train", "charts",
                     "merge", "labels", "video", "dashboard-video",
                     "dashboard-report", "coords-table", "plot-gt", "report",
                     "status"):
            self.assertIn(name, pecstorm.COMMANDS)
            script = pecstorm.COMMANDS[name][0]
            if script:
                self.assertTrue((pecstorm.ROOT / script).exists(), script)

    def test_parser_passes_flags_to_stage(self):
        ap = pecstorm.build_parser()
        args, unknown = ap.parse_known_args(["detect", "--start", "0", "--end", "10"])
        self.assertEqual(args.cmd, "detect")
        combined = list(getattr(args, "extra", []) or []) + list(unknown)
        self.assertIn("--start", combined)
        self.assertIn("0", combined)

    def test_launch_stop_flag(self):
        ap = pecstorm.build_parser()
        args, _ = ap.parse_known_args(["launch", "--stop"])
        self.assertTrue(args.stop)

    def test_no_command_prints_help(self):
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = pecstorm.main([])
        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn("pecstorm", out)
        self.assertIn("launch", out)


    def test_pid_alive_matches_the_complete_pid(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        output = '"python.exe","1234","Console","1","12,000 K"'
        with patch("pecstorm.subprocess.run", return_value=SimpleNamespace(stdout=output)):
            self.assertFalse(pecstorm.pid_alive(12))
            self.assertTrue(pecstorm.pid_alive(1234))

    def test_pid_alive_rejects_non_positive_pid_without_process_lookup(self):
        from unittest.mock import patch

        with patch("pecstorm.subprocess.run") as run:
            self.assertFalse(pecstorm.pid_alive(0))
            self.assertFalse(pecstorm.pid_alive(-1))
            run.assert_not_called()



if __name__ == "__main__":
    unittest.main()
