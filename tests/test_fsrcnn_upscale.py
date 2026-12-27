import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fsrcnn_upscale as cli  # noqa: E402

TEST_MODELS_DIR = REPO_ROOT / ".test-models"
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def has_cv2_dnn_superres() -> bool:
    try:
        import cv2  # type: ignore

        return hasattr(cv2, "dnn_superres")
    except ImportError:
        return False


HAS_DNN_SUPERRES = has_cv2_dnn_superres()


class TestPureLogic(unittest.TestCase):
    def test_parse_target_valid(self) -> None:
        self.assertEqual(cli.parse_target("1080x1920"), (1080, 1920))
        self.assertEqual(cli.parse_target(" 352X640 "), (352, 640))

    def test_parse_target_invalid(self) -> None:
        for bad in ["1080", "1080*1920", "0x1920", "-10x20", "axb", ""]:
            with self.assertRaises(ValueError):
                cli.parse_target(bad)

    def test_make_even(self) -> None:
        self.assertEqual(cli.make_even(1), 2)
        self.assertEqual(cli.make_even(2), 2)
        self.assertEqual(cli.make_even(3), 4)
        self.assertEqual(cli.make_even(704), 704)
        self.assertEqual(cli.make_even(705), 706)

    def test_check_aspect_ratio(self) -> None:
        ok, diff = cli.check_aspect_ratio(704, 1248, 1080, 1920)
        self.assertTrue(ok)
        self.assertLessEqual(diff, 0.02)

        ok_bad, diff_bad = cli.check_aspect_ratio(704, 1248, 1080, 1080)
        self.assertFalse(ok_bad)
        self.assertGreater(diff_bad, 0.02)

    def test_select_model_auto(self) -> None:
        sel_down = cli.select_model(1080, 1920, 1080, 1920, "auto")
        self.assertFalse(sel_down["needs_sr"])
        self.assertIsNone(sel_down["model_key"])

        sel_x2 = cli.select_model(704, 1248, 1080, 1920, "auto")
        self.assertTrue(sel_x2["needs_sr"])
        self.assertEqual(sel_x2["model_key"], "x2")
        self.assertEqual(sel_x2["filename"], "FSRCNN_x2.pb")
        self.assertEqual(sel_x2["scale"], 2)

        sel_x3 = cli.select_model(400, 400, 1000, 1000, "auto")
        self.assertEqual(sel_x3["model_key"], "x3")

        sel_x4 = cli.select_model(300, 300, 1000, 1000, "auto")
        self.assertEqual(sel_x4["model_key"], "x4")

        sel_gt4 = cli.select_model(200, 200, 1000, 1000, "auto")
        self.assertEqual(sel_gt4["model_key"], "x4")
        self.assertIn("exceeds 4x", sel_gt4["oversample_note"])

    def test_select_model_explicit(self) -> None:
        sel = cli.select_model(704, 1248, 1080, 1920, "small-x3")
        self.assertTrue(sel["needs_sr"])
        self.assertEqual(sel["filename"], "FSRCNN-small_x3.pb")
        self.assertEqual(sel["scale"], 3)

        with self.assertRaises(ValueError):
            cli.select_model(704, 1248, 1080, 1920, "x5")


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not installed")
class TestCLIIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="fsrcnn_test_"))
        self.input_mp4 = self.tmp_dir / "input.mp4"
        self.black_mp4 = self.tmp_dir / "black.mp4"

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=176x320:rate=10:duration=1",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(self.input_mp4),
            ],
            check=True,
            capture_output=True,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _run_cli(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "fsrcnn_upscale.py"), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_help_commands(self) -> None:
        for cmd in [["--help"], ["probe", "--help"], ["upscale", "--help"], ["verify", "--help"]]:
            res = self._run_cli(cmd)
            self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_probe_and_dry_run(self) -> None:
        res_probe = self._run_cli(["probe", str(self.input_mp4), "--target", "352x640"])
        self.assertEqual(res_probe.returncode, 0, msg=res_probe.stderr)
        self.assertIn("176x320", res_probe.stdout)
        self.assertIn("auto -> x2", res_probe.stdout)

        out_mp4 = self.tmp_dir / "dry.mp4"
        res_dry = self._run_cli(["upscale", str(self.input_mp4), str(out_mp4), "--target", "352x640", "--dry-run"])
        self.assertEqual(res_dry.returncode, 0, msg=res_dry.stderr)
        self.assertFalse(out_mp4.exists())

    def test_safety_same_path_and_no_overwrite(self) -> None:
        res_same = self._run_cli(["upscale", str(self.input_mp4), str(self.input_mp4)])
        self.assertNotEqual(res_same.returncode, 0)

        res_exists = self._run_cli(["upscale", str(self.input_mp4), str(self.input_mp4.with_name("input.mp4"))])
        self.assertNotEqual(res_exists.returncode, 0)

    def test_verify_rejects_black_video(self) -> None:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:size=176x320:rate=10:duration=0.5",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(self.black_mp4),
            ],
            check=True,
            capture_output=True,
        )
        res = self._run_cli(["verify", str(self.black_mp4), "--target", "176x320"])
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("black", res.stderr.lower())

    def test_lanczos_upscale_and_verify(self) -> None:
        out_mp4 = self.tmp_dir / "out_lanczos.mp4"
        res_up = self._run_cli(
            ["upscale", str(self.input_mp4), str(out_mp4), "--target", "352x640", "--method", "lanczos"]
        )
        self.assertEqual(res_up.returncode, 0, msg=res_up.stderr)

        meta = cli.probe_video(out_mp4)
        self.assertEqual((meta["width"], meta["height"]), (352, 640))
        self.assertEqual(meta["nb_frames"], 10)

        res_ver = self._run_cli(["verify", str(out_mp4), "--target", "352x640"])
        self.assertEqual(res_ver.returncode, 0, msg=res_ver.stderr)

    @unittest.skipIf(HAS_DNN_SUPERRES, "cv2.dnn_superres is available")
    def test_fsrcnn_fails_without_silent_fallback_when_dnn_superres_missing(self) -> None:
        out_mp4 = self.tmp_dir / "out_fail.mp4"
        res = self._run_cli(["upscale", str(self.input_mp4), str(out_mp4), "--target", "352x640"])
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("opencv-contrib-python", res.stderr)
        self.assertFalse(out_mp4.exists())

    @unittest.skipUnless(
        TEST_MODELS_DIR.exists() and HAS_DNN_SUPERRES,
        "Requires .test-models/ and cv2.dnn_superres (opencv-contrib-python)",
    )
    def test_fsrcnn_upscale_and_verify(self) -> None:
        out_mp4 = self.tmp_dir / "out_fsrcnn.mp4"
        res_up = self._run_cli(
            [
                "upscale",
                str(self.input_mp4),
                str(out_mp4),
                "--target",
                "352x640",
                "--model-dir",
                str(TEST_MODELS_DIR),
                "--no-download",
            ]
        )
        self.assertEqual(res_up.returncode, 0, msg=res_up.stderr)

        meta = cli.probe_video(out_mp4)
        self.assertEqual((meta["width"], meta["height"]), (352, 640))
        self.assertEqual(meta["nb_frames"], 10)

        res_ver = self._run_cli(["verify", str(out_mp4), "--target", "352x640"])
        self.assertEqual(res_ver.returncode, 0, msg=res_ver.stderr)


if __name__ == "__main__":
    unittest.main()
