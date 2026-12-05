import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import test_setup_qwen4
from serve.qwen4_kind import strata_engine_args


class UltraResidentKV(unittest.TestCase):
    def test_ultra_launcher_requests_512k_and_resident_kv(self):
        launcher = Path(__file__).resolve().parents[2] / "reconfigure-Qwen4-35B-A3B-Ultra.sh"
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / launcher.name
            shutil.copyfile(launcher, target)
            setup = target.with_name("setup.sh")
            setup.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
            setup.chmod(0o755)
            args = subprocess.check_output(["bash", str(target), "--no-start"], text=True).splitlines()

        self.assertEqual(args[args.index("--model") + 1], "Ultra")
        self.assertEqual(args[args.index("--context") + 1], "524288")
        self.assertEqual(args[args.index("--kv") + 1], "int8")
        self.assertEqual(args[args.index("--kv-streaming") + 1], "off")
        self.assertEqual(args[-1], "--no-start")

    def test_cuda_standalone_engine_preallocates_kv_when_streaming_is_off(self):
        installer = test_setup_qwen4.Install()
        for streaming in ("auto", "off"):
            with self.subTest(streaming=streaming):
                _, written, _, _, _ = installer.run_install(
                    model="Ultra", vram_gb=96, context=524288, kv_streaming=streaming
                )
                args = strata_engine_args(written["cfg"], announce=False)
                self.assertEqual(args[args.index("--max-ctx") + 1], "524288")
                if streaming == "off":
                    self.assertEqual(args[args.index("--elastic") + 1], "off")
                else:
                    self.assertNotIn("--elastic", args)
