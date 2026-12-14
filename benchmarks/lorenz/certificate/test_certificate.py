"""Integration and rejection tests. Run in a scratch directory with built binaries."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


# Recorded using the independent CHomP relative-map adapter over F5 on
# exactly these node0.u64 files. All three indices were (x-1, 0, 0, 0).
REFERENCES = {
    10: ("d7ee388b901c8d4314086f31a587ca86c8c485bd4570a8e3ea35f1187cb6b428",
         32371130, [1, 0, 0, 0]),
    20: ("cadfc49f885920aff96f1a63fefac55026c64ce1c811008b4b24ce7373033f77",
         20114338, [1, 0, 14, 0]),
    50: ("ea7862542ce6dd62a11fce07b92ca1f077fad6736161e4473f9034e1639f3c77",
         14386692, [1, 34, 40, 0]),
}


class CertificateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if __name__ != "__main__" and not all(Path(p).is_file() for p in ("sweep", "certificate")):
            raise unittest.SkipTest("Build the standalone Lorenz benchmark binaries first")
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.root = Path(work.name)
        for ms in REFERENCES:
            subprocess.run([Path("sweep").resolve(), "18", str(ms), "27"],
                           cwd=cls.root, stdout=subprocess.DEVNULL, check=True)

    def source(self, ms, depth):
        return self.root / "runs" / f"t{ms}d{depth}" / "node0.u64"

    def invoke(self, ms, depth, cells, *args, error=None):
        result = subprocess.run(["./certificate", str(ms), str(depth), cells, *args],
                                capture_output=True, text=True)
        if error is not None:
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_chomp_reference_and_replay(self):
        for ms, (digest, edges, betti) in REFERENCES.items():
            with self.subTest(ms=ms):
                cells = self.source(ms, 27)
                self.assertEqual(hashlib.sha256(cells.read_bytes()).hexdigest(), digest)
                witness = self.root / f"extra{ms}.u64"
                generated = self.invoke(ms, 27, cells, "--write", witness)
                checked = self.invoke(ms, 27, cells, "--verify", witness)
                self.assertEqual(checked["index"], ["x-1", "0", "0", "0"])
                self.assertEqual(checked["edges"], edges)
                self.assertEqual(checked["betti"], betti)
                self.assertEqual(checked["extra"] * 8, witness.stat().st_size)
                self.assertEqual(checked["return_bound"] > 0, bool(betti[1] or betti[2]))
                for key in ("extra", "outside_checked", "return_bound", "index", "cells"):
                    self.assertEqual(checked[key], generated[key])

    def test_refusals(self):
        cells = self.source(50, 27)
        self.invoke(50, 26, cells, error="depth")
        self.invoke(10, 18, self.source(10, 18), error="boundary")
        bad = self.root / "bad.u64"
        bad.write_bytes(b"")
        self.invoke(50, 27, cells, "--verify", bad, error="acyclic")
        with cells.open("rb") as f:
            first = f.read(8)
        bad.write_bytes(first)
        self.invoke(50, 27, cells, "--verify", bad, error="overlaps")
        self.invoke(50, 27, bad, error="not closed")
        bad.write_bytes(first * 2)
        self.invoke(50, 27, bad, error="order")
        bad.write_bytes(first[:7])
        self.invoke(50, 27, bad, error="partial")

    def test_acyclic_enlargement_can_fail_dynamics(self):
        # This second recurrent cell touches the large sink at tau=.01.
        # Joining the two gives acyclic homology but permits a self-loop.
        extra = self.root / "cycle.u64"
        extra.write_bytes((45970206).to_bytes(8, "little"))
        self.invoke(10, 27, self.source(10, 27), "--verify", extra, error="cycle outside S")


if __name__ == "__main__":
    unittest.main()
