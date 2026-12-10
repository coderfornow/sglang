"""``import sglang`` must work on s390x, which has no Triton build.

Each case runs in a fresh interpreter, because the stub edits ``sys.meta_path``
and ``sys.modules``. The host is made to look like s390x only while ``sglang``
is imported, which is when the platform stubs are installed.
"""

import subprocess
import sys
import textwrap
import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

_HIDE_TRITON = """
import importlib.util

_find_spec = importlib.util.find_spec


def _find_spec_without_triton(name, *args, **kwargs):
    if name == "triton" or name.startswith("triton."):
        return None
    return _find_spec(name, *args, **kwargs)


importlib.util.find_spec = _find_spec_without_triton
"""

_IMPORT_SGLANG_AS_S390X = """
import platform

_machine = platform.machine
platform.machine = lambda: "s390x"
import sglang

platform.machine = _machine
"""

_CHECK_STUB = """
import sys

import torch
import triton
import triton.language as tl
from torch.utils._triton import has_triton
from triton.runtime.jit import JITFunction

from sglang import _platform_stubs

assert isinstance(sys.modules["triton"], _platform_stubs._MockModule)
assert triton.cdiv(7, 2) == 4
assert tl.constexpr(3).value == 3
assert isinstance(JITFunction, type)
# Torch must not see a usable Triton, so no Triton kernel is dispatched.
assert not has_triton()
# Inductor imports Triton's heuristics module even when it compiles to C++.
from torch._inductor.runtime.triton_heuristics import _KernelType
# The MPS half, which also patches Tensor.copy_, is Apple-only.
assert torch.mps.__dict__.get("Stream") is not _platform_stubs.Stream

import sglang.srt.utils.triton_utils
"""

_CHECK_REAL_TRITON = """
import sys

import triton

from sglang._platform_stubs import _MockModule, _TritonFinder

assert not isinstance(sys.modules["triton"], _MockModule)
assert not any(isinstance(f, _TritonFinder) for f in sys.meta_path)
"""


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
    )


def _has_real_triton() -> bool:
    # Checked in a clean interpreter: this process may already hold the stub.
    probe = "import importlib.util, sys; sys.exit(importlib.util.find_spec('triton') is None)"
    return _run(probe).returncode == 0


class TestS390xTritonStub(CustomTestCase):
    def test_stub_installed_without_triton(self):
        proc = _run(_HIDE_TRITON + _IMPORT_SGLANG_AS_S390X + _CHECK_STUB)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])

    def test_real_triton_kept(self):
        if not _has_real_triton():
            self.skipTest("needs a real Triton install")
        proc = _run(_IMPORT_SGLANG_AS_S390X + _CHECK_REAL_TRITON)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()
