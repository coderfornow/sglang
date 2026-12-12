"""A model config that asks for an fp32 LM head must keep the CPU LM head unpacked.

The packed CPU GEMM rounds its output to bf16, so a packed head silently loses fp32 logits.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers import vocab_parallel_embedding as vpe
from sglang.srt.layers.amx_utils import PackWeightMethod
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.test.test_utils import CustomTestCase

_NO_FP32_FLAG = SimpleNamespace(features=SimpleNamespace(enable_fp32_lm_head=False))


def _packed_lm_head_model() -> torch.nn.Module:
    with (
        patch.object(vpe, "_is_cpu", True),
        patch.object(vpe, "_is_cpu_amx_available", True),
        patch.object(vpe, "get_exec", return_value=_NO_FP32_FLAG),
    ):
        lm_head = vpe.ParallelLMHead(
            256, 128, params_dtype=torch.bfloat16, enable_tp=False
        )
    model = torch.nn.Module()
    model.lm_head = lm_head
    return model


class TestLmHeadFp32CpuPack(CustomTestCase):
    def test_fp32_config_keeps_the_head_unpacked(self):
        model = _packed_lm_head_model()
        self.assertIsInstance(model.lm_head.quant_method, PackWeightMethod)
        vpe.keep_lm_heads_unpacked_for_fp32(
            model, SimpleNamespace(enable_lm_head_fp32=True)
        )
        self.assertIsInstance(model.lm_head.quant_method, UnquantizedEmbeddingMethod)

    def test_fp32_text_config_of_a_wrapper_keeps_the_head_unpacked(self):
        # Multimodal wrappers carry the flag only on their text config.
        model = _packed_lm_head_model()
        text_config = SimpleNamespace(enable_lm_head_fp32=True)
        vpe.keep_lm_heads_unpacked_for_fp32(
            model, SimpleNamespace(get_text_config=lambda: text_config)
        )
        self.assertIsInstance(model.lm_head.quant_method, UnquantizedEmbeddingMethod)

    def test_other_configs_keep_the_packed_head(self):
        model = _packed_lm_head_model()
        vpe.keep_lm_heads_unpacked_for_fp32(model, SimpleNamespace())
        self.assertIsInstance(model.lm_head.quant_method, PackWeightMethod)


if __name__ == "__main__":
    unittest.main(verbosity=3)
