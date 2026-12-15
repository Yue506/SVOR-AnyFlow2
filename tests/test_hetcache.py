import unittest

import torch
from torch import nn

from anyflow_svor.hetcache import inference_cache, protected_tokens


class TestCache(unittest.TestCase):
    def setUp(self):
        self.mask = torch.zeros(1, 1, 1, 16, 160)
        self.mask[..., 0, 0] = 1
        self.model = nn.Module()
        self.model.blocks = nn.ModuleList([nn.Module() for _ in range(2)])
        for block in self.model.blocks:
            block.ffn = nn.Identity()
        self.model.eval()

    def test_grid(self):
        mask = torch.zeros(1, 1, 13, 48, 48)
        mask[0, 0, 5, 17, 17] = 1
        roi = protected_tokens(mask, 1).reshape(4, 3, 3)
        self.assertFalse(roi[0].any())
        self.assertTrue(roi[1:].all())

    @torch.no_grad()
    def test_cfg_mask_drift_and_refresh(self):
        x = torch.ones(2, 10, 64)
        x[1] *= 2
        with inference_cache(self.model, self.mask, 5, 0.1, 2) as report:
            for i in range(5):
                current = x + i * 0.01
                current[1, 5] += i
                for block in self.model.blocks:
                    y = block.ffn(current)
                    expected = current.clone()
                    if i in (1, 3):
                        expected[:, 2:5] = x[:, 2:5] + (i-1)*0.01
                        expected[:, 6:] = x[:, 6:] + (i-1)*0.01
                    torch.testing.assert_close(y, expected)
        self.assertEqual([e["tokens"] for e in report["hetcache"]["events"]], [10,3,10,3,10])

    def test_bypass_and_restore(self):
        original = self.model.blocks[0].ffn
        for steps, mask, threshold in [(2,self.mask,.1), (4,self.mask,None),
                                       (4,torch.ones_like(self.mask),.1),
                                       (4,torch.zeros_like(self.mask),.1)]:
            with inference_cache(self.model, mask, steps, threshold, 2):
                self.assertIs(original, self.model.blocks[0].ffn)
        with self.assertRaisesRegex(ValueError, "unpadded"), torch.no_grad():
            with inference_cache(self.model, self.mask, 4, .1, 2):
                self.model.blocks[0].ffn(torch.ones(1, 6, 32))
        self.assertIs(original, self.model.blocks[0].ffn)
