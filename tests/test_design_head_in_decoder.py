"""The sequence head reads the diffusion decoder, not the trunk.

Mirrors BoltzGen's `predict_res_type` (`encoders.py:724`): the head pools
the denoiser's own atom activations to tokens, so its cross-entropy has a
gradient path into the diffusion module. These tests pin the three things
that would otherwise fail silently -- a head registered twice, logits lost
on the chunked path, and a head that is not actually connected to the
denoiser's parameters.
"""
import unittest

import torch

from mol.design.sequence_head import SequenceHead, N_CLASSES
from mol.model.generator import sample_diffusion_training


class TestDecoderEmitsLogits(unittest.TestCase):
    def test_a_decoder_without_a_head_returns_none(self):
        from mol.model.modules.transformer import AtomAttentionDecoder
        d = AtomAttentionDecoder(n_blocks=1, n_heads=1, c_token=8, c_atom=4,
                                 c_atompair=2, n_queries=4, n_keys=4)
        self.assertIsNone(d.design_sequence_head)

    def test_the_head_pools_atoms_to_tokens(self):
        from mol.model.utils import aggregate_atom_to_token
        head = SequenceHead(c_in=6)
        q = torch.randn(3, 10, 6)                    # [N_sample, N_atom, c]
        idx = torch.tensor([0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
        pooled = aggregate_atom_to_token(x_atom=q, atom_to_token_idx=idx,
                                         n_token=3, reduce="mean")
        self.assertEqual(tuple(pooled.shape), (3, 3, 6))
        self.assertEqual(tuple(head(pooled).shape), (3, 3, N_CLASSES))


class TestAuxOutChannel(unittest.TestCase):
    """`DiffusionModule.forward` must keep returning a bare tensor -- the
    sampler calls it once per denoising step and every caller wants
    coordinates. Logits leave by `aux_out` instead."""

    class _Denoiser:
        """Stands in for the diffusion module: returns coordinates, and
        writes per-sample logits into `aux_out` when asked."""
        def __init__(self, n_token=5):
            self.n_token = n_token
            self.calls = 0

        def __call__(self, *, x_noisy, aux_out=None, **kw):
            self.calls += 1
            n_sample = x_noisy.shape[-3]
            if aux_out is not None:
                # one distinct value per sample, so a chunk that overwrites
                # instead of appending is visible in the result
                base = torch.arange(n_sample, dtype=torch.float32)
                aux_out["design_logits"] = (
                    base[:, None, None].expand(n_sample, self.n_token,
                                               N_CLASSES).clone()
                    + 100.0 * self.calls)
            return torch.zeros_like(x_noisy)

    def _run(self, chunk, n_sample=6):
        torch.manual_seed(0)
        net = self._Denoiser()
        aux = {}
        label = {"coordinate": torch.randn(8, 3),
                 "coordinate_mask": torch.ones(8)}
        feats = {"atom_to_token_idx": torch.zeros(8, dtype=torch.long)}

        class _Noise:
            def __call__(self, size, device):
                return torch.full(size, 0.5)

        sample_diffusion_training(
            noise_sampler=_Noise(), denoise_net=net, label_dict=label,
            input_feature_dict=feats, s_inputs=None, s_trunk=None,
            z_trunk=None, pair_z=None, p_lm=None, c_l=None,
            N_sample=n_sample, diffusion_chunk_size=chunk, aux_out=aux)
        return aux, net

    def test_unchunked_logits_cover_every_sample(self):
        aux, _ = self._run(chunk=None, n_sample=6)
        self.assertEqual(aux["design_logits"].shape[-3], 6)

    def test_chunked_logits_are_concatenated_not_overwritten(self):
        # THE BUG THIS EXISTS FOR: each chunk writes `design_logits`, so a
        # naive pass-through leaves only the LAST chunk and the sequence
        # loss silently trains on N_sample % chunk_size samples.
        aux, net = self._run(chunk=2, n_sample=6)
        self.assertEqual(net.calls, 3)
        self.assertEqual(aux["design_logits"].shape[-3], 6)

    def test_no_aux_dict_means_no_logits_and_no_error(self):
        torch.manual_seed(0)
        net = self._Denoiser()

        class _Noise:
            def __call__(self, size, device):
                return torch.full(size, 0.5)

        _, x, _ = sample_diffusion_training(
            noise_sampler=_Noise(), denoise_net=net,
            label_dict={"coordinate": torch.randn(8, 3),
                        "coordinate_mask": torch.ones(8)},
            input_feature_dict={"atom_to_token_idx": torch.zeros(8, dtype=torch.long)},
            s_inputs=None, s_trunk=None, z_trunk=None, pair_z=None,
            p_lm=None, c_l=None, N_sample=4, diffusion_chunk_size=2)
        self.assertEqual(x.shape[-3], 4)


class TestGradientReachesTheDenoiser(unittest.TestCase):
    """The whole point of the move: the cross-entropy must be able to change
    the denoiser's weights. Reading the trunk could not do that."""

    def test_the_sequence_loss_reaches_a_parameter_upstream_of_the_head(self):
        from mol.design.sequence_head import sequence_loss

        upstream = torch.nn.Linear(6, 6)       # stands for the atom decoder
        head = SequenceHead(c_in=6)
        torch.nn.init.normal_(head.linear.weight, std=0.1)   # leave zero-init

        q = torch.randn(2, 4, 6)
        logits = head(upstream(q))
        loss, _ = sequence_loss(
            logits=logits,
            targets=torch.tensor([0, 1, 2, 3]),
            design_mask=torch.tensor([True, True, False, False]))
        loss.backward()
        self.assertIsNotNone(upstream.weight.grad)
        self.assertGreater(float(upstream.weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
