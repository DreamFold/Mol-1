"""Invariant geometry features for the coordinate-reading sequence head.

The property that matters is invariance. The head's answer -- which amino
acid belongs here -- cannot depend on where the complex sits in space, and
diffusion emits a structure in an arbitrary pose. A feature set that moved
with the pose would be feeding the head noise, and nothing downstream would
say so: the loss would still fall, just more slowly and to a worse place.
"""

import math
import unittest

import torch

from mol.design import geometry as g


def random_rotation(seed=0):
    torch.manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    return q * torch.sign(torch.det(q))


def random_residues(n=12, seed=0, slots=5):
    torch.manual_seed(seed)
    return torch.randn(n, slots, 3) * 5.0


class TestInvariance(unittest.TestCase):
    def test_rotation_and_translation(self):
        x = random_residues()
        a = g.token_geometry_features(x)
        moved = x @ random_rotation().T + torch.tensor([13.0, -7.0, 2.5])
        b = g.token_geometry_features(moved)
        self.assertLess(float((a - b).abs().max()), 1e-5)

    def test_many_random_poses(self):
        x = random_residues(seed=1)
        ref = g.token_geometry_features(x)
        for s in range(5):
            moved = x @ random_rotation(s).T + torch.randn(3) * 20
            self.assertLess(
                float((ref - g.token_geometry_features(moved)).abs().max()),
                1e-5, f"pose {s}")

    def test_NOT_invariant_to_a_real_conformational_change(self):
        # The complement: invariance must not be so strong that the features
        # are blind to geometry that actually differs.
        x = random_residues(seed=2)
        y = x.clone()
        y[3] += 6.0                      # move one residue
        a = g.token_geometry_features(x)
        b = g.token_geometry_features(y)
        self.assertGreater(float((a - b).abs().max()), 0.01)

    def test_mirror_image_is_distinguished(self):
        # Chirality matters in proteins; a feature set blind to reflection
        # would call a D-amino-acid environment identical to an L one.
        x = random_residues(seed=3)
        a = g.token_geometry_features(x)
        b = g.token_geometry_features(x * torch.tensor([1.0, 1.0, -1.0]))
        self.assertGreater(float((a - b).abs().max()), 0.01)


class TestFrames(unittest.TestCase):
    def test_frame_is_orthonormal(self):
        x = random_residues(seed=4)
        f = g.backbone_frames(x[:, 0], x[:, 1], x[:, 2])
        eye = torch.eye(3).expand_as(f)
        self.assertLess(float((f @ f.transpose(-1, -2) - eye).abs().max()), 1e-5)

    def test_virtual_cb_has_physical_geometry(self):
        # Reconstructed CB must land where a real one does: ~1.52 A from CA
        # at ~110 deg from N-CA. Measured on real residues: 1.539 +- 0.080 A
        # and 110.3 +- 3.3 deg.
        from mol.data.constants import RES_ATOMS_DICT  # noqa: F401
        torch.manual_seed(5)
        n = torch.tensor([[0.0, 0.0, 0.0]])
        ca = torch.tensor([[1.458, 0.0, 0.0]])
        c = torch.tensor([[2.009, 1.420, 0.0]])
        cb = g.virtual_cb(n, ca, c)
        d = float((cb - ca).norm())
        u = (n - ca) / (n - ca).norm()
        v = (cb - ca) / (cb - ca).norm()
        angle = math.degrees(math.acos(float((u * v).sum())))
        self.assertAlmostEqual(d, 1.52, delta=0.15)
        self.assertAlmostEqual(angle, 110.3, delta=6.0)


class TestShapeAndEdges(unittest.TestCase):
    def test_width_matches_feature_dim(self):
        for k in (4, 8, 16):
            f = g.token_geometry_features(random_residues(20), k=k)
            self.assertEqual(f.shape[-1], g.feature_dim(k))

    def test_batch_and_sample_axes_are_preserved(self):
        x = torch.randn(2, 3, 11, 5, 3)
        f = g.token_geometry_features(x)
        self.assertEqual(tuple(f.shape), (2, 3, 11, g.feature_dim()))

    def test_fewer_residues_than_k_still_gives_full_width(self):
        # Otherwise the head's input width would depend on the crop.
        f = g.token_geometry_features(random_residues(3), k=16)
        self.assertEqual(f.shape[-1], g.feature_dim(16))

    def test_features_are_finite(self):
        # Coincident atoms are a real possibility in a half-denoised
        # structure, and a NaN here would poison the whole loss.
        x = torch.zeros(6, 5, 3)
        self.assertTrue(torch.isfinite(g.token_geometry_features(x)).all())

    def test_burial_rises_with_density(self):
        torch.manual_seed(6)
        sparse = torch.randn(30, 5, 3) * 30
        dense = torch.randn(30, 5, 3) * 3
        bi = 4 * g.DEFAULT_K                       # first burial column
        self.assertLess(float(g.token_geometry_features(sparse)[:, bi].mean()),
                        float(g.token_geometry_features(dense)[:, bi].mean()))


class TestFromAtoms(unittest.TestCase):
    def _flat(self, n_tok=6, n_slot=5, seed=7):
        torch.manual_seed(seed)
        coord = torch.randn(1, n_tok * n_slot, 3) * 4
        tok = torch.arange(n_tok).repeat_interleave(n_slot)
        slot = torch.arange(n_slot).repeat(n_tok)
        return coord, tok, slot, n_tok

    def test_gather_matches_the_direct_call(self):
        coord, tok, slot, n = self._flat()
        a = g.features_from_atoms(coord, tok, slot, n)
        b = g.token_geometry_features(coord.reshape(1, n, 5, 3))
        self.assertLess(float((a - b).abs().max()), 1e-5)

    def test_invariant_through_the_gather_too(self):
        coord, tok, slot, n = self._flat()
        a = g.features_from_atoms(coord, tok, slot, n)
        b = g.features_from_atoms(coord @ random_rotation().T + 9.0,
                                  tok, slot, n)
        self.assertLess(float((a - b).abs().max()), 1e-5)

    def test_tokens_with_more_than_five_atoms_cost_nothing_extra(self):
        # A 14-atom framework residue must gather the same 5 slots.
        torch.manual_seed(8)
        n_tok = 4
        coord = torch.randn(1, n_tok * 14, 3) * 4
        tok = torch.arange(n_tok).repeat_interleave(14)
        slot = torch.arange(14).repeat(n_tok)
        f = g.features_from_atoms(coord, tok, slot, n_tok)
        self.assertEqual(tuple(f.shape), (1, n_tok, g.feature_dim()))

    def test_missing_cb_falls_back_to_virtual(self):
        # GLY has no CB; the features must still be finite and full width.
        torch.manual_seed(9)
        n_tok = 5
        keep = [0, 1, 2, 3]                       # N CA C O, no CB
        coord = torch.randn(1, n_tok * len(keep), 3) * 4
        tok = torch.arange(n_tok).repeat_interleave(len(keep))
        slot = torch.tensor(keep).repeat(n_tok)
        f = g.features_from_atoms(coord, tok, slot, n_tok)
        self.assertTrue(torch.isfinite(f).all())
        self.assertEqual(f.shape[-1], g.feature_dim())


if __name__ == "__main__":
    unittest.main()
