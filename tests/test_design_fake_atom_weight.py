"""`MSELoss.fake_atom_weight` -- the codebook's parked-slot reweighting.

The knob must shift emphasis BETWEEN atoms without changing how large the
MSE term is overall. BoltzGen gets that for free because its normaliser
contains the same factor (`diffusion.py:812-826`); Mol-1 implements AF3
Formula 2-4, whose normaliser is the atom count, so the cancellation is
applied to the multiplier instead. These tests pin both halves: the no-op at
1.0, and the scale-invariance that makes a Mol-1 `w` mean what BoltzGen's
`w` means.
"""

import unittest

import torch

from mol.model.loss import MSELoss


def _inputs(n_atom=12, n_sample=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    true = torch.randn(n_atom, 3, generator=g)
    pred = true[None].repeat(n_sample, 1, 1) + torch.randn(
        n_sample, n_atom, 3, generator=g) * 0.1
    ones = torch.ones(n_atom)
    zeros = torch.zeros(n_atom)
    return dict(pred_coordinate=pred, true_coordinate=true,
                coordinate_mask=ones, is_dna=zeros, is_rna=zeros,
                is_ligand=zeros)


def _fake_mask(n_atom=12, n_fake=5):
    m = torch.zeros(n_atom)
    m[-n_fake:] = 1.0
    return m


class TestFakeAtomWeight(unittest.TestCase):
    def test_weight_one_is_a_bit_exact_no_op(self):
        """The default must not perturb a single bit, or every non-codebook
        run silently changes the day this lands."""
        kw = _inputs()
        loss = MSELoss(fake_atom_weight=1.0)
        self.assertEqual(float(loss(**kw)),
                         float(loss(**kw, fake_atom_mask=_fake_mask())))

    def test_a_missing_mask_is_treated_as_all_real(self):
        kw = _inputs()
        self.assertEqual(float(MSELoss(fake_atom_weight=4.0)(**kw)),
                         float(MSELoss(fake_atom_weight=1.0)(**kw)))

    def test_an_all_fake_mask_is_a_no_op_at_any_weight(self):
        """THE invariant, and it is exact.

        If every counted atom is fake the multiplier is the constant `w`,
        so renormalising to mean 1 returns it to 1 and the loss must equal
        the `w=1` loss for ANY weight and ANY error pattern. Without the
        renormalisation the loss scales linearly with `w` -- which is what
        silently inflated MSE against smooth_lddt, distogram and bond on
        xid 403/404, making a Mol-1 `w` mean something different from
        BoltzGen's `w`.

        Stated this way rather than as "uniform error leaves the loss
        unchanged": a uniform error is a pure TRANSLATION, which
        `weighted_rigid_align` removes outright, so that version of the
        test passes against a broken implementation.
        """
        kw = _inputs()
        all_fake = torch.ones(kw["true_coordinate"].shape[0])
        base = float(MSELoss(fake_atom_weight=1.0)(
            **kw, fake_atom_mask=all_fake))
        self.assertGreater(base, 0.0, "fixture must have real error in it")
        for w in (2.0, 4.0, 10.0, 0.25):
            self.assertAlmostEqual(
                float(MSELoss(fake_atom_weight=w)(**kw,
                                                  fake_atom_mask=all_fake)),
                base, places=5,
                msg=f"w={w} changed the magnitude with an all-fake mask")

    def test_the_knob_still_shifts_emphasis_onto_the_fakes(self):
        """Scale-invariance must not mean inertness: with the error
        concentrated on the parked slots, raising `w` must raise the loss."""
        n_atom, n_fake = 12, 5
        true = torch.zeros(n_atom, 3)
        pred = torch.zeros(1, n_atom, 3)
        pred[0, -n_fake:] = 0.5                     # error only on the fakes
        ones, zeros = torch.ones(n_atom), torch.zeros(n_atom)
        kw = dict(pred_coordinate=pred, true_coordinate=true,
                  coordinate_mask=ones, is_dna=zeros, is_rna=zeros,
                  is_ligand=zeros, fake_atom_mask=_fake_mask(n_atom, n_fake))
        losses = [float(MSELoss(fake_atom_weight=w)(**kw))
                  for w in (1.0, 2.0, 4.0)]
        self.assertLess(losses[0], losses[1])
        self.assertLess(losses[1], losses[2])

    def test_and_away_from_the_real_atoms(self):
        """The other side of the same trade: error on the REAL atoms must
        matter LESS as `w` rises. A knob that raised both would just be a
        learning-rate change on the diffusion term.

        The fixture has to fight `weighted_rigid_align`, which re-centres
        before the error is measured: displacing a group of size k out of n
        leaves that group a residual of (1 - k/n)*d and the OTHER group
        (k/n)*d, so the SMALLER group always ends up carrying more error.
        Hence n_fake=8 of 12 and the displacement on the fakes -- that is
        what puts the larger residual on the four real atoms.
        """
        n_atom, n_fake = 12, 8
        true = torch.zeros(n_atom, 3)
        pred = torch.zeros(1, n_atom, 3)
        pred[0, -n_fake:] = 0.5
        ones, zeros = torch.ones(n_atom), torch.zeros(n_atom)
        mask = _fake_mask(n_atom, n_fake)
        kw = dict(pred_coordinate=pred, true_coordinate=true,
                  coordinate_mask=ones, is_dna=zeros, is_rna=zeros,
                  is_ligand=zeros, fake_atom_mask=mask)

        # Assert the fixture really does what the docstring claims, so a
        # change in the aligner cannot quietly invert this test.
        loss = MSELoss(fake_atom_weight=1.0)
        aligned, _ = loss.weighted_rigid_align(
            pred_coordinate=pred, true_coordinate=true, coordinate_mask=ones,
            is_dna=zeros, is_rna=zeros, is_ligand=zeros)
        se = ((pred - aligned) ** 2).sum(-1)[0]
        self.assertGreater(float(se[mask == 0].mean()),
                           float(se[mask == 1].mean()),
                           "fixture broken: real atoms must carry more error")

        losses = [float(MSELoss(fake_atom_weight=w)(**kw))
                  for w in (1.0, 2.0, 4.0)]
        self.assertGreater(losses[0], losses[1])
        self.assertGreater(losses[1], losses[2])


if __name__ == "__main__":
    unittest.main()
