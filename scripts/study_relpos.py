"""What the relative position encoder tells the model about a designed loop.

BoltzGen runs Algorithm 3 on `feature_res_idx` / `feature_asym_id`, which are
SEPARATE token fields from `res_idx` / `asym_id`. `resect_and_reindex`
(data/select/protein.py:622) rewrites them: it splits the token array at chain
breaks AND at design-mask breaks, gives each resulting segment its own
`feature_asym_id`, and renumbers each from 0. Because `b_same_chain` is
computed from that field, every pair spanning a designed region collapses to
the "different chain" sentinel -- the sequence separation across the design is
deliberately HIDDEN.

Only `select_motif_binder` and `select_scaffold_binder` call it.
`select_antibody_loops` does NOT, so BoltzGen's own antibody mode keeps native
numbering -- exactly what Mol-1 does today.

This measures what that choice is worth on real Mol-1 design samples.
"""
import argparse, sys
import numpy as np

R_MAX = 32
SENTINEL = 2 * R_MAX + 1


def buckets(residue_index, asym_id, r_max=R_MAX):
    """Algorithm 3's `d_residue` bucket matrix, the clip and sentinel included."""
    same_chain = asym_id[:, None] == asym_id[None, :]
    d = np.clip(residue_index[:, None] - residue_index[None, :] + r_max,
                0, 2 * r_max)
    return np.where(same_chain, d, 2 * r_max + 1)


def reindex(asym_id, design_mask):
    """BoltzGen's `resect_and_reindex`, without its random resection.

    The resection drops 1-5 residues around each boundary; it is omitted so
    the comparison isolates the RENUMBERING rather than confounding it with a
    different token set.
    """
    a = asym_id.astype(int)
    d = design_mask.astype(int)
    change = np.ones(len(a), dtype=bool)
    change[1:] = (a[1:] != a[:-1]) | (d[1:] != d[:-1])
    seg = np.cumsum(change) - 1
    new_res = np.zeros(len(a), dtype=int)
    for s in np.unique(seg):
        m = seg == s
        new_res[m] = np.arange(m.sum())
    return new_res, seg


def loop_spans(design_mask):
    """Contiguous runs of designed tokens."""
    d = design_mask.astype(int)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], d, [0]))))
    return list(zip(edges[::2], edges[1::2]))


def analyse(feat, design_mask):
    res = feat["residue_index"]
    asym = feat["asym_id"]
    n = len(res)
    out = {"n_token": n, "n_design": int(design_mask.sum())}

    b_nat = buckets(res, asym)
    new_res, seg = reindex(asym, design_mask)
    b_new = buckets(new_res, seg)

    off = ~np.eye(n, dtype=bool)
    out["pairs"] = int(off.sum())
    out["changed"] = float((b_nat != b_new)[off].mean())
    out["sentinel_native"] = float((b_nat == SENTINEL)[off].mean())
    out["sentinel_reindexed"] = float((b_new == SENTINEL)[off].mean())

    # Information destroyed among pairs where NEITHER token is designed --
    # i.e. framework/antigen context the model legitimately knows.
    keep = ~design_mask
    ctx = np.outer(keep, keep) & off
    was_informative = (b_nat != SENTINEL) & (b_nat != 0) & (b_nat != 2 * R_MAX)
    out["ctx_pairs"] = int(ctx.sum())
    ctx_info = ctx & was_informative
    out["ctx_informative"] = int(ctx_info.sum())
    out["ctx_lost"] = float((ctx_info & (b_new == SENTINEL)).sum()
                            / max(ctx.sum(), 1))
    # The honest denominator: of the context pairs that CARRIED information,
    # what share is destroyed. Most context pairs are cross-chain and already
    # sentinel, so a share of all pairs understates the cost.
    out["ctx_lost_of_informative"] = float(
        (ctx_info & (b_new == SENTINEL)).sum() / max(ctx_info.sum(), 1))

    # What a DESIGNED token knows about the framework it must graft onto.
    des = np.outer(design_mask, keep) & off
    des_info = des & was_informative
    out["des_ctx_informative"] = int(des_info.sum())
    out["des_ctx_lost_of_informative"] = float(
        (des_info & (b_new == SENTINEL)).sum() / max(des_info.sum(), 1))

    # THE DECISIVE ONE: can the loop length be read off the pair features?
    # The two flanking non-designed anchors differ by exactly len+1 when they
    # are in the same chain and inside the clip range.
    readable_nat = readable_new = n_loops = 0
    exact = []
    for s, e in loop_spans(design_mask):
        if s == 0 or e >= n:
            continue
        i, j = s - 1, e
        if asym[i] != asym[j]:
            continue
        n_loops += 1
        gap = abs(int(res[j]) - int(res[i]))
        # "Readable" must mean the bucket IDENTIFIES the length, not merely
        # that it is not the sentinel. The anchors flank the loop, so a
        # faithful numbering gives exactly len+1.
        exact.append((gap, e - s))
        if gap == (e - s) + 1 and gap <= R_MAX and b_nat[j, i] != SENTINEL:
            readable_nat += 1
        if b_new[j, i] != SENTINEL:
            readable_new += 1
    out["n_loops"] = n_loops
    out["len_readable_native"] = readable_nat
    out["anchor_exact"] = sum(1 for g, L in exact if g == L + 1)
    out["anchor_checked"] = len(exact)
    out["anchor_odd"] = [(g, L) for g, L in exact if g != L + 1]
    out["len_readable_reindexed"] = readable_new
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", default="config/train/generator.yaml")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("-n", "--num-samples", type=int, default=60)
    p.add_argument("--dataset", default="")
    p.add_argument("--dataset-dir", default="")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    sys.path.insert(0, "/mnt/user_storage/Projects/Mol-1")
    from mol.design.audit import apply_spec_env, resolve_config
    apply_spec_env(a.spec, a.set)
    configs = resolve_config(a.spec, a.set)
    name = a.dataset or list(configs.data.train_sets)[0]

    import os
    from mol.data.pipeline.dataloader import IterDataLoader, WeightedSampler
    from mol.data.pipeline.dataset import BaseSingleDataset
    from mol.utils.torch_utils import collate_fn_first

    declared = name in configs.data
    reference = configs.data[name if declared else list(configs.data.train_sets)[0]]
    if a.dataset_dir:
        root = os.path.abspath(a.dataset_dir)
        paths = dict(mmcif_dir=root,
                     bioassembly_dict_dir=os.path.join(root, "bioassembly"),
                     indices_fpath=os.path.join(root, "indices.csv"))
    else:
        paths = dict(mmcif_dir=reference.base_info.mmcif_dir,
                     bioassembly_dict_dir=reference.base_info.bioassembly_dict_dir,
                     indices_fpath=reference.base_info.indices_fpath)
    design = dict(configs.data.design.to_dict()); design["enable"] = True
    ds = BaseSingleDataset(**paths,
                           cropping_configs=reference.cropping_configs.to_dict(),
                           name=name, design=design, seed=a.seed, pdb_list=[],
                           random_sample_if_failed=False)
    sampler = WeightedSampler(weights=[1.0] * len(ds.indices_list),
                              num_samples=a.num_samples, replacement=True, seed=a.seed)
    sampler.set_epoch(0)
    loader = IterDataLoader(dataset=ds, batch_size=1, sampler=sampler,
                            num_workers=0, collate_fn=collate_fn_first)
    loader.counter = 0

    rows = []
    for batch in loader:
        f = batch["input_feature_dict"]
        dm = f.get("design_mask")
        if dm is None:
            continue
        dm = np.asarray(dm.squeeze().cpu()).astype(bool)
        if dm.sum() == 0:
            continue                      # full_fold / loop_fold: nothing designed
        feat = {k: np.asarray(f[k].squeeze().cpu()).astype(int)
                for k in ("residue_index", "asym_id")}
        rows.append(analyse(feat, dm))

    if not rows:
        print("no design samples drawn"); return
    import pandas as pd
    df = pd.DataFrame(rows)
    print(f"\n{len(df)} samples with >=1 designed token "
          f"(of {a.num_samples} drawn), dataset={name}\n")
    print(f"  median tokens {df.n_token.median():.0f}, "
          f"median designed {df.n_design.median():.0f}\n")
    print("Pair-map effect of BoltzGen's resect_and_reindex:")
    print(f"  pair entries whose bucket CHANGES        {100*df.changed.mean():5.1f}%")
    print(f"  mapped to the different-chain sentinel")
    print(f"      native (Mol-1 and BoltzGen antibody) {100*df.sentinel_native.mean():5.1f}%")
    print(f"      reindexed (BoltzGen binder modes)    {100*df.sentinel_reindexed.mean():5.1f}%")
    print(f"  CONTEXT pairs (neither token designed) -- the legitimate loss")
    print(f"      of ALL context pairs                 {100*df.ctx_lost.mean():5.1f}%")
    print(f"      of INFORMATIVE context pairs         "
          f"{100*df.ctx_lost_of_informative.mean():5.1f}%")
    print(f"  DESIGNED-to-context pairs")
    print(f"      of INFORMATIVE such pairs            "
          f"{100*df.des_ctx_lost_of_informative.mean():5.1f}%")
    print("\nIs the designed loop's LENGTH readable from the pair features?")
    tot = int(df.n_loops.sum())
    print(f"  loops with both anchors present          {tot}")
    print(f"      native:    readable                  "
          f"{int(df.len_readable_native.sum())} ({100*df.len_readable_native.sum()/max(tot,1):.0f}%)")
    print(f"      reindexed: readable                  "
          f"{int(df.len_readable_reindexed.sum())} ({100*df.len_readable_reindexed.sum()/max(tot,1):.0f}%)")
    print(f"  anchor offset EQUALS loop length + 1     "
          f"{int(df.anchor_exact.sum())} of {int(df.anchor_checked.sum())}")
    odd = [x for row in df.anchor_odd for x in row]
    if odd:
        print(f"      exceptions (offset, loop_len):       {odd}")


if __name__ == "__main__":
    main()
