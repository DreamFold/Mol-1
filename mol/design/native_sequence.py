"""Carrying the native residue identity past a CIF that no longer holds it.

THE PROBLEM
-----------
Data prep rewrites a CDR residue to ``UNK`` with five atoms. That is the point
-- the model must not be told what it is designing. But the sequence head
needs the true residue as its training target, and by the time the prepared
CIF is written, nothing in the file records it.

The codebook approach did not have this problem: identity survived in where
the surplus atoms were parked, and could be read back. Removing the codebook
removes that channel, so the identity needs an explicit one.

THE CHANNEL
-----------
A sidecar JSON beside the prepared structure::

    {"pdb_id": "7amr_v1",
     "designed": {"H": {"99": "TYR", "100": "GLY"}, ...}}

Explicit and inspectable, rather than smuggled through a structural field.
Encoding it in B-factors or occupancies would survive a CIF round-trip too,
but those columns mean something and a reader three months from now would
have no way to know they had been repurposed.

Keys are ``chain_id`` then ``res_id`` as a string, because JSON object keys
are strings and silently stringifying integers on write but not on read is a
classic way to produce an empty lookup that raises nothing.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Mapping, Optional, Sequence

from .residue import STANDARD_AA

#: Filename written beside each prepared structure.
SIDECAR_SUFFIX = ".native.json"

logger = logging.getLogger(__name__)

#: Class index for "not a standard residue / not designed". Matches torch's
#: ``ignore_index`` default, so such a position drops out of the loss rather
#: than being forced into a class.
IGNORE_INDEX = -100


def sidecar_path(cif_path: str | Path) -> Path:
    """Where the sidecar for ``cif_path`` lives."""
    p = Path(cif_path)
    return p.parent / (p.stem + SIDECAR_SUFFIX)


def write_sidecar(cif_path: str | Path, pdb_id: str,
                  designed: Mapping[str, Mapping[int, str]]) -> Path:
    """Record the native residue at every designed position."""
    out = sidecar_path(cif_path)
    payload = {
        "pdb_id": pdb_id,
        "format": 1,
        "designed": {chain: {str(res_id): name for res_id, name in sorted(d.items())}
                     for chain, d in sorted(designed.items())},
    }
    out.write_text(json.dumps(payload, indent=1))
    return out


def read_sidecar(cif_path: str | Path) -> Optional[dict]:
    """Load a sidecar, or ``None`` when the structure has none."""
    p = sidecar_path(cif_path)
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def restype_clone_from_sidecar(
    sidecar: Mapping,
    chain_ids: Sequence[str],
    res_ids: Sequence[int],
    classes: Sequence[str] = STANDARD_AA,
) -> list[int]:
    """Per-token class indices, ``IGNORE_INDEX`` where nothing is recorded.

    ``chain_ids`` and ``res_ids`` are the token-level arrays in the order the
    featurizer produced them, so the result lines up with ``restype`` and can
    be used as the sequence loss's target directly.
    """
    lookup = {name: i for i, name in enumerate(classes)}
    designed = sidecar.get("designed", {})
    out = []
    for chain, res_id in zip(chain_ids, res_ids):
        native = designed.get(str(chain), {}).get(str(int(res_id)))
        out.append(lookup.get(native, IGNORE_INDEX) if native else IGNORE_INDEX)
    return out


def coverage(sidecar: Mapping) -> int:
    """How many designed positions the sidecar records."""
    return sum(len(d) for d in sidecar.get("designed", {}).values())


#: AtomArray annotation holding the native residue name per atom. Empty
#: string where the position was not designed.
NATIVE_ANNOTATION = "native_res_name"


#: Stands in for a residue number that cannot be parsed, so it matches
#: nothing. Chosen far outside any real numbering.
_NO_RES_ID = -(2 ** 31)


def _as_int(values) -> "np.ndarray":
    """Residue numbers as int64, with unparseable entries made unmatchable.

    ``auth_seq_id`` is a STRING annotation and is empty for atoms that have
    no author numbering -- waters and some assembly-generated atoms. A bare
    ``astype(int)`` raises on the first one and kills the whole structure
    (seen on 6XKQ), even though those atoms were never candidates for a
    designed position.
    """
    import numpy as np

    arr = np.asarray(values)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int64)
    text = arr.astype(str)
    out = np.full(len(text), _NO_RES_ID, dtype=np.int64)
    ok = np.array([s.lstrip("-").isdigit() for s in text], dtype=bool)
    if ok.any():
        out[ok] = text[ok].astype(np.int64)
    return out


def attach_native_annotation(atom_array, cif_path) -> int:
    """Annotate ``atom_array`` with the native residue of each designed atom.

    Called once, where the CIF path is still known; everything downstream
    reads the pickled array. Returns how many atoms were annotated, 0 when the
    structure has no sidecar (every non-design dataset, which must keep
    working unchanged).

    Matching is on ``(chain_id, res_id)``. ``auth`` numbering is used because
    that is what the sidecar recorded -- data prep reads ``residue.seqid.num``
    from gemmi, which is the author numbering biotite also exposes as
    ``res_id``.
    """
    import numpy as np

    sidecar = read_sidecar(cif_path)
    if sidecar is None:
        return 0
    designed = sidecar.get("designed", {})
    if not designed:
        return 0

    native = np.full(len(atom_array), "", dtype="<U3")

    # Match on the AUTHOR namespace, which is what data prep recorded (gemmi's
    # `chain.name` and `residue.seqid.num`).
    #
    # `chain_id` is the wrong key here and fails silently: Mol-1's parser
    # relabels chains when it builds the bioassembly, so a structure whose
    # author chains are A/H/L arrives with chain_id A/B/C. Matching on that
    # annotates zero atoms, leaves an empty-but-present annotation, and
    # produces a run where nothing is ever designed and nothing complains.
    # Observed on 1ADQ. `auth_asym_id` survives the relabelling and is carried
    # in the pickle alongside it.
    cats = atom_array.get_annotation_categories()
    chain_ids = np.asarray(
        atom_array.get_annotation("auth_asym_id") if "auth_asym_id" in cats
        else atom_array.chain_id)
    res_ids = _as_int(
        atom_array.get_annotation("auth_seq_id") if "auth_seq_id" in cats
        else atom_array.res_id)
    n = 0
    for chain, positions in designed.items():
        in_chain = chain_ids == chain
        if not in_chain.any():
            continue
        for res_id, name in positions.items():
            sel = in_chain & (res_ids == int(res_id))
            if sel.any():
                native[sel] = name
                n += int(sel.sum())
    if n == 0:
        logger.warning(
            "%s: sidecar lists %d designed residue(s) in chain(s) %s, but none "
            "matched the structure (chains present: %s). Nothing will be "
            "designed for this entry.",
            getattr(cif_path, "name", cif_path),
            sum(len(v) for v in designed.values()), sorted(designed),
            sorted(set(chain_ids.tolist()))[:8])
    atom_array.set_annotation(NATIVE_ANNOTATION, native)
    return n


def restype_clone_from_centre_atoms(
    centre_atoms, classes: Sequence[str] = STANDARD_AA
):
    """Per-token class indices from an array of one centre atom per token.

    Returns ``None`` -- not a tensor of IGNORE_INDEX -- when the structure
    carries no native annotation, so the feature key is simply absent on a
    folding dataset and the loss's "did data prep record this?" check stays
    meaningful.
    """
    import numpy as np
    import torch

    if NATIVE_ANNOTATION not in centre_atoms.get_annotation_categories():
        return None
    native = np.asarray(centre_atoms.get_annotation(NATIVE_ANNOTATION))
    lookup = {name: i for i, name in enumerate(classes)}
    return torch.tensor([lookup.get(str(n), IGNORE_INDEX) for n in native],
                        dtype=torch.long)
