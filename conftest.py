"""Make the test suite independent of whether the sibling repos are installed.

This workspace rebuilds its Python environment from a cluster-managed
dependency list, which has twice removed the editable installs of `dfutils`,
`protein` and `boltzgen`. When that happens the whole suite stops *collecting*
-- `tests/test_design_blank.py` imports `dfutils.sampling` -- which reads as
"everything is broken" rather than "one path is missing".

pytest imports this file before collection, so adding the sibling repos to
`sys.path` here fixes the import regardless of install state. Nothing is
shadowed: a real installation is found first and these paths are only
appended when the import genuinely fails.
"""

import importlib.util
import sys
from pathlib import Path

#: Sibling checkouts, by import name. Layout: /mnt/user_storage/Projects/*.
SIBLINGS = {
    "dfutils": Path(__file__).resolve().parent.parent / "dfutils",
    "structure_processing": Path(__file__).resolve().parent.parent / "protein",
}

for module, root in SIBLINGS.items():
    if importlib.util.find_spec(module) is not None:
        continue
    if (root / module).is_dir() and str(root) not in sys.path:
        sys.path.append(str(root))
