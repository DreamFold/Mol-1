"""
Offline dataset preparation for Mol-1.

Deliberately NOT under ``mol/``. `pyproject.toml` ships ``mol*`` in the
``molence`` wheel, so prep tooling living there would be installed by everyone
who wants the model, along with its joblib and tqdm imports. Upstream Protenix
keeps the same code outside its package too, and ``protein/pdb_antibody/`` is
the in-house precedent: a staged prep pipeline beside the library rather than
inside it.

Run from the repository root, or with the root on PYTHONPATH -- the editable
install's finder maps only ``mol*``, so this package is not importable from an
arbitrary directory. That is the same arrangement ``pdb_antibody`` uses.
"""
