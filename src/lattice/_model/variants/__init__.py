"""Alternative Lattice architectures kept out of the core engine.

Each subpackage is a self-contained model variant selected through
``MODEL_IMPLEMENTATIONS`` in ``lattice._sklearn.base``. Importing this package
does not import any variant, so ``torch`` submodules stay lazy.
"""
