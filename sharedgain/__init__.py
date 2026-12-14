"""sharedgain: importable library code for the shared-gain analyses.

Subpackages: loaddata (Session objects, session filtering), utils (analysis/plotting helpers),
fct_stat (Xia et al. statistical models), plots (promoted, final panel functions per topic),
figlib (publication figure canvas/labels/export), paths (2_pipeline / 3_output locations).
Analysis scripts live in 1_scripts/ and are not part of this package.
"""

import importlib
import importlib.abc
import importlib.util
import sys


class _LegacyModuleAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve pre-restructure module names (e.g. 'loaddata.session') to their sharedgain.* module.

    The dataset .npz files in 2_pipeline/00a_create_datasets/store were pickled before the package
    restructure and reference Session as 'loaddata.session.Session'. Unpickling imports that name;
    this finder maps it onto the already-imported sharedgain.loaddata.session (same module and class
    objects, not a second copy). It is placed first on sys.meta_path and only claims 'loaddata*'
    names; the top-level 'loaddata' package no longer exists, so nothing is shadowed.
    Can be removed once all datasets are regenerated with 00a_create_datasets.py.
    """
    LEGACY = ('loaddata',)

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in self.LEGACY:
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return importlib.import_module('sharedgain.' + spec.name)

    def exec_module(self, module):
        pass


if not any(isinstance(f, _LegacyModuleAlias) for f in sys.meta_path):
    sys.meta_path.insert(0, _LegacyModuleAlias())
