"""
Experiment harness: sweep config settings, generators, and election methods in one call.

``sweep`` takes a base config and runs every combination of a ``ConfigParameterGrid``, a list of
generators, a list of election methods, and an ``ElectionParameterGrid``, the way scikit-learn's
``GridSearchCV`` runs every combination of a ``param_grid``. Only the generators in
``BLOC_SLATE_GENERATORS`` and ``STD_GENERATORS`` are supported. Any profile of a saved run can be
regenerated on its own with ``reproduce_profile``.
"""

from .generators import BLOC_SLATE_GENERATORS, STD_GENERATORS
from .parameter_grids import ConfigParameterGrid, ElectionParameterGrid, apply_settings
from .saving import SaveSettings
from .sweep import reproduce_profile, sweep

__all__ = [
    "sweep",
    "reproduce_profile",
    "ConfigParameterGrid",
    "ElectionParameterGrid",
    "apply_settings",
    "SaveSettings",
    "BLOC_SLATE_GENERATORS",
    "STD_GENERATORS",
]
