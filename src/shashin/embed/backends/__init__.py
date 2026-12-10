"""Built-in backends. Each module registers itself with ``@register("<name>")``.

Modules must not import torch/transformers at module level.
"""
from ..._plugins import import_all

import_all(__name__, __path__)
