"""Built-in clusterers. Each module registers itself with ``@register("<name>")``."""
from ..._plugins import import_all

import_all(__name__, __path__)
