from ._version import version as __version__  # noqa
from ._mod_replace import replace_modname

from ._config import FlatleyParameters, EddyCurrentParameters, JilesAthertonParameters
from ._flatley import flatley
from ._jiles_atherton import jiles_atherton

replace_modname(FlatleyParameters, __name__)
replace_modname(EddyCurrentParameters, __name__)
replace_modname(JilesAthertonParameters, __name__)
replace_modname(flatley, __name__)
replace_modname(jiles_atherton, __name__)

del replace_modname


__all__ = [
    "FlatleyParameters",
    "EddyCurrentParameters",
    "JilesAthertonParameters",
    "flatley",
    "jiles_atherton",
]
