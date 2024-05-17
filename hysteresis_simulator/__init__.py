from ._version import version as __version__  # noqa
from ._mod_replace import replace_modname

from ._config import FlatleyParameters, EddyCurrentParameters
from ._flatley import flatley

replace_modname(FlatleyParameters, __name__)
replace_modname(EddyCurrentParameters, __name__)
replace_modname(flatley, __name__)

del replace_modname
