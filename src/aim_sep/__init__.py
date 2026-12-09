"""aim-sep: instrument stems from full recordings, for music transcription.

    from aim_sep import Separator
    sep = Separator()
    stems, sr = sep.separate("concerto.wav", targets=["piano", "violin", "flute"])
"""

from importlib.metadata import PackageNotFoundError, version

from .separator import Separator

try:
    __version__ = version("aim-sep")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "0.0.0"

__all__ = ["Separator", "__version__"]
