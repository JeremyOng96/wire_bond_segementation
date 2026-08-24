"""Wire-bond segmentation: region proposal + nnU-Net inference."""

from pathlib import Path

__version__ = "0.1.0"

#: Config directory shipped with the package (hydra needs an absolute dir).
DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent / "config"

__all__ = ["DEFAULT_CONFIG_DIR", "__version__"]
