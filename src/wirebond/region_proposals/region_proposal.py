import abc
from dataclasses import dataclass
from pathlib import Path
import numpy as np

Rect = tuple[int, int, int, int]


@dataclass
class Proposal:
    image: np.ndarray
    bbox: Rect
    regions: dict[str, tuple[Rect, np.ndarray]]
    scale_to_full: tuple[float, float]
    emitter: Rect | None = None


class RegionProposal(abc.ABC):
    """Common contract for locating the wire-bank crops on one photo."""

    @abc.abstractmethod
    def propose(self, image_path: Path) -> Proposal | None:
        pass
