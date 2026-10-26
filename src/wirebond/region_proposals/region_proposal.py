import abc
import numpy as np

class RegionProposal(abc.ABC):
    @abc.abstractmethod
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        pass

    @abc.abstractmethod
    def propose(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        pass