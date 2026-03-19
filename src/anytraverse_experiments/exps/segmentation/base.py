import torch
from abc import ABC, abstractmethod
from typing import Sized, TypedDict
from pathlib import Path
from typing_extensions import override
from torchvision.io import decode_image


class SegmentationSample(TypedDict):
    image: torch.Tensor
    """The RGB image to be segmented"""

    mask: torch.Tensor
    """The binary segmentation mask (0 = non-traversable, 1 = traversable)"""


class BaseSegmentationDataset(torch.utils.data.Dataset[SegmentationSample], Sized, ABC):
    """
    Base class for segmentation datasets. Each sample consists of an RGB image
    and a binary segmentation mask indicating traversable and non-traversable areas.
    """

    _NAME: str

    def __init__(self, name: str, *args, **kwargs):
        super().__init__()
        self._NAME = name

    @property
    def name(self) -> str:
        return self._NAME

    @abstractmethod
    def __len__(self) -> int:
        pass

    @abstractmethod
    def __getitem__(self, idx) -> SegmentationSample:
        pass


class LocalSegmentationDataset(BaseSegmentationDataset):
    """
    A segmentation dataset that is stored locally on disk. This class can be used as a base for datasets that are not available online.
    """

    def __init__(self, name: str, data_root: Path) -> None:
        super().__init__(name=name)

        self._data_root: Path = data_root
        self._image_paths: list[Path] = self._get_image_paths()
        self._mask_paths: list[Path] = self._get_mask_paths()

    @override
    def __len__(self) -> int:
        return len(self._image_paths)

    @abstractmethod
    def _get_image_paths(self) -> list[Path]:
        """Get the paths to the RGB images in the dataset."""
        pass

    @abstractmethod
    def _get_mask_paths(self) -> list[Path]:
        """Get the paths to the segmentation masks in the dataset."""
        pass

    def _get_image(self, image_path: Path) -> torch.Tensor:
        """Load and preprocess the RGB image."""
        return decode_image(input=image_path.as_posix()) / 255.0

    @abstractmethod
    def _get_mask(self, mask_path: Path) -> torch.Tensor:
        """Load and preprocess the segmentation mask."""
        pass

    @override
    def __getitem__(self, idx) -> SegmentationSample:
        image_path: Path = self._image_paths[idx]
        mask_path: Path = self._mask_paths[idx]

        image: torch.Tensor = self._get_image(image_path=image_path)
        mask: torch.Tensor = self._get_mask(mask_path=mask_path)

        return SegmentationSample(image=image, mask=mask)
