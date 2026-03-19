import torch
from torchvision.io import decode_image
from anytraverse_experiments.exps.segmentation.base import LocalSegmentationDataset
from pathlib import Path
from typing_extensions import override
from glob import glob
from anytraverse_experiments.helpers.labels import combine_classes
from yaml import safe_load as load_yaml
from natsort import natsorted


class RELLIS3D_Dataset(LocalSegmentationDataset):
    """
    Dataset for the Rellis-3D dataset. Each sample consists of an RGB image and a binary segmentation mask.
    """

    def __init__(self, data_root: Path, episode: int, config_path: Path) -> None:
        self._episode: int = episode
        super().__init__(name="RELLIS-3D", data_root=data_root)

        # Fix the paths to the images and masks for the specified episode
        self._fix_paths()

        with open(config_path, "r") as f:
            self._config: dict = load_yaml(f)["labels"]["rellis"]

    def _fix_paths(self) -> None:
        """Align images and masks using set intersection of their filenames (stems)."""
        # Create dictionaries mapping the filename stem to the full Path object
        # This keeps the original data structure intact
        image_dict = {p.stem: p for p in self._image_paths}
        mask_dict = {p.stem: p for p in self._mask_paths}

        # Find the intersection (filenames that exist in both)
        common_stems = natsorted(list(set(image_dict.keys()) & set(mask_dict.keys())))

        # Reconstruct the lists in the correct, sorted order
        self._image_paths = [image_dict[stem] for stem in common_stems]
        self._mask_paths = [mask_dict[stem] for stem in common_stems]

        # Optional: Print a warning if counts don't match
        if len(self._image_paths) != len(self._mask_paths):
            print(
                f"Warning: Count mismatch after alignment! Images: {len(self._image_paths)}, Masks: {len(self._mask_paths)}"
            )

    @property
    def episode(self) -> int:
        return self._episode

    @override
    def _get_image_paths(self) -> list[Path]:
        return [
            Path(p)
            for p in natsorted(
                glob(
                    f"{self._data_root}/images/{str(self._episode).zfill(5)}/pylon_camera_node/*.jpg"
                )
            )
        ]

    @override
    def _get_mask_paths(self) -> list[Path]:
        return [
            Path(p)
            for p in natsorted(
                glob(
                    f"{self._data_root}/masks/{str(self._episode).zfill(5)}/pylon_camera_node_label_id/*.png"
                )
            )
        ]

    @override
    def _get_mask(self, mask_path: Path) -> torch.Tensor:
        """Load and preprocess the binary segmentation mask."""
        mask: torch.Tensor = decode_image(input=mask_path.as_posix()).squeeze(0)
        traversable_ids: list[int] = self._config["traversable_ids"]
        binary_mask: torch.Tensor = combine_classes(mask=mask, ids=traversable_ids)
        return binary_mask
