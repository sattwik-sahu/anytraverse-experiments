import torch


def combine_classes(mask: torch.Tensor, ids: list[int]) -> torch.Tensor:
    """
    Combine the classes in the segmentation mask with the given class IDs
    into a single class to create a binary segmentation mask.

    Args:
        mask (torch.Tensor): The original segmentation mask with class IDs.
        ids (list[int]): The list of class IDs to combine into a single class.

    Returns:
        torch.Tensor:
        A binary segmentation mask where pixels belonging to any of the
        specified class IDs are set to 1 (traversable) and all other
        pixels are set to 0 (non-traversable).
    """
    combined_mask = torch.zeros_like(mask)
    for id_ in ids:
        combined_mask[mask == id_] = 1
    return combined_mask
