"""Segment the objects named by one or several text prompts in every frame of a folder with SAM 3."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

from vggt_omega4d.inference import list_frames, pick_device


@torch.inference_mode()
def segment(
    model: Sam3Model, processor: Sam3Processor, image: Image.Image, prompts: list[str], threshold: float
) -> list[np.ndarray]:
    """Find every object matching each text prompt in one image.

    Args:
        model: SAM 3 image model, in eval mode.
        processor: SAM 3 processor, which resizes the image and tokenizes the prompts.
        image: RGB image of size [H, W].
        prompts: short noun phrases describing the objects, e.g. "person".
        threshold: minimum confidence, between 0 and 1, to keep an object.

    Returns:
        For each prompt, boolean masks [N, H, W], one per object. N is 0 if nothing is found.
    """
    size = (image.height, image.width)
    pixels = processor(images=image, return_tensors="pt").to(model.device)
    features = model.get_vision_features(pixels["pixel_values"])
    masks = []
    for prompt in prompts:
        text = processor(text=prompt, return_tensors="pt").to(model.device)
        outputs = model(vision_embeds=features, **text)
        result = processor.post_process_instance_segmentation(outputs, threshold=threshold, target_sizes=[size])[0]
        masks.append(result["masks"].cpu().numpy().astype(bool).reshape(-1, *size))
    return masks


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment the objects named by text prompts in a folder of frames.")
    parser.add_argument("--images", type=Path, required=True, help="folder of frames")
    parser.add_argument("--out", type=Path, required=True, help="output folder, one .png mask per frame")
    parser.add_argument("--prompts", nargs="+", default=["person"], help="objects to segment, merged into one mask")
    parser.add_argument("--threshold", type=float, default=0.5, help="minimum confidence to keep an object")
    parser.add_argument("--model", type=str, default="facebook/sam3", help="Hugging Face repository or local folder")
    parser.add_argument("--device", type=str, default="auto", help="auto (cuda if available), cuda, mps or cpu")
    args = parser.parse_args()

    model = Sam3Model.from_pretrained(args.model).to(pick_device(args.device)).eval()
    processor = Sam3Processor.from_pretrained(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in list_frames(args.images):
        masks = segment(model, processor, Image.open(path).convert("RGB"), args.prompts, args.threshold)
        Image.fromarray(np.concatenate(masks).any(axis=0)).save(args.out / f"{path.stem}.png")
        counts = ", ".join(f"{len(found)} {prompt}" for prompt, found in zip(args.prompts, masks))
        print(f"{path.name}: {counts}", flush=True)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
