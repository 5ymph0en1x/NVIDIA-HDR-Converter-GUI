"""JXR loading. What is read is what NHC.py read, to the last bit; decoding a file and
turning its samples into light are two steps, so that the first can be done ahead."""
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import imagecodecs
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..engine.metadata import HDRMetadata
from ..engine.tonemap import AdvancedToneMapper


@dataclass(frozen=True)
class DecodedCapture:
    """A capture as its file stores it, in main memory: decoded, nothing more."""
    samples: np.ndarray
    metadata: HDRMetadata


def _decode(path, metadata: HDRMetadata) -> np.ndarray:
    with open(path, 'rb') as f:
        jxr_data = f.read()
    metadata.extract_from_jxr(jxr_data)
    try:
        logging.debug(f"Attempting to decode JXR file: {path}")
        image = imagecodecs.jpegxr_decode(jxr_data)
        if not isinstance(image, np.ndarray):
            raise ValueError(f"Unexpected decode result type: {type(image)}")
        logging.debug(f"Successfully decoded image with shape: {image.shape}, dtype: {image.dtype}")
    except Exception as decode_error:
        logging.error(f"Image decode failed: {decode_error}", exc_info=True)
        raise ValueError(f"Failed to decode JXR: {decode_error}")
    return image


def decode_capture(path) -> DecodedCapture:
    """The long part of reading a capture, on the processor alone: any thread may do it."""
    from .jxr_info import check_hdr_capture, read_jxr_info

    check_hdr_capture(read_jxr_info(path))
    metadata = HDRMetadata()
    try:
        return DecodedCapture(_decode(path, metadata), metadata)
    except Exception as error:
        raise ValueError(f"Could not read this capture: {error}") from error


def read_capture(path, device, decoded: DecodedCapture | None = None):
    """Read an unadjusted scRGB capture with metadata belonging to this file alone.
    ``decoded``: the same file, already decoded (see :class:`CapturesAhead`)."""
    decoded = decoded or decode_capture(path)
    loader = OptimizedJXRLoader(device)
    loader.metadata = decoded.metadata
    return loader.to_linear(decoded.samples), loader


class CapturesAhead:
    """Captures to be converted one after the other, decoded side by side.

    Decoding uses one core and takes several times as long as everything the graphics card
    then does: the next captures are decoded while one is converted. A few only, for each
    waits in main memory. Give it a run of captures that follow each other: one decoded
    long before its turn might not be the file on the disk any more."""
    DEPTH = 4

    def __init__(self, paths):
        self._paths = deque(paths)
        self._waiting = {}
        self._pool = None

    def take(self, path) -> DecodedCapture | None:
        """The capture whose turn has come (None if it was not decoded ahead: the first
        one), and the ones behind it started. Raises what decoding it raised."""
        while self._paths and self._paths.popleft() != path:
            pass
        for following in list(self._paths)[:self.DEPTH]:
            if following not in self._waiting:
                self._pool = self._pool or ThreadPoolExecutor(self.DEPTH, "hdr-blaster-captures")
                self._waiting[following] = self._pool.submit(decode_capture, following)
        ready = self._waiting.pop(path, None)
        return ready.result() if ready is not None else None

    def close(self) -> None:
        """Forget what was not taken. A capture being decoded is not waited for."""
        self._waiting.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)


class OptimizedJXRLoader:
    """
    Handles loading and processing of JXR images.
    This class includes tone mapping operations for preview and final processing.
    """

    def __init__(self, device):
        self.device = device
        self.hdr_peak_luminance = 10000.0
        self.selected_pre_gamma = 1.0
        self.selected_auto_exposure = 1.0
        self.metadata = HDRMetadata()
        self.tone_mapper = None

    def _apply_gamma_correction(self, image: np.ndarray, gamma: float) -> np.ndarray:
        """
        Safely applies gamma correction to the input image array.
        """
        return np.copysign(np.power(np.abs(image), gamma), image)

    def load_jxr(self, file_path: str):
        """
        Loads and preprocesses a JXR image, returning a linear HDR tensor.
        Tone mapping is NOT applied here.
        """
        try:
            return self.to_linear(_decode(file_path, self.metadata)), None, self.metadata.to_dict()
        except Exception as e:
            logging.error(f"Failed to load HDR image: {e}", exc_info=True)
            return None, str(e), {}

    def to_linear(self, image: np.ndarray) -> torch.Tensor:
        """The samples of a file (H, W, C) in the engine's working space, (1, 3, H, W).

        Computed on the device: each step is one rounding of one value, which a graphics
        card does as the processor does (tests/test_still.py). Except Gamma, a power."""
        # Update peak luminance from metadata if available
        if self.metadata.has_metadata and self.metadata.max_luminance > 0 and not np.isnan(
                self.metadata.max_luminance):
            self.hdr_peak_luminance = self.metadata.max_luminance

        # Apply gamma correction
        if self.selected_pre_gamma != 1.0:
            image = self._apply_gamma_correction(image.astype(np.float32), 1.0 / self.selected_pre_gamma)

        # Handle grayscale or RGBA
        stored = torch.from_numpy(image).to(self.device)
        tensor = (stored.unsqueeze(-1).expand(-1, -1, 3) if stored.ndim == 2 else stored[:, :, :3]).float()

        # Apply exposure correction
        if self.selected_auto_exposure != 1.0:
            tensor = tensor * self.selected_auto_exposure

        # Scale image to display range
        display_peak = 1000.0
        if self.metadata.has_metadata and self.metadata.white_point > 0 and not np.isnan(self.metadata.white_point):
            display_peak = self.metadata.white_point
        tensor = tensor * (display_peak / self.hdr_peak_luminance)

        # Replace NaNs and inf
        tensor = torch.nan_to_num(tensor, nan=0.0, posinf=1.0, neginf=0.0)
        tensor = tensor.permute(2, 0, 1).contiguous().unsqueeze(0)

        # Create tone mapper with metadata for later use
        if self.tone_mapper is None:
            self.tone_mapper = AdvancedToneMapper(self.device, self.metadata)
        return tensor

    def linear_to_srgb(self, linear_rgb):
        """Converts linear RGB to sRGB."""
        linear_rgb = torch.clamp(linear_rgb, 0.0, 1.0)
        a = 0.055
        gamma = 2.4
        srgb = torch.where(
            linear_rgb <= 0.0031308,
            12.92 * linear_rgb,
            (1 + a) * torch.pow(linear_rgb, 1.0 / gamma) - a
        )
        return torch.clamp(srgb, 0.0, 1.0)

    def process_preview(self, tensor_data, target_width: int, target_height: int):
        """
        Generates a lower-resolution preview from the loaded tensor.
        """
        try:
            tensor = tensor_data[0] if isinstance(tensor_data, tuple) else tensor_data
            if tensor is None:
                return None
            _, _, h, w = tensor.shape
            width_ratio = target_width / w
            height_ratio = target_height / h
            scale_factor = min(width_ratio, height_ratio)
            new_width = int(w * scale_factor)
            new_height = int(h * scale_factor)
            with torch.inference_mode():
                preview_tensor = F.interpolate(tensor, size=(new_height, new_width),
                                               mode='bicubic', align_corners=False, antialias=True)
            return torch.clamp(preview_tensor, 0.0, 1.0)
        except Exception as e:
            logging.error(f"Preview generation failed: {str(e)}")
            return None

    def tensor_to_pil(self, tensor: torch.Tensor):
        """
        Converts a tensor (0-1 range in float) to a PIL Image.
        """
        try:
            if tensor.is_cuda:
                tensor = tensor.cpu()
            tensor = tensor.float()  # Convert to float32 if not already
            tensor = torch.clamp(tensor, 0.0, 1.0)
            tensor = (tensor * 255).byte()
            img_array = tensor.squeeze(0).permute(1, 2, 0).numpy()
            return Image.fromarray(img_array)
        except Exception as e:
            logging.error(f"Tensor to PIL conversion failed: {e}")
            return None
