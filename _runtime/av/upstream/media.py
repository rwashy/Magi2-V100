"""ComfyUI image, video and audio adapters. Each call loads only its own codec."""

import logging
from pathlib import Path

import torch

log = logging.getLogger(__name__)


def _tiles(length, size):
    """Intervals and linear feathering masks, in output pixels."""
    if size >= length:
        yield slice(0, length), torch.ones(length, device="cpu")
        return
    overlap = max(16, min(192, (size // 64) * 16))
    step = size - overlap
    # Balance the tiles instead of decoding a nearly duplicate final tile.
    count = (length - overlap + step - 1) // step
    size = ((length + (count - 1) * overlap + 16 * count - 1) // (16 * count)) * 16
    starts = [16 * (i * (length - size) // (16 * (count - 1))) for i in range(count)]
    for start in starts:
        stop = start + size
        weights = torch.ones(size, device="cpu")
        ramp = torch.arange(1, overlap + 1, device="cpu") / (overlap + 1)
        if start:
            weights[:overlap] = ramp
        if stop < length:
            weights[-overlap:] = ramp.flip(0)
        yield slice(start, stop), weights


def _render(model, video, fps, device, dtype, rows, columns, interrupt, on_window):
    _, t, h, w = video.shape
    frames = 1 + 4 * (t - 1)
    height, width = h * 16, w * 16
    output = torch.zeros((frames + int(fps == 25), height, width, 3), dtype=torch.float32, device="cpu")
    norm = torch.zeros((height, width, 1), dtype=torch.float32, device="cpu")
    for y, wy in rows:
        for x, wx in columns:
            weights = (wy[:, None] * wx[None, :]).unsqueeze(-1)
            norm[y, x].add_(weights)
            tile = video[None, :, :, y.start // 16:y.stop // 16, x.start // 16:x.stop // 16]
            offset = 0
            if interrupt:
                interrupt()
            for chunk in model.windows(tile.to(device=device, dtype=dtype)):
                # GPU only holds one spatial tile of one temporal window.
                pixels = chunk.permute(1, 2, 3, 0).to(device="cpu", dtype=torch.float32)
                output[offset:offset + len(pixels), y, x].addcmul_(pixels, weights)
                offset += len(pixels)
                del chunk, pixels
                if on_window:
                    on_window()
                if interrupt:
                    interrupt()
            if offset != frames:
                raise RuntimeError(f"TurboVAED produced {offset} frames, expected {frames}")
    output[:frames].div_(norm).mul_(0.5).add_(0.5).clamp_(0, 1)
    if fps == 25:
        output[-1].copy_(output[-2])
    return output


@torch.inference_mode()
def decode_video(path, video, fps, device, tile_size=512, interrupt=None, progress=None):
    """Decode [48,T,h,w] latents to CPU Comfy IMAGE. Zero disables spatial tiling.

    progress(done, total) counts completed temporal windows across all spatial
    tiles. The caller handles the final unit after decoding audio.
    """
    from .turbo_vaed import load_decoder

    if video.ndim != 4 or video.shape[0] != 48 or min(video.shape) < 1:
        raise ValueError("Expected MAGI-2 video latents of shape [48, T, H, W]")
    if fps not in (12.5, 25):
        raise ValueError("MAGI-2 supports 12.5 or 25 fps")
    if tile_size < 0 or tile_size % 16 or tile_size == 16:
        raise ValueError("Use zero or a multiple of 16 at least 32 pixels wide")
    device = torch.device(device)
    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model = load_decoder(path, device, dtype)
    full_size = max(video.shape[-2:]) * 16
    size = min(tile_size or full_size, full_size)
    done = 0

    def on_window():
        nonlocal done
        done += 1
        progress(done, total)

    while True:
        rows = list(_tiles(video.shape[-2] * 16, size))
        columns = list(_tiles(video.shape[-1] * 16, size))
        if progress is not None:
            remaining = max(0, video.shape[1] - model.first)
            windows = 1 + (remaining + model.step - 1) // model.step
            # A retry starts a new render, but previously completed work still counts.
            total = done + len(rows) * len(columns) * windows + 1
            progress(done, total)
        try:
            return _render(model, video, fps, device, dtype, rows, columns, interrupt,
                           on_window if progress is not None else None)
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda" or size <= 128:
                raise
        # Release the previous exception's traceback and tensors before retrying.
        torch.cuda.empty_cache()
        size = max(128, (size // 32) * 16)
        log.warning("MAGI-2 decoder ran out of VRAM. Retrying with %d px tiles.", size)


@torch.inference_mode()
def decode_audio(path, stats, audio, device, interrupt=None):
    """Decode [A,64] latents to a Comfy AUDIO stereo waveform."""
    from .ear_vae import decode

    if audio.ndim != 2 or audio.shape[1] != 64 or not len(audio):
        raise ValueError("Expected MAGI-2 audio latents of shape [A, 64]")
    path = Path(path)
    if path.is_dir():
        path = path / "pretrained_weight" / "ear_vae_44k.pyt"
    waveform = decode(path, stats, audio, device, interrupt=interrupt)
    return {"waveform": waveform, "sample_rate": 44100}


@torch.inference_mode()
def encode_frame(path, image, width, height, device):
    """Encode the first Comfy IMAGE as a CPU [48,1,h,w] first-frame condition."""
    import numpy as np
    from PIL import Image
    from .vae2_2 import load_encoder

    if image.ndim != 4 or image.shape[-1] < 3 or min(image.shape) < 1:
        raise ValueError("Expected a non-empty ComfyUI IMAGE [frames, H, W, 3]")
    if min(width, height) < 16 or width % 16 or height % 16:
        raise ValueError("MAGI-2 width and height must be positive multiples of 16")
    rgb = image[0, :, :, :3].detach().cpu().float().mul(255).round_().clamp_(0, 255).byte()
    frame = Image.fromarray(rgb.numpy())
    w, h = frame.size
    if h * width > w * height:
        crop_w, crop_h = w, max(1, int(w * height / width))
    else:
        crop_w, crop_h = max(1, int(h * width / height)), h
    frame = frame.crop(((w - crop_w) / 2, (h - crop_h) / 2, (w + crop_w) / 2, (h + crop_h) / 2))
    frame = frame.resize((width, height), Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.asarray(frame).astype(np.float32) / 255.0).permute(2, 0, 1)
    # SandAI rounds the pixel input to BF16 before the FP32 encode.
    pixels = (2 * pixels - 1).bfloat16().float()
    model = load_encoder(path, device)
    return model(pixels[None].to(device))[0].cpu()


def _vae_frames_input(frames):
    """[T, H, W, 3] uint8 -> [1, 3, T, H, W] CPU fp32 in [-1, 1] (upstream _vae_input)."""
    return torch.as_tensor(frames).permute(3, 0, 1, 2).unsqueeze(0).to(torch.float32).div_(127.5).sub_(1.0)


@torch.inference_mode()
def encode_references(references, vae_path, audio_path, device, *, stats_path=None, interrupt=None, progress=None):
    """Encode a ReferenceBundle into CPU ReferenceLatents, loading each codec only if needed.

    Images and videos are encoded with Wan2.2 VAE; audio tracks are encoded with
    EAR-VAE. When `stats_path` is omitted, audio latents are returned unnormalized
    so the sampler normalizes them with the selected model's audio_latent_stats.
    """
    from .references import (
        ReferenceBundle,
        ReferenceLatents,
        check_limits,
        prepare_reference_audio,
        prepare_reference_image,
        prepare_reference_video,
        split_groups,
        validate_reference_latents,
    )

    if not isinstance(references, ReferenceBundle):
        raise TypeError(f"Expected ReferenceBundle, got {type(references).__name__}")
    check_limits(references.groups)
    image_groups, video_groups, audio_tracks, parents = split_groups(references.groups)
    total = len(image_groups) + len(video_groups) + len(audio_tracks)
    done = 0
    if progress:
        progress(0, max(1, total))

    ref_images = []
    ref_videos = []
    if image_groups or video_groups:
        if vae_path is None:
            raise ValueError("A Wan 2.2 VAE checkpoint is required to encode reference images or videos")
        if video_groups:
            from .vae2_2 import load_video_encoder
            encoder = load_video_encoder(vae_path, device)
            try:
                for group in image_groups:
                    if interrupt:
                        interrupt()
                    frames = _vae_frames_input(prepare_reference_image(group.image))
                    ref_images.append(encoder(frames, interrupt=interrupt)[0].cpu())
                    done += 1
                    if progress:
                        progress(done, total)
                for group in video_groups:
                    if interrupt:
                        interrupt()
                    frames = _vae_frames_input(prepare_reference_video(group.video_frames, group.video_fps))
                    ref_videos.append(encoder(frames, interrupt=interrupt)[0].cpu())
                    done += 1
                    if progress:
                        progress(done, total)
            finally:
                del encoder
        else:
            from .vae2_2 import load_encoder
            encoder = load_encoder(vae_path, device)
            try:
                for group in image_groups:
                    if interrupt:
                        interrupt()
                    frames = _vae_frames_input(prepare_reference_image(group.image))
                    ref_images.append(encoder(frames[:, :, 0].to(device))[0].cpu())
                    done += 1
                    if progress:
                        progress(done, total)
            finally:
                del encoder
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()

    ref_audios = []
    if audio_tracks:
        if audio_path is None:
            raise ValueError("An EAR-VAE checkpoint is required to encode reference audio")
        from .ear_vae import load_encoder as load_audio_encoder, normalize_latents

        audio_file = Path(audio_path)
        if audio_file.is_dir():
            audio_file = audio_file / "pretrained_weight" / "ear_vae_44k.pyt"
        encoder = load_audio_encoder(audio_file, device)
        try:
            for track in audio_tracks:
                if interrupt:
                    interrupt()
                waveform = prepare_reference_audio(track)
                latent = encoder(waveform[None], interrupt=interrupt)[0]
                if stats_path is not None:
                    latent = normalize_latents(latent, stats_path)
                ref_audios.append(latent.cpu())
                done += 1
                if progress:
                    progress(done, total)
        finally:
            del encoder
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()

    result = ReferenceLatents(
        audios=ref_audios,
        images=ref_images,
        videos=ref_videos,
        audio_parents=parents,
        audio_normalized=(stats_path is not None) or not ref_audios,
    )
    validate_reference_latents(result)
    return result
