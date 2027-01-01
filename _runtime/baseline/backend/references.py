# Copyright (c) 2026 SandAI. All Rights Reserved.
# Adapted from MAGI-2 inference/pipeline/references.py under the root LICENSE.
# Changes: in-memory ComfyUI IMAGE / VIDEO / AUDIO inputs, pure-PyTorch
# windowed-sinc audio resampling (no ffmpeg or torchaudio dependency), and
# container types shared between nodes, text encoding, VAEs, and sampling.

"""Reference media for MAGI-2 R2V: ordered groups, limits and preprocessing.

A request's references are an ordered list of groups (`ref_1`, `ref_2`, ...),
each one of:

- image: one still RGB image (a ComfyUI IMAGE batch expands into independent groups)
- video: a sequence of RGB frames with fps and an optional paired audio track
- audio: a standalone audio clip

The Qwen3.5 text encoder sees every group in slot order; the diffusion
transformer sees the encoded reference latents grouped per modality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Optional

import numpy as np
from PIL import Image
import torch

from .data_proxy import References

# Upstream limits and preprocessing constants (SandAI MAGI-2).
MAX_REFERENCE_SECONDS = 30.0
MAX_REFERENCE_IMAGES = 50
MAX_REFERENCE_VIDEOS = 10
MAX_REFERENCE_AUDIOS = 10
CLIP_SECONDS = (2.0, 30.0)
TOTAL_SECONDS = 60.0
SECONDS_SLACK = 0.1

REFERENCE_VIDEO_FPS = 12.5
REFERENCE_VIDEO_PIXELS = 896 * 512
REFERENCE_AUDIO_SAMPLE_RATE = 44100
REFERENCE_AUDIO_MAX_DB = -31.0

IMAGE_BUCKETS = (
    (1024, 1024), (1200, 896), (896, 1200), (1248, 832), (832, 1248),
    (1360, 768), (768, 1360), (1440, 720), (720, 1440), (1568, 672),
    (1776, 592), (592, 1776), (2048, 512), (512, 2048),
)
PAD_CELL = 16

_RESAMPLE_CHUNK = 16384
_RESAMPLE_WIDTH = 6

# Optional user-friendly prompt aliases (@Image1, @Video1, @Audio1, @Ref1).
# Email-safe: skips '@' preceded by a word character, dot, or another '@'.
_TAG_ALIASES = (
    (re.compile(r"(?<![\w.@])@image(\d+)\b", re.IGNORECASE), r"figure_\1"),
    (re.compile(r"(?<![\w.@])@figure(\d+)\b", re.IGNORECASE), r"figure_\1"),
    (re.compile(r"(?<![\w.@])@video(\d+)\b", re.IGNORECASE), r"video_\1"),
    (re.compile(r"(?<![\w.@])@audio(\d+)\b", re.IGNORECASE), r"audio_\1"),
    (re.compile(r"(?<![\w.@])@ref(\d+)\b", re.IGNORECASE), r"ref_\1"),
)


def normalize_prompt_aliases(prompt: str) -> str:
    """Convert @ImageN/@FigureN/@VideoN/@AudioN/@RefN aliases to MAGI-2 slot labels."""
    out = prompt
    for pattern, replacement in _TAG_ALIASES:
        out = pattern.sub(replacement, out)
    return out


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AudioTrack:
    """In-memory CPU float32 audio [channels, samples] with its sample rate."""

    waveform: torch.Tensor  # [1 or 2, S] float32 CPU
    sample_rate: int
    own_track: bool = False

    @property
    def seconds(self) -> float:
        return self.waveform.shape[-1] / float(self.sample_rate)


@dataclass(frozen=True)
class ReferenceGroup:
    """One ordered reference slot (`ref_N`): image, video (+ optional audio), or audio."""

    kind: str  # "image" | "video" | "audio"
    image: Optional[np.ndarray] = None  # [H, W, 3] uint8
    video_frames: Optional[np.ndarray] = None  # [T, H, W, 3] uint8
    video_fps: Optional[float] = None
    audio: Optional[AudioTrack] = None

    @property
    def video_seconds(self) -> float:
        if self.video_frames is None or not self.video_fps:
            return 0.0
        return len(self.video_frames) / float(self.video_fps)

    @property
    def audio_seconds(self) -> float:
        return self.audio.seconds if self.audio is not None else 0.0


@dataclass(frozen=True)
class ReferenceBundle:
    """Immutable ordered sequence of validated reference groups (`ref_1`, `ref_2`, ...)."""

    groups: tuple[ReferenceGroup, ...] = ()

    def __len__(self) -> int:
        return len(self.groups)

    def __bool__(self) -> bool:
        return bool(self.groups)

    @property
    def has_visual(self) -> bool:
        return any(g.kind in ("image", "video") for g in self.groups)

    @property
    def has_video(self) -> bool:
        return any(g.kind == "video" for g in self.groups)

    @property
    def has_audio(self) -> bool:
        return any(g.audio is not None for g in self.groups)


@dataclass
class ReferenceLatents:
    """Encoded reference latents passed from MAGI2EncodeReferences to MAGI2Sampler.

    Audio latents may be stored unnormalized (`audio_normalized=False`) so the
    sampler applies the exact `audio_latent_stats.safetensors` of the selected
    MAGI-2 model checkpoint.
    """

    audios: list[torch.Tensor] = field(default_factory=list)  # [A, 64]
    images: list[torch.Tensor] = field(default_factory=list)  # [48, 1, h, w]
    videos: list[torch.Tensor] = field(default_factory=list)  # [48, t, h, w]
    audio_parents: list[int] = field(default_factory=list)
    audio_normalized: bool = True

    def token_count(self) -> int:
        return reference_token_count(self)

    def to_references(self) -> References:
        return References(
            audios=list(self.audios),
            images=list(self.images),
            videos=list(self.videos),
            audio_parents=list(self.audio_parents),
        )


def reference_token_count(refs: Optional[References | ReferenceLatents]) -> int:
    """Total DiT rows contributed by encoded references."""
    if refs is None:
        return 0
    return (
        sum(int(a.shape[0]) for a in refs.audios)
        + sum(math.prod(int(d) for d in i.shape[1:]) for i in refs.images)
        + sum(math.prod(int(d) for d in v.shape[1:]) for v in refs.videos)
    )


def validate_reference_latents(refs: References | ReferenceLatents) -> None:
    """Validate encoded reference latent shapes, parent indices, finiteness and limits."""
    if len(refs.audios) != len(refs.audio_parents):
        raise ValueError(
            f"Reference audio_parents length ({len(refs.audio_parents)}) must match audios ({len(refs.audios)})"
        )
    if len(refs.images) > MAX_REFERENCE_IMAGES:
        raise ValueError(f"MAGI-2 supports at most {MAX_REFERENCE_IMAGES} reference images, got {len(refs.images)}")
    if len(refs.videos) > MAX_REFERENCE_VIDEOS:
        raise ValueError(f"MAGI-2 supports at most {MAX_REFERENCE_VIDEOS} reference videos, got {len(refs.videos)}")
    standalone = 0
    seen_parents: set[int] = set()
    for idx, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents)):
        if audio.ndim != 2 or audio.shape[1] != 64 or audio.shape[0] < 1:
            raise ValueError(f"Reference audio {idx} must have shape [A, 64] with A >= 1, got {tuple(audio.shape)}")
        if not torch.isfinite(audio).all():
            raise ValueError(f"Reference audio {idx} contains nonfinite values")
        if parent == -1:
            standalone += 1
        elif 0 <= parent < len(refs.videos):
            if parent in seen_parents:
                raise ValueError(f"Multiple reference audios are paired with reference video {parent}")
            seen_parents.add(parent)
        else:
            raise ValueError(f"Invalid reference audio parent {parent} for {len(refs.videos)} reference videos")
    if standalone > MAX_REFERENCE_AUDIOS:
        raise ValueError(
            f"MAGI-2 supports at most {MAX_REFERENCE_AUDIOS} standalone reference audios, got {standalone}"
        )
    for idx, image in enumerate(refs.images):
        if image.ndim != 4 or image.shape[0] != 48 or image.shape[1] != 1 or min(image.shape[2:]) < 1:
            raise ValueError(
                f"Reference image {idx} must have shape [48, 1, h, w], got {tuple(image.shape)}"
            )
        if not torch.isfinite(image).all():
            raise ValueError(f"Reference image {idx} contains nonfinite values")
    for idx, video in enumerate(refs.videos):
        if video.ndim != 4 or video.shape[0] != 48 or min(video.shape[1:]) < 1:
            raise ValueError(
                f"Reference video {idx} must have shape [48, t, h, w], got {tuple(video.shape)}"
            )
        if not torch.isfinite(video).all():
            raise ValueError(f"Reference video {idx} contains nonfinite values")


# ---------------------------------------------------------------------------
# ComfyUI tensor / object normalization & group building
# ---------------------------------------------------------------------------


def _frames_to_uint8(tensor: torch.Tensor, label: str) -> np.ndarray:
    """ComfyUI IMAGE [N, H, W, C] float in [0, 1] -> contiguous CPU uint8 [N, H, W, 3]."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{label} must be a ComfyUI IMAGE tensor, got {type(tensor).__name__}")
    if tensor.ndim != 4 or tensor.shape[-1] < 3 or min(tensor.shape) < 1:
        raise ValueError(f"{label} must have shape [N, H, W, >=3], got {tuple(tensor.shape)}")
    # Don't allocate additional full-size float copies of a decoded video.
    rgb = tensor[..., :3].detach()
    out = torch.empty(rgb.shape, dtype=torch.uint8, device="cpu")
    chunk = max(1, (4 * 1024**2) // rgb[0].numel())
    for src, dst in zip(rgb.split(chunk), out.split(chunk)):
        src = src.to(device="cpu", dtype=torch.float32)
        if not torch.isfinite(src).all():
            raise ValueError(f"{label} contains NaN or Inf values")
        dst.copy_(src.mul(255.0).round_().clamp_(0.0, 255.0))
    return out.numpy()


def _parse_audio(audio: dict, *, own_track: bool = False) -> AudioTrack:
    """Validate and normalize a ComfyUI AUDIO dict to CPU float32 [C, S]."""
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise TypeError("Reference audio must be a ComfyUI AUDIO dict with 'waveform' and 'sample_rate'")
    sr = audio["sample_rate"]
    if isinstance(sr, bool) or not isinstance(sr, (int, float)) or not math.isfinite(sr) or sr <= 0:
        raise ValueError(f"Reference audio sample_rate must be positive and finite, got {sr!r}")
    sample_rate = int(round(sr))
    if sample_rate <= 0:
        raise ValueError(f"Reference audio sample_rate must be positive, got {sr!r}")

    wav = audio["waveform"]
    if not isinstance(wav, torch.Tensor):
        wav = torch.as_tensor(wav)
    wav = wav.detach().cpu().float()
    if wav.ndim == 3:
        if wav.shape[0] != 1:
            raise ValueError(f"Expected a single audio track [1, C, S], got batch size {wav.shape[0]}")
        wav = wav[0]
    elif wav.ndim == 1:
        wav = wav.unsqueeze(0)
    elif wav.ndim != 2:
        raise ValueError(f"Reference audio waveform must be 1D, 2D or 3D, got {tuple(wav.shape)}")

    channels, samples = wav.shape
    if channels not in (1, 2):
        raise ValueError(f"MAGI-2 audio references support mono or stereo waveforms, got {channels} channels")
    if samples < 1:
        raise ValueError("Reference audio has no samples")
    if not torch.isfinite(wav).all():
        raise ValueError("Reference audio contains NaN or Inf values")
    return AudioTrack(waveform=wav.contiguous(), sample_rate=sample_rate, own_track=own_track)


def _extract_comfy_video(video) -> tuple[np.ndarray, float, Optional[AudioTrack]]:
    """Extract (frames uint8, fps, optional audio) from a ComfyUI VIDEO object."""
    if not hasattr(video, "get_components"):
        raise TypeError(
            f"Unsupported VIDEO input of type {type(video).__name__}. "
            "Connect ComfyUI Load Video or supply image frames with fps."
        )
    # Load Video can report the active trim window without decoding the file.
    # On a long source this saves many GiB, even for an invalid input.
    if hasattr(video, "get_active_trim_window") and callable(getattr(video, "get_duration", None)):
        seconds = video.get_duration()
        if isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds > MAX_REFERENCE_SECONDS + SECONDS_SLACK:
            raise ValueError(f"Trim the reference video to 2–30 seconds before encoding (got {seconds:.2f} s)")
    components = video.get_components()
    images = getattr(components, "images", None)
    frame_rate = getattr(components, "frame_rate", None)
    audio = getattr(components, "audio", None)
    if images is None:
        raise ValueError("Reference VIDEO has no image frames")
    if frame_rate is None:
        raise ValueError("Reference VIDEO has no frame rate")
    fps = float(frame_rate)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Reference VIDEO frame rate must be positive and finite, got {frame_rate!r}")
    frames = _frames_to_uint8(images, "Reference video")
    track = None
    if audio is not None:
        wav = audio.get("waveform") if isinstance(audio, dict) else None
        if wav is not None and torch.as_tensor(wav).numel() > 0:
            track = _parse_audio(audio, own_track=True)
    return frames, fps, track


def check_limits(groups: list[ReferenceGroup] | tuple[ReferenceGroup, ...]) -> None:
    """Enforce upstream SandAI MAGI-2 reference count and duration limits."""
    images, videos, audios, parents = split_groups(groups)
    standalone = [a for a, p in zip(audios, parents) if p == -1]
    errors = []
    for name, items, limit in (
        ("images", images, MAX_REFERENCE_IMAGES),
        ("videos", videos, MAX_REFERENCE_VIDEOS),
        ("standalone audios", standalone, MAX_REFERENCE_AUDIOS),
    ):
        if len(items) > limit:
            errors.append(f"at most {limit} reference {name}, got {len(items)}")

    low, high = CLIP_SECONDS
    for name, durations in (
        ("videos", [g.video_seconds for g in videos]),
        ("standalone audios", [a.seconds for a in standalone]),
    ):
        for s in durations:
            if not low - SECONDS_SLACK <= s <= high + SECONDS_SLACK:
                errors.append(f"reference {name} run {low:g}-{high:g} s each, got {s:.2f} s")
        if sum(durations) > TOTAL_SECONDS + SECONDS_SLACK * len(durations):
            errors.append(f"reference {name} run at most {TOTAL_SECONDS:g} s in all, got {sum(durations):.2f} s")

    # Any audio track (including video-paired audio) must have enough samples for >= 1 EAR-VAE latent frame.
    min_audio_sec = 1024.0 / REFERENCE_AUDIO_SAMPLE_RATE
    for idx, track in enumerate(audios):
        if track.seconds < min_audio_sec:
            errors.append(
                f"reference audio {idx + 1} is too short ({track.seconds:.4f} s); "
                f"need at least {min_audio_sec:.3f} s"
            )

    if errors:
        raise ValueError("References exceed MAGI-2 limits: " + "; ".join(errors))


def split_groups(
    groups: list[ReferenceGroup] | tuple[ReferenceGroup, ...],
) -> tuple[list[ReferenceGroup], list[ReferenceGroup], list[AudioTrack], list[int]]:
    """Split ordered groups into (image_groups, video_groups, audio_tracks, audio_parents).

    `audio_parents[k]` is the index in `video_groups` whose paired track audio `k`
    is, or `-1` for a standalone audio.
    """
    images: list[ReferenceGroup] = []
    videos: list[ReferenceGroup] = []
    audios: list[AudioTrack] = []
    parents: list[int] = []
    for group in groups:
        if group.kind == "image":
            if group.image is None or group.audio is not None:
                raise ValueError("Image reference group must carry only an image")
            images.append(group)
        elif group.kind == "video":
            if group.video_frames is None or not group.video_fps:
                raise ValueError("Video reference group must carry frames and fps")
            videos.append(group)
            if group.audio is not None:
                audios.append(group.audio)
                parents.append(len(videos) - 1)
        elif group.kind == "audio":
            if group.audio is None:
                raise ValueError("Audio reference group must carry an audio track")
            audios.append(group.audio)
            parents.append(-1)
        else:
            raise ValueError(f"Unknown reference group kind {group.kind!r}")
    return images, videos, audios, parents


def _previous_groups(previous: Optional[ReferenceBundle]) -> list[ReferenceGroup]:
    if previous is None:
        return []
    if not isinstance(previous, ReferenceBundle):
        raise TypeError(f"Expected MAGI2_REFERENCES bundle, got {type(previous).__name__}")
    return list(previous.groups)


def append_image_references(
    *image_batches: Optional[torch.Tensor],
    previous: Optional[ReferenceBundle] = None,
) -> ReferenceBundle:
    """Append one or more ComfyUI IMAGE batches as independent ordered image slots."""
    groups = _previous_groups(previous)
    added = 0
    for batch in image_batches:
        if batch is None:
            continue
        arr = _frames_to_uint8(batch, "Reference image")
        for i in range(len(arr)):
            groups.append(ReferenceGroup(kind="image", image=arr[i]))
            added += 1
    if added == 0:
        raise ValueError("Connect at least one reference image")
    check_limits(groups)
    return ReferenceBundle(tuple(groups))


def append_video_reference(
    *,
    video=None,
    frames: Optional[torch.Tensor] = None,
    fps: float = REFERENCE_VIDEO_FPS,
    audio: Optional[dict] = None,
    include_video_audio: bool = True,
    previous: Optional[ReferenceBundle] = None,
) -> ReferenceBundle:
    """Append one reference video (from ComfyUI VIDEO or IMAGE frames + fps), optionally with audio."""
    if video is not None and frames is not None:
        raise ValueError("Connect either 'video' or 'frames' to MAGI-2 Reference Video, not both")
    if video is None and frames is None:
        raise ValueError("Connect a 'video' or 'frames' input to MAGI-2 Reference Video")

    groups = _previous_groups(previous)
    video_audio: Optional[AudioTrack] = None
    if video is not None:
        arr, actual_fps, video_audio = _extract_comfy_video(video)
    else:
        if not isinstance(fps, (int, float)) or isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Reference video fps must be positive and finite, got {fps!r}")
        arr = _frames_to_uint8(frames, "Reference video frames")
        actual_fps = float(fps)

    if audio is not None:
        paired_audio = _parse_audio(audio, own_track=False)
    elif include_video_audio and video_audio is not None:
        paired_audio = video_audio
    else:
        paired_audio = None

    groups.append(
        ReferenceGroup(
            kind="video",
            video_frames=arr,
            video_fps=actual_fps,
            audio=paired_audio,
        )
    )
    check_limits(groups)
    return ReferenceBundle(tuple(groups))


def append_audio_reference(
    audio: dict,
    *,
    previous: Optional[ReferenceBundle] = None,
) -> ReferenceBundle:
    """Append one standalone reference audio slot."""
    if audio is None:
        raise ValueError("Connect an 'audio' input to MAGI-2 Reference Audio")
    groups = _previous_groups(previous)
    groups.append(ReferenceGroup(kind="audio", audio=_parse_audio(audio, own_track=False)))
    check_limits(groups)
    return ReferenceBundle(tuple(groups))


# ---------------------------------------------------------------------------
# Upstream-equivalent pixel & waveform preprocessing
# ---------------------------------------------------------------------------


def _select_bucket(width: int, height: int) -> tuple[int, int]:
    return min(IMAGE_BUCKETS, key=lambda size: abs(math.log(width / height) - math.log(size[0] / size[1])))


def _contain_size(width: int, height: int, bucket_w: int, bucket_h: int) -> tuple[int, int]:
    if width / height > bucket_w / bucket_h:
        return bucket_w, round(height / width * bucket_w)
    if width / height < bucket_w / bucket_h:
        return round(width / height * bucket_h), bucket_h
    return bucket_w, bucket_h


def _cell_pad(pad: int) -> int:
    return (pad + PAD_CELL // 2) // PAD_CELL * PAD_CELL


def prepare_reference_image(image: np.ndarray | Image.Image) -> np.ndarray:
    """[1, H, W, 3] uint8 base reference image: Lanczos fit into nearest aspect bucket on black.

    Each side's padding is rounded to whole 16 px VAE cells (the image stretched over
    the remainder), matching SandAI's upstream preprocessing.
    """
    pil = image if isinstance(image, Image.Image) else Image.fromarray(image, mode="RGB")
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    width, height = _select_bucket(*pil.size)
    fit_w, fit_h = _contain_size(*pil.size, width, height)
    pad_w, pad_h = width - fit_w, height - fit_h
    left, right = _cell_pad(pad_w // 2), _cell_pad(pad_w - pad_w // 2)
    top, bottom = _cell_pad(pad_h // 2), _cell_pad(pad_h - pad_h // 2)
    size = (width - left - right, height - top - bottom)
    if min(size) < 1:
        left, top, size = pad_w // 2, pad_h // 2, (fit_w, fit_h)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(pil.resize(size, Image.Resampling.LANCZOS), (left, top))
    return np.asarray(canvas).copy()[None]


def area_resize(width: int, height: int, max_pixels: int, multiple: int = 16) -> tuple[int, int]:
    """The (width, height) on a `multiple` grid nearest the source's aspect ratio with at most
    `max_pixels` and at most the source's area."""
    limit = min(width * height, max_pixels)
    cells = limit // (multiple * multiple)
    if cells < 1:
        raise ValueError(f"Source area {width * height} cannot fit one {multiple}x{multiple} cell")
    if width % multiple == height % multiple == 0 and width * height <= limit:
        return width, height
    scale = math.sqrt(limit / (width * height))
    ideal_w, ideal_h = width * scale / multiple, height * scale / multiple
    if min(ideal_w, ideal_h) < 1:
        return (multiple, cells * multiple) if ideal_w < ideal_h else (cells * multiple, multiple)
    candidates = set()
    for w in {max(1, math.floor(ideal_w)), max(1, math.ceil(ideal_w))}:
        for h in {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}:
            if w * h <= cells:
                candidates.add((w, h))
        if w <= cells:
            candidates.add((w, max(1, min(math.ceil(ideal_h), cells // w))))
    for h in {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}:
        if h <= cells:
            candidates.add((max(1, min(math.ceil(ideal_w), cells // h)), h))
    w, h = min(candidates, key=lambda s: (abs(math.log((s[0] / s[1]) / (width / height))), -s[0] * s[1]))
    return w * multiple, h * multiple


def sample_frame_indices(
    num_frames: int,
    src_fps: float,
    target_fps: float,
    *,
    max_seconds: float = MAX_REFERENCE_SECONDS,
    max_frames: Optional[int] = None,
) -> list[int]:
    """Deterministic frame indices resampling `num_frames` at `src_fps` to `target_fps`."""
    if num_frames < 1 or not math.isfinite(src_fps) or src_fps <= 0 or not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("Invalid frame count or fps for resampling")
    duration = min(num_frames / float(src_fps), float(max_seconds))
    count = max(1, math.floor(duration * target_fps + 0.5))
    if max_frames is not None:
        count = min(count, max_frames)
    ratio = float(src_fps) / float(target_fps)
    # Match the upstream FFmpeg fps filter for constant-rate frames. It
    # rounds input timestamps to the output time base (ties round up) and
    # keeps the last source frame whose rounded timestamp is <= k.
    return [max(0, min(num_frames - 1, math.ceil((k + 0.5) * ratio - 1e-10) - 1)) for k in range(count)]


def prepare_reference_video(frames: np.ndarray, fps: float) -> np.ndarray:
    """[T', H, W, 3] uint8 frames of a reference video: first 30 s at 12.5 fps,
    area-resized to a 16 px grid within 896x512, last frame repeated up to 4k + 1."""
    if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) < 1:
        raise ValueError(f"Expected [T, H, W, 3] uint8 video frames, got {tuple(frames.shape)}")
    src_h, src_w = int(frames.shape[1]), int(frames.shape[2])
    width, height = area_resize(src_w, src_h, REFERENCE_VIDEO_PIXELS, multiple=16)
    indices = sample_frame_indices(len(frames), fps, REFERENCE_VIDEO_FPS, max_seconds=MAX_REFERENCE_SECONDS)
    resized = np.empty((len(indices), height, width, 3), dtype=np.uint8)
    for out_i, src_i in enumerate(indices):
        if src_w == width and src_h == height:
            resized[out_i] = frames[src_i]
        else:
            pil = Image.fromarray(frames[src_i], mode="RGB").resize((width, height), Image.Resampling.LANCZOS)
            resized[out_i] = np.asarray(pil)
    padding = (1 - len(resized)) % 4
    if padding:
        resized = np.concatenate((resized, np.repeat(resized[-1:], padding, axis=0)), axis=0)
    return resized


def resample_audio(waveform: torch.Tensor, orig_freq: int, new_freq: int) -> torch.Tensor:
    """Anti-aliased Hann-windowed sinc resampling in bounded chunks (pure PyTorch).

    `waveform`: [C, S] float32 CPU tensor -> [C, S_out] float32 CPU tensor.
    """
    if orig_freq == new_freq:
        return waveform.float().contiguous()
    if orig_freq <= 0 or new_freq <= 0:
        raise ValueError(f"Sample rates must be positive, got {orig_freq} -> {new_freq}")
    channels, length = waveform.shape
    out_len = max(1, int(round(length * float(new_freq) / float(orig_freq))))
    cutoff = min(1.0, float(new_freq) / float(orig_freq))
    half_width = int(math.ceil(_RESAMPLE_WIDTH / cutoff))
    offsets = torch.arange(-half_width + 1, half_width + 1, dtype=torch.long)
    step = float(orig_freq) / float(new_freq)
    out = torch.empty((channels, out_len), dtype=torch.float32)

    for start in range(0, out_len, _RESAMPLE_CHUNK):
        end = min(out_len, start + _RESAMPLE_CHUNK)
        t = torch.arange(start, end, dtype=torch.float64) * step
        center = torch.floor(t).to(torch.long)
        idx = center[:, None] + offsets[None, :]
        valid = (idx >= 0) & (idx < length)
        dt = (t[:, None] - idx.to(torch.float64)) * cutoff
        abs_dt = dt.abs()
        win = torch.where(
            abs_dt < _RESAMPLE_WIDTH,
            0.5 * (1.0 + torch.cos(math.pi * dt / _RESAMPLE_WIDTH)),
            torch.zeros_like(dt),
        )
        kernel = (torch.sinc(dt) * win * cutoff).to(torch.float32)
        kernel = kernel * valid.to(torch.float32)
        denom = kernel.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        kernel = kernel / denom
        gathered = waveform[:, idx.clamp(0, length - 1)]  # [C, chunk, taps]
        out[:, start:end] = (gathered * kernel.unsqueeze(0)).sum(dim=-1)
    return out


def prepare_reference_audio(track: AudioTrack) -> torch.Tensor:
    """[2, S] float32 stereo waveform at 44.1 kHz, <= 30 s, attenuated to at most -31 dB RMS."""
    max_src_samples = max(1, int(math.ceil(MAX_REFERENCE_SECONDS * track.sample_rate)))
    wav = track.waveform[:, :max_src_samples].float()
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] != 2:
        raise ValueError(f"Expected mono or stereo audio, got {wav.shape[0]} channels")
    wav = resample_audio(wav, track.sample_rate, REFERENCE_AUDIO_SAMPLE_RATE)
    max_out_samples = int(round(MAX_REFERENCE_SECONDS * REFERENCE_AUDIO_SAMPLE_RATE))
    if wav.shape[-1] > max_out_samples:
        wav = wav[:, :max_out_samples].contiguous()
    if wav.shape[-1] < 1024:
        raise ValueError(
            f"Reference audio is too short after resampling ({wav.shape[-1]} samples at 44.1 kHz; need >= 1024)"
        )
    if not torch.isfinite(wav).all():
        raise ValueError("Reference audio produced nonfinite samples")
    rms = float(torch.sqrt(torch.mean(wav ** 2)).item())
    if rms > 0.0:
        cap = 10.0 ** (REFERENCE_AUDIO_MAX_DB / 20.0)
        wav = wav * min(1.0, cap / rms)
    return wav.contiguous()
