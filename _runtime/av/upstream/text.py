# Copyright (c) 2026 SandAI. All Rights Reserved.
# Adapted from MAGI-2 inference/model/text_encoder.py under the root LICENSE.
# Changes: sparse embedding reads, layer-at-a-time streaming of the first 62
# text layers across BF16/FP8/AWQ/GPTQ/GGUF encoders, and on-demand Qwen3.5
# vision encoding with 3D M-RoPE for R2V image/video references.
"""Joint prompt and reference conditioning via Qwen3.5-27B.

For T2V and first-frame I2V, only the 62 text layers stream through the device.
For R2V with image or video references, the Qwen3.5 vision tower embeds each
reference one at a time, is released from VRAM, and the 62 text layers stream
with the exact 3D multimodal RoPE positions.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from functools import partial
import json
import logging
import math
from pathlib import Path

RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
LABEL = "User Prompt:"
AUDIO_PLACEHOLDER = "[音频素材]"
QWEN_VIDEO_FPS = 2.0
QWEN_MAX_VIDEO_FRAMES = 768
FEATURE_LAYER = 61
FEATURE_WIDTH = 5120
MAX_PROMPT_TOKENS = 16384
TRANSFORMERS_VERSION = "5.17.0"
PREFIX = "model.language_model."
VISUAL_PREFIX = "model.visual."


def _find(ids, needle, after=0):
    for index in range(after, len(ids) - len(needle) + 1):
        if ids[index : index + len(needle)] == needle:
            return index
    raise ValueError("Missing MAGI-2 prompt marker. Check the Qwen3.5-27B tokenizer and chat template.")


def _rebuild_prompt_suffix(inputs, tokenizer, prompt):
    """Retokenize '\\n' + prompt after `User Prompt:` so BPE never merges across the delimiter."""
    import torch

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(prompt_ids) > MAX_PROMPT_TOKENS:
        raise ValueError(f"MAGI-2 supports at most {MAX_PROMPT_TOKENS} prompt tokens, got {len(prompt_ids)}")
    ids = inputs["input_ids"][0].tolist()
    label = tokenizer.encode(LABEL, add_special_tokens=False)
    separator = _find(ids, label) + len(label)
    end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
    prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
    delimiter = tokenizer.encode("\n", add_special_tokens=False)
    tail = delimiter + prompt_ids
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if key in inputs:
            old = inputs[key][0].tolist()
            fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
            inputs[key] = torch.tensor([old[:separator] + fill + old[prompt_end:]], dtype=inputs[key].dtype)
    return inputs, separator + len(delimiter)


def _tokens(tokenizer, prompt, groups=()):
    """Preserve the exact prompt whitespace and the chat template's closing tokens (text-only)."""
    import torch

    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prompt_ids = ids(prompt)
    if len(prompt_ids) > MAX_PROMPT_TOKENS:
        raise ValueError(f"MAGI-2 supports at most {MAX_PROMPT_TOKENS} prompt tokens, got {len(prompt_ids)}")
    content = [{"type": "text", "text": RULES}]
    audio_count = 0
    for ordinal, group in enumerate(groups, 1):
        if group.kind != "audio":
            raise ValueError(f"Text-only tokenizer path cannot encode {group.kind!r} reference")
        audio_count += 1
        content.append({"type": "text", "text": f"ref_{ordinal} / audio_{audio_count}: "})
        content.append({"type": "text", "text": AUDIO_PLACEHOLDER})
        content.append({"type": "text", "text": "\n"})
    content.append({"type": "text", "text": LABEL + "\n" + prompt})
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt",
    )["input_ids"][0].tolist()
    label = ids(LABEL)
    start = next((i + len(label) for i in range(len(chat)) if chat[i:i + len(label)] == label), None)
    if start is None:
        raise ValueError("Missing MAGI-2 prompt marker. Check the Qwen3.5-27B tokenizer and chat template.")
    end_token = tokenizer.convert_tokens_to_ids("<|im_end|>")
    end = next((i for i in range(len(chat) - 1, start - 1, -1) if chat[i] == end_token), len(chat))
    # Tokenizing the delimiter and prompt together can merge the first BPE token.
    prefix = chat[:start] + ids("\n")
    return torch.tensor([prefix + prompt_ids + chat[end:]], dtype=torch.long, device="cpu"), len(prefix)


def _size_value(size, name):
    value = getattr(size, name, None)
    return int(value if value is not None else size[name])


def _qwen_video_frames(frames_arr, src_fps, processor):
    """Sample up to 30 s of an in-memory video at up to 2 fps and Qwen's smart_resize size."""
    from PIL import Image
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    from .references import MAX_REFERENCE_SECONDS, sample_frame_indices

    src_h, src_w = int(frames_arr.shape[1]), int(frames_arr.shape[2])
    seconds = min(len(frames_arr) / float(src_fps), MAX_REFERENCE_SECONDS)
    if not seconds or not math.isfinite(seconds):
        raise ValueError("Reference video duration must be positive and finite")
    visual = processor.video_processor
    max_frames = min(QWEN_MAX_VIDEO_FRAMES, visual.max_frames)
    fps = min(QWEN_VIDEO_FPS, (max_frames - 1) / seconds)
    height, width = smart_resize(
        num_frames=max(2, min(max_frames, math.ceil(seconds * fps))),
        height=src_h,
        width=src_w,
        temporal_factor=visual.temporal_patch_size,
        factor=visual.patch_size * visual.merge_size,
        min_pixels=_size_value(visual.size, "shortest_edge"),
        max_pixels=_size_value(visual.size, "longest_edge"),
    )
    indices = sample_frame_indices(
        len(frames_arr), src_fps, fps, max_seconds=MAX_REFERENCE_SECONDS, max_frames=max_frames
    )
    pil_frames = [
        Image.fromarray(frames_arr[i], mode="RGB").resize((width, height), Image.Resampling.LANCZOS)
        for i in indices
    ]
    if len(pil_frames) == 1:
        pil_frames.append(pil_frames[0].copy())
    return pil_frames, fps


def _multimodal_inputs(processor, prompt, groups):
    """Processor tensors of the joint multimodal message and the index of the first prompt token."""
    from PIL import Image
    from transformers.video_utils import VideoMetadata

    # Validate prompt token limit upfront before running heavy image/video preprocessing.
    prompt_ids = processor.tokenizer.encode(prompt, add_special_tokens=False)
    if len(prompt_ids) > MAX_PROMPT_TOKENS:
        raise ValueError(f"MAGI-2 supports at most {MAX_PROMPT_TOKENS} prompt tokens, got {len(prompt_ids)}")

    content = [{"type": "text", "text": RULES}]
    counts = {"image": 0, "video": 0, "audio": 0}
    metadata = []
    for ordinal, group in enumerate(groups, 1):
        kind = group.kind
        counts[kind] += 1
        name = {"image": "figure", "video": "video", "audio": "audio"}[kind]
        content.append({"type": "text", "text": f"ref_{ordinal} / {name}_{counts[kind]}: "})
        if kind == "image":
            content.append({"type": "image", "image": Image.fromarray(group.image, mode="RGB")})
        elif kind == "video":
            frames, fps = _qwen_video_frames(group.video_frames, group.video_fps, processor)
            content.append({"type": "video", "video": frames})
            w, h = frames[0].size
            metadata.append(
                VideoMetadata(
                    total_num_frames=len(frames),
                    fps=fps,
                    width=w,
                    height=h,
                    duration=len(frames) / fps,
                    frames_indices=list(range(len(frames))),
                )
            )
        else:
            content.append({"type": "text", "text": AUDIO_PLACEHOLDER})
        content.append({"type": "text", "text": "\n"})
    content.append({"type": "text", "text": LABEL + "\n" + prompt})

    options = {"cap_pixels_per_frame": False}
    if metadata:
        options.update(video_metadata=metadata, fps=QWEN_VIDEO_FPS)
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs=options,
    )
    return _rebuild_prompt_suffix(inputs, processor.tokenizer, prompt)


def _visual_weight_map(folder):
    """Return `(prefix, weight_map)` for `model.visual.*` tensors in `folder`, or None if unavailable."""
    from safetensors import safe_open

    folder = Path(folder)
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        try:
            full_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        for prefix in (VISUAL_PREFIX, "visual."):
            subset = {k: v for k, v in full_map.items() if k.startswith(prefix)}
            if not subset:
                continue
            if any(k.endswith(".qweight") for k in subset):
                return None
            for name in set(subset.values()):
                if (Path(name).name != name or "\\" in name or not name.endswith(".safetensors")
                        or not (folder / name).is_file()):
                    return None
            return prefix, subset
        return None
    single = folder / "model.safetensors"
    if single.is_file():
        try:
            with safe_open(single, framework="pt", device="cpu") as f:
                keys = list(f.keys())
        except OSError:
            return None
        for prefix in (VISUAL_PREFIX, "visual."):
            subset = {k: single.name for k in keys if k.startswith(prefix)}
            if subset and not any(k.endswith(".qweight") for k in subset):
                return prefix, subset
    return None


def _is_vision_dir(folder, *, need_video=False, check_qwen_size=True):
    folder = Path(folder)
    cfg_path = folder / "config.json"
    if not cfg_path.is_file() or not (folder / "preprocessor_config.json").is_file():
        return False
    if need_video and not (folder / "video_preprocessor_config.json").is_file():
        return False
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(raw.get("vision_config"), dict):
        return False
    if check_qwen_size:
        text_cfg = raw.get("text_config", raw)
        if (text_cfg.get("model_type") not in {"qwen3_5_text", "qwen3_5"}
                or text_cfg.get("num_hidden_layers") != 64 or text_cfg.get("hidden_size") != FEATURE_WIDTH):
            return False
    return _visual_weight_map(folder) is not None


def vision_directory(path, roots=(), *, need_video=False, check_qwen_size=True):
    """Locate Qwen3.5-27B vision weights and processor configs.

    Prefers the selected text encoder folder when it already includes `model.visual`
    and processor JSONs; otherwise searches `qwen35-vision/`, `text_encoder/`, and
    root directories across `[path.parent, *roots]`.
    """
    from . import encoders

    path = Path(path)
    vision_folder = getattr(encoders, "VISION_FOLDER", "qwen35-vision")
    candidates = []
    if path.is_dir():
        candidates.append(path)
    search_roots = [path.parent if path.is_file() else path, *(Path(r) for r in roots)]
    if path.is_file() and path.parent.parent != path.parent:
        search_roots.append(path.parent.parent)
    for root in search_roots:
        candidates.extend((root / vision_folder, root / "text_encoder", root))

    seen = set()
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved in seen or not cand.is_dir():
            continue
        seen.add(resolved)
        if _is_vision_dir(cand, need_video=need_video, check_qwen_size=check_qwen_size):
            return cand

    raise FileNotFoundError(
        f"MAGI-2 R2V with image or video references needs Qwen3.5-27B vision weights and processor files. "
        f"Install {vision_folder}/ under models/magi2/ or select a complete "
        f"Qwen3.5-27B text_encoder folder containing model.visual weights and preprocessor_config.json."
    )


def _load_processor(vision_dir, tokenizer_dir):
    from transformers import AutoImageProcessor, AutoProcessor, AutoTokenizer

    vision_dir = Path(vision_dir)
    if (vision_dir / "tokenizer.json").is_file() and (vision_dir / "tokenizer_config.json").is_file():
        return AutoProcessor.from_pretrained(vision_dir, local_files_only=True, trust_remote_code=False)
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, trust_remote_code=False)
    image_processor = AutoImageProcessor.from_pretrained(vision_dir, local_files_only=True, trust_remote_code=False)
    video_processor = None
    if (vision_dir / "video_preprocessor_config.json").is_file():
        from transformers import AutoVideoProcessor
        video_processor = AutoVideoProcessor.from_pretrained(vision_dir, local_files_only=True, trust_remote_code=False)
    return Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
        chat_template=getattr(tokenizer, "chat_template", None),
    )


def _load_vision_model(vision_dir, full_config, device):
    """Load only `model.visual.*` parameters from safetensors into Qwen3_5VisionModel."""
    import torch
    from safetensors import safe_open
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel, Qwen3_5VisionRotaryEmbedding

    found = _visual_weight_map(vision_dir)
    if found is None:
        raise FileNotFoundError(f"Missing Qwen3.5 vision weights in {vision_dir}")
    prefix, weight_map = found
    vision_dir = Path(vision_dir)

    full_config.vision_config._attn_implementation = "sdpa"
    with torch.device("meta"):
        visual = Qwen3_5VisionModel(full_config.vision_config)
    visual.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(full_config.vision_config).to(device=device)

    state = {}
    with ExitStack() as stack:
        opened = {}

        def read(key):
            shard = weight_map.get(key)
            if not shard:
                raise ValueError(f"Missing Qwen3.5 vision tensor {key} in {vision_dir}")
            path = vision_dir / shard
            if path not in opened:
                opened[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            return opened[path].get_tensor(key)

        for key, param in visual.state_dict().items():
            full_key = prefix + key
            tensor = read(full_key)
            if tensor.shape != param.shape:
                raise ValueError(f"{full_key} has shape {tuple(tensor.shape)}, expected {tuple(param.shape)}")
            if tensor.dtype == torch.float8_e4m3fn:
                from .qwen_packed import _decode as decode_fp8
                scale = read(full_key + "_scale_inv")
                state[key] = decode_fp8(tensor, scale, full_key, device)
            elif tensor.dtype in (torch.float32, torch.bfloat16, torch.float16):
                state[key] = tensor.to(device=device, dtype=torch.bfloat16)
            else:
                raise ValueError(f"Unsupported Qwen3.5 vision tensor dtype {tensor.dtype} for {full_key}")

    visual.load_state_dict(state, strict=True, assign=True)
    return visual.eval().requires_grad_(False)


def _embed_multimodal(full_config, visual, weights, inputs, device, interrupt):
    """Embed token IDs and replace visual placeholders one image/video at a time; return (embeds, 3D positions)."""
    import torch
    from transformers import Qwen3_5Model

    ids = inputs["input_ids"]
    embeds = weights.embeddings(ids, device)
    for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
        if key not in inputs:
            continue
        grid_thw = inputs[f"{kind}_grid_thw"]
        token_id = getattr(full_config, f"{kind}_token_id")
        slots = (
            (ids[0] == token_id)
            .nonzero()
            .squeeze(1)
            .split((grid_thw.prod(-1) // visual.spatial_merge_size**2).tolist())
        )
        for pixels, grid, at in zip(inputs[key].split(grid_thw.prod(-1).tolist()), grid_thw.split(1), slots):
            interrupt()
            vision_out = visual(
                pixels.to(device=device, dtype=torch.bfloat16),
                grid_thw=grid.to(device),
                return_dict=True,
            )
            embeds[0, at.to(device)] = vision_out.pooler_output.to(embeds.dtype)
            del vision_out

    with torch.device("meta"):
        meta_model = Qwen3_5Model(full_config)
    positions = meta_model.compute_3d_position_ids(
        input_ids=ids.to(device),
        inputs_embeds=embeds,
        image_grid_thw=inputs["image_grid_thw"].to(device) if "image_grid_thw" in inputs else None,
        video_grid_thw=inputs["video_grid_thw"].to(device) if "video_grid_thw" in inputs else None,
        attention_mask=inputs["attention_mask"].to(device),
        mm_token_type_ids=inputs["mm_token_type_ids"].to(device) if "mm_token_type_ids" in inputs else None,
    )
    del meta_model
    return embeds, positions


class _Weights:
    """Map only the files containing the requested decoder layer's parameters."""

    def __init__(self, path):
        from safetensors import safe_open

        self.path = Path(path)
        index = self.path / "model.safetensors.index.json"
        if index.is_file():
            self.files = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        else:
            single = self.path / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"Missing Qwen3.5-27B safetensors and index in {self.path}")
            with safe_open(single, framework="pt", device="cpu") as f:
                self.files = {key: single.name for key in f.keys()}

    def file(self, key):
        name = self.files.get(key)
        if not name or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Expected a local Qwen3.5-27B safetensors shard for {key}")
        return self.path / name

    def embeddings(self, token_ids, device):
        import torch
        from safetensors import safe_open

        key = PREFIX + "embed_tokens.weight"
        # CPU safetensors views are memory-mapped. Only the indexed rows are
        # materialized and transferred, even for the 2.5 GB embedding table.
        with safe_open(self.file(key), framework="pt", device="cpu") as f:
            table = f.get_tensor(key)
            rows = table.index_select(0, token_ids.flatten())
        return rows.unsqueeze(0).to(device=device, dtype=torch.bfloat16)

    def layer(self, i, module, device):
        import torch
        from safetensors import safe_open

        prefix = f"{PREFIX}layers.{i}."
        by_file = defaultdict(list)
        for key in module.state_dict():
            by_file[self.file(prefix + key)].append(key)
        state = {}
        for file, keys in by_file.items():
            with safe_open(file, framework="pt", device="cpu") as f:
                for key in keys:
                    state[key] = f.get_tensor(prefix + key).to(device=device, dtype=torch.bfloat16)
        module.load_state_dict(state, strict=True, assign=True)


def _stream(config, weights, token_ids, start, device, interrupt, feature_layer=FEATURE_LAYER, progress=None,
            *, inputs_embeds=None, position_ids=None, attention_mask=None):
    """Read, evaluate and release each decoder block on the selected device."""
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5TextRotaryEmbedding

    def load(index, layer, args):
        interrupt()
        weights.layer(index, layer, device)
        if progress:
            progress(index + 1, feature_layer + 1)

    def release(layer, args, output):
        layer.to_empty(device="meta")

    with torch.inference_mode():
        config._attn_implementation = "sdpa"
        with torch.device("meta"):
            model = Qwen3_5TextModel(config)
        # Layer 61's *output* is MAGI-2's hidden_states[-3]. Stop before
        # layers 62 and 63 and omit Qwen's final normalization.
        model.layers = model.layers[:feature_layer + 1]
        model.norm = torch.nn.Identity()
        model.rotary_emb = Qwen3_5TextRotaryEmbedding(config).to(device=device)
        model.eval().requires_grad_(False)
        for i, layer in enumerate(model.layers):
            layer.register_forward_pre_hook(partial(load, i))
            layer.register_forward_hook(release, always_call=True)
        embeds = weights.embeddings(token_ids, device) if inputs_embeds is None else inputs_embeds
        mask = torch.ones_like(token_ids, device=device) if attention_mask is None else attention_mask
        kwargs = {}
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        hidden = model(
            inputs_embeds=embeds,
            attention_mask=mask,
            use_cache=False, return_dict=True,
            **kwargs,
        ).last_hidden_state
        feature = hidden[0, start:].to(device="cpu", dtype=torch.bfloat16, copy=True)
        if not torch.isfinite(feature).all():
            raise ValueError("Qwen3.5-27B returned nonfinite MAGI-2 text features")
        return feature


def _reader(path, config):
    from .encoders import config_for

    if path.suffix.lower() == ".gguf" and path.is_file():
        from .qwen_gguf import GGUFWeights
        return GGUFWeights(path, config)
    quant = config_for(path)
    method = quant.get("quant_method")
    if method == "fp8":
        from .qwen_packed import PackedWeights
        return PackedWeights(path, quant)
    if method in {"awq", "gptq"}:
        from .qwen_int4 import Int4Weights
        return Int4Weights(path, quant)
    return _Weights(path)


def encode_text(path, prompt, device, interrupt=lambda: None, *, progress=None, roots=(), references=None, tokenizer_path=None):
    """Return CPU bfloat16 conditioning [tokens, 5120] from Qwen3.5-27B.

    When `references` (a ReferenceBundle) is supplied, Qwen3.5 sees all ordered
    reference slots (`ref_1`, `ref_2`, ...) including visual embeddings for image
    and video references and text placeholders for standalone audio references.
    """
    import torch
    from .encoders import check_files, tokenizer_directory, config_for

    interrupt()
    try:
        import transformers
        from transformers import AutoTokenizer, Qwen3_5Config, Qwen3_5TextConfig
    except ImportError as exc:
        raise RuntimeError(f"Install transformers=={TRANSFORMERS_VERSION} in the ComfyUI environment.") from exc
    if transformers.__version__ != TRANSFORMERS_VERSION:
        logging.getLogger(__name__).warning("Using transformers %s. MAGI-2 was tested with %s.",
                                            transformers.__version__, TRANSFORMERS_VERSION)
    path = Path(path)
    check_files(path)

    groups = ()
    has_visual = False
    has_video = False
    if references is not None:
        from .references import ReferenceBundle, check_limits, normalize_prompt_aliases

        if not isinstance(references, ReferenceBundle):
            raise TypeError(f"Expected MAGI2_REFERENCES bundle, got {type(references).__name__}")
        check_limits(references.groups)
        groups = references.groups
        if groups:
            prompt = normalize_prompt_aliases(prompt)
            has_visual = references.has_visual
            has_video = references.has_video

    if not has_visual:
        assets = tokenizer_directory(path, roots) if tokenizer_path is None else tokenizer_path
        config_for(assets)
        config = Qwen3_5TextConfig.from_pretrained(assets, local_files_only=True)
        weights = _reader(path, config)
        logging.getLogger(__name__).info("MAGI-2 text encoder %s (%s)", path.name, type(weights).__name__)
        tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True, trust_remote_code=False)
        token_ids, start = _tokens(tokenizer, prompt, groups)
        del tokenizer
        return _stream(config, weights, token_ids, start, device, interrupt, progress=progress)

    vision_dir = vision_directory(path, roots, need_video=has_video)
    full_config = Qwen3_5Config.from_pretrained(vision_dir, local_files_only=True)
    text_config = full_config.text_config
    if text_config.num_hidden_layers != 64 or text_config.hidden_size != FEATURE_WIDTH:
        raise ValueError("MAGI-2 requires Qwen3.5-27B (64 decoder layers of width 5120)")
    weights = _reader(path, text_config)
    logging.getLogger(__name__).info(
        "MAGI-2 multimodal text encoder %s (%s) with vision from %s",
        path.name, type(weights).__name__, vision_dir.name,
    )
    tokenizer_dir = vision_dir if (vision_dir / "tokenizer.json").is_file() else tokenizer_directory(path, roots)
    processor = _load_processor(vision_dir, tokenizer_dir)
    inputs, start = _multimodal_inputs(processor, prompt, groups)
    del processor

    with torch.inference_mode():
        visual = _load_vision_model(vision_dir, full_config, device)
        try:
            embeds, positions = _embed_multimodal(full_config, visual, weights, inputs, device, interrupt)
        finally:
            del visual
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()

    mask = inputs["attention_mask"].to(device)
    token_ids = inputs["input_ids"]
    del inputs
    return _stream(
        text_config, weights, token_ids, start, device, interrupt, progress=progress,
        inputs_embeds=embeds, position_ids=positions, attention_mask=mask,
    )
