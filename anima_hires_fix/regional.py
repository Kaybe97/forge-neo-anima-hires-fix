# SPDX-License-Identifier: AGPL-3.0-only
"""Experimental static tile-specific positive conditioning for native Forge tiling."""
from dataclasses import dataclass
import math
from fractions import Fraction
import colorsys
import re

import torch
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Window:
    x: int
    y: int
    w: int
    h: int

    @property
    def box(self):
        return (self.x, self.y, self.x + self.w, self.y + self.h)


@dataclass(frozen=True)
class TilePlan:
    width: int
    height: int
    overlap: int
    windows: tuple[Window, ...]


def _native_plan(h, w, tw, th, overlap):
    # Match native split_bboxes (overlap clamp occurs before image clipping).
    overlap = max(0, min(overlap, min(tw, th) - 4))
    aw, ah = min(tw, w), min(th, h)
    if overlap >= min(aw, ah):
        raise ValueError("Context overlap exceeds a final image dimension; reduce padding")
    cols = math.ceil((w - overlap) / (aw - overlap))
    rows = math.ceil((h - overlap) / (ah - overlap))
    dx = (w - aw) / (cols - 1) if cols > 1 else 0
    dy = (h - ah) / (rows - 1) if rows > 1 else 0
    windows = tuple(Window(min(int(x * dx), w - aw), min(int(y * dy), h - ah), aw, ah)
                    for y in range(rows) for x in range(cols))
    return TilePlan(tw, th, overlap, windows)


def tile_plan(h, w, core, pad, adaptive=False):
    """Choose native tile dimensions under the configured square area budget.

    Adaptive tiles prioritize fewer windows, then less total sampled area.
    Limit each side to 1.5 times the nominal side; use even latent dimensions
    (unless an axis fits entirely) for patch-based models.
    """
    if min(h, w, core) <= 0 or not 0 <= pad < core:
        raise ValueError("Invalid tile dimensions or padding")
    side = core + 2 * pad
    if not adaptive:
        return _native_plan(h, w, side, side, 2 * pad)
    overlap = max(0, min(2 * pad, side - 4, min(h,w) - 4))
    limit = side * 3 // 2
    def candidates(length):
        lo = min(length, max((side + 1)//2, overlap + 4))
        hi = min(length, limit)
        sizes = set(range((lo+1)//2*2, hi+1, 2))
        if lo <= length <= hi:
            sizes.add(length)
        if not sizes:
            sizes.add(hi)
        return [(size, math.ceil((length-overlap)/(size-overlap))) for size in sorted(sizes)]
    best = None
    for tw, cols in candidates(w):
        for th, rows in candidates(h):
            if tw * th > side * side or min(tw,th) <= overlap:
                continue
            count = cols * rows
            # Prefer a balanced rectangle on exact ties.
            score = (count, count * tw * th, abs(tw-th), tw, th)
            if best is None or score < best[0]:
                best = (score, tw, th)
    if best is None:
        # Extremely small/unusual images still use the native square plan
        # with a valid effective overlap, rather than an oversized rectangle.
        return _native_plan(h,w,side,side,overlap)
    return _native_plan(h,w,best[1],best[2],overlap)


def tile_windows(h, w, core, pad, adaptive=False):
    return list(tile_plan(h,w,core,pad,adaptive).windows)


def rectangular_gaussian(width, height, device=None):
    """Forge's Gaussian shape, scaled by each axis independently."""
    var = 0.01
    x = (torch.arange(width, dtype=torch.float32, device=device) - (width - 1)/2) / width
    y = (torch.arange(height, dtype=torch.float32, device=device) - height/2) / height
    return torch.exp(-(y[:,None].square() + x[None,:].square()) / (2*var)) / (2*math.pi*var)


def configure_adaptive_weights(native):
    # Native MixtureOfDiffusers.get_tile_weights calls get_weight(w,h)
    # after allocating self.weights on the correct device. This instance
    # only is modified; no global/native file modifications.
    if not callable(getattr(native, "get_weight", None)):
        raise RuntimeError("Unsupported Forge Mixture of Diffusers weight API for adaptive tiling")
    native.get_weight = lambda w,h: rectangular_gaussian(w,h,native.weights.device)


def split_tags(text):
    """Split top-level commas without breaking emphasis groups or escaped commas."""
    groups = []
    start = 0
    stack = []
    escaped = False
    pairs = {")": "(", "]": "[", ">": "<"}
    for i, ch in enumerate(text):
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch in "([<":
            stack.append(ch)
        elif ch in pairs and stack and stack[-1] == pairs[ch]:
            stack.pop()
        elif ch == "," and not stack:
            groups.append(text[start:i])
            start = i + 1
    groups.append(text[start:])
    return groups


_WEIGHT_SUFFIX = re.compile(r":\s*[-+]?(?:\d+\.?\d*|\.\d+)\s*$")


def _whole_group(text):
    """Return contents of a complete emphasis group, not adjacent groups."""
    if len(text) < 2 or text[0] not in "([":
        return None
    close = ")" if text[0] == "(" else "]"
    if text[-1] != close:
        return None
    depth = 0
    escaped = False
    for i, ch in enumerate(text):
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == text[0]:
            depth += 1
        elif ch == close:
            depth -= 1
            if depth == 0:
                return text[1:-1].strip() if i == len(text)-1 else None
    return None


def tag_key(text):
    text = text.strip()
    while (inner := _whole_group(text)) is not None:
        text = _WEIGHT_SUFFIX.sub("", inner).strip()
    return " ".join(text.replace("_", " ").casefold().split())


def explicit_weight(text):
    """Numeric parenthetical weight means set/replace rather than toggle."""
    text = text.strip()
    while (inner := _whole_group(text)) is not None:
        if text.startswith("(") and _WEIGHT_SUFFIX.search(inner):
            return True
        text = inner
    return False


def parse_blacklists(rules, count):
    blacklists = {}
    for line in rules.splitlines():
        if not line.strip():
            continue
        ids, sep, tags = line.partition(":")
        if not sep or not re.fullmatch(r"\s*\d+(?:\s*,\s*\d+)*\s*", ids):
            raise ValueError("Use one line per assignment: 1,2: tag to toggle, another tag")
        tags = tuple(t.strip() for t in split_tags(tags) if t.strip())
        for index in map(int, ids.split(",")):
            if not 1 <= index <= count:
                raise ValueError(f"Regional tile {index} is outside 1–{count}; refresh the preview")
            if index in blacklists:
                raise ValueError(f"Duplicate assignment for tile {index}")
            blacklists[index] = tags
    return blacklists


def filter_prompt(prompt, excluded):
    """Return the original verbatim when no complete tag matches."""
    keys = {tag_key(t) for t in excluded}
    kept, removed = [], []
    for part in split_tags(prompt):
        if tag_key(part) in keys:
            removed.append(part.strip())
        else:
            kept.append(part)
    if not removed:
        return prompt, []
    return ",".join(kept).strip(" ,"), removed


def effective_weight(text):
    """Exact rational arithmetic for numeric and ordinary emphasis weights."""
    text = text.strip()
    weight = Fraction(1)
    while (inner := _whole_group(text)) is not None:
        numeric = _WEIGHT_SUFFIX.search(inner) if text.startswith("(") else None
        if numeric:
            weight *= Fraction(numeric.group()[1:].strip())
            text = inner[:numeric.start()].strip()
        else:
            weight *= Fraction(11,10) if text.startswith("(") else Fraction(10,11)
            text = inner
    return weight


def edit_prompt(prompt, tags):
    """Return edited prompt, removed tags, additions, and (old,new) weight changes."""
    rules = {}
    for tag in tags:
        tag = tag.strip()
        key = tag_key(tag)
        weighted = explicit_weight(tag)
        if key and (key not in rules or weighted):
            rules[key] = (tag, weighted)
    if not rules:
        return prompt, [], [], []
    kept, removed, added, reweighted = [], [], [], []
    matched = set()
    for part in split_tags(prompt):
        key = tag_key(part)
        if key not in rules:
            kept.append(part)
            continue
        tag, weighted = rules[key]
        if weighted and key not in matched and effective_weight(part) != effective_weight(tag):
            leading = part[:len(part)-len(part.lstrip())]
            trailing = part[len(part.rstrip()):]
            kept.append(leading + tag + trailing)
            reweighted.append((part.strip(), tag))
        else:
            removed.append(part.strip())
        matched.add(key)
    added.extend(tag for key,(tag,_) in rules.items() if key not in matched)
    for tag in added + [new for _,new in reweighted]:
        if re.search(r"\bAND\b|[<>|]", tag) or re.search(r"\[[^\]]*:", tag):
            raise ValueError(f"Regional additions must be static tags, not schedules, AND or extra-network directives: {tag}")
    if not removed and not added and not reweighted:
        return prompt, [], [], []
    filtered = ",".join(kept).strip(" ,")
    if added:
        filtered = ", ".join(part for part in (filtered, ", ".join(added)) if part)
    return filtered, removed, added, reweighted


def toggle_prompt(prompt, tags):
    """Compatibility helper, reports reweights as remove/add pairs."""
    text, removed, added, reweighted = edit_prompt(prompt,tags)
    return text, removed + [old for old,_ in reweighted], added + [new for _,new in reweighted]


def resolve_preview_prompt(prompt, hires_prompt, styles, base_steps, hires_steps):
    """Resolve ordinary UI text/styles/extra networks without a model call."""
    from modules import shared, extra_networks, prompt_parser
    text = hires_prompt if hires_prompt else (prompt or "")
    text = shared.prompt_styles.apply_styles_to_prompt(text, styles or [])
    texts, _ = extra_networks.parse_prompts([text])
    # Scheduling/extensions can depend on the actual generation step count;
    # do not make confident predictions for these non-static prompts.
    if re.search(r"\[[^\]]*[:|]", texts[0]):
        raise ValueError("Preview supports static prompts, not scheduled tag changes")
    indices, flat, _ = prompt_parser.get_multicond_prompt_list(texts)
    if len(indices) != 1 or len(indices[0]) != 1 or indices[0][0][1] != 1:
        raise ValueError("Preview supports one static positive prompt (no AND composition)")
    schedules = prompt_parser.get_learned_conditioning_prompt_schedules(flat, int(base_steps), int(hires_steps or base_steps))
    if len(schedules) != 1 or len(schedules[0]) != 1:
        raise ValueError("Preview supports one static positive prompt (no active schedules)")
    return schedules[0][0][1]


def predict_resolution(width, height, scale, resize_x, resize_y):
    """Use the same processing calculation as Forge's own Hires preview."""
    from modules import processing
    p = processing.StableDiffusionProcessingTxt2Img(
        width=int(width), height=int(height), enable_hr=True, hr_scale=float(scale),
        hr_resize_x=int(resize_x), hr_resize_y=int(resize_y))
    p.calculate_target_resolution()
    factor = int(processing.opt_f)
    # The synchronized latent pass samples after spatial truncation.
    w = (int(p.hr_upscale_to_x) // factor - int(getattr(p, "truncate_x", 0))) * factor
    h = (int(p.hr_upscale_to_y) // factor - int(getattr(p, "truncate_y", 0))) * factor
    return w, h, factor


def tile_color(index):
    rgb = colorsys.hsv_to_rgb(((index - 1) * 0.61803398875 + 0.06) % 1, 0.78, 1)
    return tuple(round(c * 255) for c in rgb)


def preview_map(width, height, core, pad, rules, image=None, factor=8, adaptive=False, prompt=None, inset=True):
    """Offline colored preview of actual overlapping sampling windows."""
    width, height, factor = int(width), int(height), int(factor)
    if not (factor > 0 and width >= factor and height >= factor and width % factor == height % factor == 0):
        raise ValueError(f"Final dimensions must be positive multiples of {factor}")
    plan = tile_plan(height // factor, width // factor, int(core), int(pad), adaptive)
    windows = plan.windows
    try:
        blacklists = parse_blacklists(rules, len(windows))
        error = ""
    except ValueError as exc:
        blacklists = {}
        error = f"Tile edit error: {exc}"
    scale = min(960 / width, 960 / height, 1)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    canvas = image.convert("RGB").resize(size, Image.Resampling.LANCZOS) if image is not None else Image.new("RGB", size, "#303640")
    lines = [f"Predicted final image: {width} × {height} px; {len(windows)} windows; latent factor {factor}"]
    lines.append(f"{'Adaptive rectangular' if adaptive else 'Fixed square'}; tile={plan.width*factor} × {plan.height*factor} px; requested effective overlap={plan.overlap*factor} px")
    lines.append(f"Total sampled area per model evaluation: {sum(win.w*win.h for win in windows)*factor**2/1e6:.2f} MP")
    if error:
        lines.append(error)
    boxes = []
    # First tint each window; then draw outlines and labels above all tints.
    for i, window in enumerate(windows, 1):
        px = tuple(v * factor for v in window.box)
        x0, y0, x1, y1 = [round(v * scale) for v in px]
        color = tile_color(i)
        box = (x0, y0, max(x0, x1 - 1), max(y0, y1 - 1))
        boxes.append((box, color))
        ImageDraw.Draw(canvas, "RGBA").rectangle(box, fill=(*color, 35))
        tags = blacklists.get(i, ())
        if not tags:
            summary = "full Hires prompt"
        elif prompt is None:
            summary = "toggle: " + ", ".join(tags) + " (prompt unavailable)"
        else:
            try:
                _, removed, added, reweighted = edit_prompt(prompt,tags)
                changes = []
                if added:
                    changes.append("Added: " + ", ".join(added))
                if removed:
                    changes.append("Removed: " + ", ".join(removed))
                if reweighted:
                    changes.append("Reweighted: " + ", ".join(f"{old} → {new}" for old,new in reweighted))
                summary = "; ".join(changes) or "full Hires prompt"
            except ValueError as exc:
                summary = f"Edit error: {exc}"
        lines.append(f"Tile {i}: {px} — {summary}")
    draw = ImageDraw.Draw(canvas)
    for i, (box, color) in enumerate(boxes):
        x0,y0,x1,y1 = box
        offset = i % 4 * 2 if inset else 0
        if x1-x0 <= 2*offset or y1-y0 <= 2*offset:
            offset = 0
        draw.rectangle((x0+offset,y0+offset,x1-offset,y1-offset), outline=color, width=2)
    try:
        font = ImageFont.load_default(size=16)
    except TypeError:
        font = ImageFont.load_default()
    for i, (box, color) in enumerate(boxes, 1):
        x0, y0, _, _ = box
        draw.rectangle((x0+3, y0+3, x0+34, y0+24), fill=color)
        ink = "#111827" if sum(c * f for c, f in zip(color, (0.299, 0.587, 0.114))) > 145 else "#ffffff"
        draw.text((x0+7, y0+4), str(i), fill=ink, font=font)
    return canvas, "\n".join(lines)


def prepare_conditioning(p, latents, config, logger):
    """Encode each distinct regional text once, before sampling hooks."""
    if latents.ndim not in (4, 5) or latents.shape[0] != 1:
        raise ValueError("Regional prompting requires image batch size 1")
    sdxl = bool(getattr(p.sd_model, "is_sdxl", False))
    anima = hasattr(p.sd_model, "text_processing_engine_qwen")
    if not ((sdxl and latents.ndim == 4) or
            (anima and latents.ndim == 5 and latents.shape[2] == 1)):
        raise ValueError("Regional prompting supports SDXL (including Illustrious) and single-frame Anima only")
    from modules import processing, prompt_parser, shared, sd_samplers
    if anima and getattr(shared.opts, "anima_do_reference", False):
        raise ValueError("Disable Anima reference conditioning for regional prompting")
    factor = int(processing.opt_f)
    actual = (latents.shape[-1] * factor, latents.shape[-2] * factor)
    expected = ((int(p.hr_upscale_to_x) // factor - int(getattr(p, "truncate_x", 0))) * factor,
                (int(p.hr_upscale_to_y) // factor - int(getattr(p, "truncate_y", 0))) * factor)
    if expected != actual:
        raise ValueError(f"Predicted Hires size {expected} differs from actual final size {actual}; verify Hires settings")
    windows = tile_windows(*latents.shape[-2:], config.tile_core, config.tile_pad, getattr(config, "adaptive_tiling", False))
    blacklists = parse_blacklists(config.region_blacklist, len(windows))
    if not any(blacklists.values()):
        logger("Regional tag edits are empty; retaining the complete Hires prompt")
        return None
    # Refuse scheduled/composable original positive conditioning. Regional
    # replacements use one static positive condition, not weighted AND terms.
    batch = p.hr_c.batch
    if len(batch) != 1 or len(batch[0]) != 1 or batch[0][0].weight != 1 or len(batch[0][0].schedules) != 1:
        raise ValueError("Regional prompting requires a single static original Hires positive prompt")
    baseline = batch[0][0].schedules[0].cond
    if sdxl:
        if not (isinstance(baseline, dict) and set(baseline) == {"crossattn", "vector"}
                and all(isinstance(v, torch.Tensor) for v in baseline.values())
                and baseline["crossattn"].ndim == 2 and baseline["vector"].ndim == 1):
            raise ValueError("Unexpected SDXL conditioning format; expected cross-attention and pooled vector")
    elif not isinstance(baseline, torch.Tensor):
        raise ValueError("Regional prompting requires Anima tensor conditioning")
    # Mirror Forge's static positive-text parsing before filtering. This is
    # the resolved Hires prompt (styles, extra-network extraction, fallback).
    source = prompt_parser.SdConditioning(p.hr_prompts, width=p.hr_upscale_to_x,
        height=p.hr_upscale_to_y, distilled_cfg_scale=p.hr_distilled_cfg)
    _, flat, _ = prompt_parser.get_multicond_prompt_list(source)
    steps = p.hr_second_pass_steps or p.steps
    sampler_config = sd_samplers.find_sampler_config(p.hr_sampler_name or p.sampler_name)
    total_steps = sampler_config.total_steps(steps) if sampler_config else steps
    schedules = prompt_parser.get_learned_conditioning_prompt_schedules(flat, p.firstpass_steps, total_steps)
    if len(schedules) != 1 or len(schedules[0]) != 1:
        raise ValueError("Regional prompting requires a single static original Hires positive prompt")
    original = schedules[0][0][1]
    prompts = {}
    for i, tags in blacklists.items():
        filtered, removed, added, reweighted = edit_prompt(original, tags)
        if removed or added or reweighted:
            prompts[i] = filtered
        if removed:
            logger(f"Regional tile {i}: removed {', '.join(removed)}")
        if added:
            logger(f"Regional tile {i}: added {', '.join(added)}")
        if reweighted:
            logger(f"Regional tile {i}: reweighted " + ", ".join(f"{old} → {new}" for old,new in reweighted))
    if not prompts:
        logger("No regional tag edits; retaining the complete Hires prompt")
        return None
    unique = list(dict.fromkeys(prompts.values()))
    encoded = {}
    if sdxl:
        # Forge encodes each unique static prompt individually; CLIP context
        # lengths can change when a blacklist removes an entire token chunk.
        for text in unique:
            texts = prompt_parser.SdConditioning([text], copy_from=source)
            result = p.sd_model.get_learned_conditioning(texts)
            if not (isinstance(result, dict) and set(result) == set(baseline)
                    and all(isinstance(v, torch.Tensor) and v.shape[0] == 1 for v in result.values())):
                raise ValueError("Unexpected SDXL regional text encoder output")
            cond = {k: v[0].detach().cpu() for k, v in result.items()}
            if (cond["crossattn"].ndim != 2 or cond["crossattn"].shape[1:] != baseline["crossattn"].shape[1:]
                    or cond["vector"].shape != baseline["vector"].shape):
                raise ValueError("SDXL regional conditioning feature dimensions differ from original")
            encoded[text] = cond
    else:
        texts = prompt_parser.SdConditioning(unique, copy_from=source)
        conds = p.sd_model.get_learned_conditioning(texts)
        if len(conds) != len(unique):
            raise RuntimeError("Unexpected regional text encoder output count")
        for text, cond in zip(unique, conds):
            if not isinstance(cond, torch.Tensor) or tuple(cond.shape) != tuple(baseline.shape):
                raise ValueError("Regional prompt conditioning shape differs from original; shorten prompts to the same token context length")
            encoded[text] = cond.detach().cpu()
    for i, window in enumerate(windows, 1):
        coords = tuple(v * factor for v in window.box)
        logger(f"Regional tile {i}/{len(windows)}: {coords}; positive={prompts.get(i, '[original Hires prompt]')!r}")
    p.extra_generation_params.update({
        "Anima Regional Tile Toggles": config.region_blacklist,
        "Anima Regional Enabled": True,
        "Anima Regional Image Size": f"{latents.shape[-1] * factor}x{latents.shape[-2] * factor}",
        "Anima Regional Tile Count": len(windows),
    })
    original_cpu = ({k: v.detach().cpu() for k, v in baseline.items()}
                    if sdxl else baseline.detach().cpu())
    return windows, {i: encoded[t] for i, t in prompts.items()}, original_cpu


def model_fields(cond):
    """Match Forge's compile_conditions mapping to model.apply_model."""
    if isinstance(cond, dict):
        return {"c_crossattn": cond["crossattn"], "y": cond["vector"]}
    return {"c_crossattn": cond}


def single_row_options(options, index, mark, batch):
    """Keep Forge's CFG transformer metadata consistent with a single row."""
    out = dict(options)
    out["cond_or_uncond"] = [mark]
    out["cond_indices"] = [0] if mark == 0 else []
    out["uncond_indices"] = [0] if mark == 1 else []
    if "cond_mark" in out:
        value = out["cond_mark"]
        if not isinstance(value, torch.Tensor) or value.shape[0] != batch:
            raise RuntimeError("Unexpected Forge cond_mark shape during regional CFG split")
        out["cond_mark"] = value[index:index+1]
    if "sigmas" in out and isinstance(out["sigmas"], torch.Tensor) and out["sigmas"].ndim:
        value = out["sigmas"]
        # Forge normally stores the shared single-image timestep, not both
        # CFG rows. Preserve it; slice if a per-row tensor is supplied.
        if value.shape[0] == batch:
            out["sigmas"] = value[index:index+1]
        elif value.shape[0] != 1:
            raise RuntimeError("Unexpected Forge sigma shape during regional CFG split")
    return out


class RegionalWrapper:
    """Delegate native tiling; modify only each assigned positive model row."""
    def __init__(self, native, windows, conds, baseline, shape):
        if not hasattr(native, "batched_bboxes"):
            raise RuntimeError("Unsupported native tiling wrapper")
        self.native = native
        self.windows = windows
        self.conds = {i: model_fields(cond) for i, cond in conds.items()}
        self.baseline = model_fields(baseline)
        self.sdxl = isinstance(baseline, dict)
        self.shape = tuple(shape)
        self._cached = {}

    def __call__(self, model_function, args):
        marks = list(args["cond_or_uncond"])
        x = args["input"]
        if tuple(x.shape[-2:]) != self.shape or len(marks) != x.shape[0] or any(m not in (0, 1) for m in marks):
            raise RuntimeError("Regional prompting received unexpected model batch or latent geometry")
        if "control" in args["c"] or "control_model" in args["c"]:
            raise RuntimeError("Disable ControlNet during Tile Region Prompting")
        positive = [i for i, mark in enumerate(marks) if mark == 0]
        if len(positive) > 1:
            raise RuntimeError("Regional prompting requires one positive conditioning per image")
        if positive:
            contexts = {}
            for field in self.baseline:
                context = args["c"].get(field)
                if not isinstance(context, torch.Tensor) or context.shape[0] != len(marks):
                    raise RuntimeError(f"Missing or invalid regional model conditioning: {field}")
                contexts[field] = context
            key = tuple((field, ctx.device, ctx.dtype) for field, ctx in contexts.items())
            if key not in self._cached:
                self._cached[key] = (
                    {k: v.to(contexts[k]) for k, v in self.baseline.items()},
                    {i: {k: v.to(contexts[k]) for k, v in cond.items()} for i, cond in self.conds.items()})
            originals, regional_conds = self._cached[key]
            for field, original in originals.items():
                context = contexts[field][positive[0]]
                if context.shape != original.shape or not torch.equal(context, original):
                    raise RuntimeError("Original positive conditioning was changed by a schedule or another extension; disable it for regional prompting")
        count = 0

        def per_tile(tile, timestep, **conditions):
            nonlocal count
            groups = self.native.batched_bboxes
            if count >= len(self.windows) or count >= len(groups) or len(groups[count]) != 1:
                raise RuntimeError("Native regional tile count or grouping changed")
            actual = tuple(groups[count][0].box)
            expected = self.windows[count]
            if actual != expected.box or tuple(tile.shape[-2:]) != (expected.h, expected.w):
                raise RuntimeError(f"Native tile geometry changed: expected {expected.box}, got {actual}")
            count += 1
            if not positive or count not in self.conds:
                return model_function(tile, timestep, **conditions)
            row = positive[0]
            replacement = regional_conds[count]
            if any(conditions[k][row].shape != v.shape for k, v in replacement.items()):
                # Only SDXL CLIP sequence length may differ. Rather than pad
                # or truncate the prompt, use its real context length. If
                # positive and negative are batched together, split just
                # this tile's model call and restore the original row order.
                if not self.sdxl or any(
                    (conditions[k][row].shape[1:] != v.shape[1:] or v.ndim != 2)
                    if k == "c_crossattn" else conditions[k][row].shape != v.shape
                    for k, v in replacement.items()):
                    raise RuntimeError("Regional conditioning feature shape changed during native tiling")
                if len(marks) == 1:
                    conditions.update({k: v.unsqueeze(0) for k, v in replacement.items()})
                    return model_function(tile, timestep, **conditions)
                outputs = []
                for j, mark in enumerate(marks):
                    local = {}
                    for k, v in conditions.items():
                        if k == "transformer_options":
                            local[k] = single_row_options(v, j, mark, len(marks))
                        elif isinstance(v, torch.Tensor):
                            if v.ndim and v.shape[0] == len(marks):
                                local[k] = v[j:j+1]
                            else:
                                raise RuntimeError(f"Unexpected tensor condition {k} during regional CFG split")
                        else:
                            local[k] = v
                    if j == row:
                        local.update({k: v.unsqueeze(0) for k, v in replacement.items()})
                    outputs.append(model_function(tile[j:j+1], timestep[j:j+1], **local))
                return torch.cat(outputs, dim=0)
            for k, value in replacement.items():
                c = conditions[k].clone()
                c[row] = value
                conditions[k] = c
            return model_function(tile, timestep, **conditions)

        result = self.native(per_tile, args)
        if count != len(self.windows):
            raise RuntimeError("Native sampler did not evaluate every expected regional tile")
        return result
