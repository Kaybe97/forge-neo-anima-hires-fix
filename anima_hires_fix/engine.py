# SPDX-License-Identifier: AGPL-3.0-only
"""Anima Hires Fix second-pass extension for Forge Neo.

This implementation adapts upstream Hires Fix processing; see NOTICE.md.
Forge Neo's core files are not changed.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import wraps
import inspect
import math

import numpy as np
import torch
from PIL import Image

from modules import devices, extra_networks, images, processing, rng, sd_samplers, shared
from modules.sd_models import apply_token_merging
from modules.sd_samplers_common import approximation_indexes, decode_first_stage, images_tensor_to_samples
from .noise import (CORRELATED_MODES, compensated_correlation, guide_noise,
    ANIMA_CORRELATION_MULTIPLIER_DEFAULT, ANIMA_SCALE_MULTIPLIER_DEFAULT,
    ANIMA_CORRELATION_MULTIPLIER_KEY, ANIMA_SCALE_MULTIPLIER_KEY)
from .regional import RegionalWrapper, prepare_conditioning, tile_plan, configure_adaptive_weights

_TAG = "[Anima Hires Fix]"
SYNC_MODES = ("Synchronized (Mixture of Diffusers)", "Synchronized (MultiDiffusion)")


@dataclass(frozen=True)
class Options:
    enabled: bool = False
    selection: str = "Auto (Anima filename)"
    tile_core: int = 96
    tile_pad: int = 32
    dynamic_normalize: bool = False
    mode: str = "Synchronized (Mixture of Diffusers)"
    noise_mode: str = "Standard"
    noise_correlation: float = 0.15
    noise_suppression: float = 0.5
    noise_scale: float = 2.0
    noise_normalize: bool = True
    noise_compensate: bool = False
    region_enabled: bool = False
    region_blacklist: str = ""
    adaptive_tiling: bool = False


def _effective_correlation(p, config):
    correlation = config.noise_correlation
    if not config.noise_compensate or config.noise_mode not in CORRELATED_MODES or correlation == 0:
        return correlation
    # Forge Neo 2.34 KDiffusionSampler.sample_img2img uses precisely this
    # schedule slice and passes its first sigma to predictor.noise_scaling.
    # Preview deterministic schedules only; never invoke a custom override
    # twice or guess sigma from the nominal denoising strength.
    try:
        from modules.sd_samplers_common import setup_img2img_steps
        predictor = p.sampler.model_wrap.predictor
        if getattr(predictor, "prediction_type", None) != "const":
            raise ValueError("requires a flow/const predictor")
        if getattr(p, "sampler_noise_scheduler_override", None):
            raise ValueError("custom scheduler override")
        if getattr(shared.opts, "img2img_extra_noise", 0):
            raise ValueError("Forge extra noise is enabled")
        steps, t_enc = setup_img2img_steps(p, p.hr_second_pass_steps or p.steps)
        sigmas = p.sampler.get_sigmas(p, steps)
        sigma = float(sigmas[steps - t_enc - 1:].flatten()[0].item())
        effective = compensated_correlation(correlation, sigma)
    except (AttributeError, ImportError, TypeError, ValueError, IndexError, RuntimeError) as exc:
        say(f"Noise compensation skipped: {exc}")
        p.extra_generation_params["Anima Noise Compensation Status"] = "Skipped"
        return correlation
    p.extra_generation_params["Anima Noise Start Sigma"] = sigma
    p.extra_generation_params["Anima Noise Effective Correlation"] = effective
    p.extra_generation_params["Anima Noise Compensation Status"] = "Applied"
    say(f"Noise compensation: start sigma={sigma:.4f}, correlation={correlation:.4f} -> {effective:.4f}")
    return effective


def _preset_noise_config(p, config):
    """Apply settings once to the requested values, not to the saved preset."""
    preset = getattr(shared.opts, "forge_preset", None)
    if config.noise_mode == "Standard" or not isinstance(preset, str) or preset.casefold() != "anima":
        return config

    if not (0 <= config.noise_correlation <= 1 and 0.5 <= config.noise_scale <= 8):
        raise ValueError("Noise guidance parameters out of range")
    correlation_multiplier = float(getattr(shared.opts, ANIMA_CORRELATION_MULTIPLIER_KEY,
                                          ANIMA_CORRELATION_MULTIPLIER_DEFAULT))
    scale_multiplier = float(getattr(shared.opts, ANIMA_SCALE_MULTIPLIER_KEY,
                                    ANIMA_SCALE_MULTIPLIER_DEFAULT))
    if not (math.isfinite(correlation_multiplier) and 0 <= correlation_multiplier <= 2
            and math.isfinite(scale_multiplier) and 0.05 <= scale_multiplier <= 2):
        raise ValueError("Invalid Anima preset noise multipliers; check Settings → Anima Hires Fix")

    # Respect the underlying algorithms' supported parameter ranges. In
    # particular, a small Gaussian multiplier must not produce zero sigma.
    correlation = min(1.0, config.noise_correlation * correlation_multiplier)
    scale = max(0.5, min(8.0, config.noise_scale * scale_multiplier))
    p.extra_generation_params.update({
        "Anima Noise Correlation Multiplier": correlation_multiplier,
        "Anima Noise Gaussian Scale Multiplier": scale_multiplier,
        "Anima Noise Effective Correlation": correlation,
        "Anima Noise Effective Scale": scale,
    })
    say(f"Anima preset noise: correlation {config.noise_correlation:g} × {correlation_multiplier:g} -> {correlation:g}; "
        f"Gaussian scale {config.noise_scale:g} × {scale_multiplier:g} -> {scale:g}")
    return replace(config, noise_correlation=correlation, noise_scale=scale)


def _guided(p, noise, latent, config):
    config = _preset_noise_config(p, config)
    return guide_noise(noise, latent, config.noise_mode, _effective_correlation(p, config),
                       config.noise_suppression, config.noise_scale, config.noise_normalize)


def say(message):
    print(f"{_TAG} {message}", flush=True)


def _should_apply(p, opts):
    # Explicit opt-in applies to the currently selected checkpoint.
    # Keep the deprecated selection field only for old positional callers.
    return bool(opts and opts.enabled and getattr(p, "enable_hr", False))


def _normalize_decoded(decoded, dynamic=False):
    if not isinstance(decoded, torch.Tensor):
        raise TypeError("Expected Forge's decoded_samples tensor; got " + str(type(decoded)))
    if decoded.ndim == 5:
        # Decode commonly produces N,C,1,H,W or N,1,C,H,W.
        if decoded.shape[2] == 1:
            decoded = decoded[:, :, 0]
        elif decoded.shape[1] == 1:
            decoded = decoded[:, 0]
        else:
            raise ValueError("Pixel Hires Fix does not support multi-frame VAE output")
    if decoded.ndim != 4 or decoded.shape[1] not in (3, 4):
        raise ValueError(f"Unexpected decoded pixel tensor shape: {tuple(decoded.shape)}")
    decoded = decoded.float().clamp(0, 1)
    if dynamic:
        # Upstream has already remapped [-1,+1] to [0,1]. This is an optional
        # second stretch, not a substitute for the original VAE normalization.
        lo = decoded.amin(dim=(1, 2, 3), keepdim=True)
        hi = decoded.amax(dim=(1, 2, 3), keepdim=True)
        decoded = ((decoded - lo) / (hi - lo).clamp_min(1e-8)).clamp(0, 1)
    return decoded


def _crop_spatial(latents, truncate_y, truncate_x):
    if latents.ndim not in (4, 5):
        raise ValueError(f"Hires Fix expected 4D/5D latents, got {tuple(latents.shape)}")
    h, w = latents.shape[-2:]
    ty, tx = int(truncate_y), int(truncate_x)
    if ty < 0 or tx < 0 or ty >= h or tx >= w:
        raise ValueError(f"Invalid truncation {ty}x{tx} for {h}x{w}")
    return latents[..., ty // 2 : h - (ty + 1) // 2,
                   tx // 2 : w - (tx + 1) // 2]


def _check_interrupt():
    return shared.state.interrupted or shared.state.skipped


def synchronized_second_pass(p, latents, image_conditioning, seeds, subseeds, config):
    """One global img2img sampler with native per-denoiser-step tile fusion.

    This deliberately reuses Forge Neo's bundled MultiDiffusion implementation.
    Its UNet-function wrapper tiles the model evaluation *inside* the sampler
    loop; it does not run independently completed img2img processes.
    """
    if config.mode not in SYNC_MODES:
        raise ValueError(f"Unsupported Anima Hires Fix mode: {config.mode}")
    if latents.ndim not in (4, 5) or (latents.ndim == 5 and latents.shape[2] != 1):
        raise ValueError("Synchronized mode supports NCHW and singleton-frame NCTHW only")
    if len(seeds) != latents.shape[0]:
        raise ValueError("Seed count does not match latent batch")
    if config.tile_pad >= config.tile_core:
        raise ValueError("Padding must be less than the core size")
    if not hasattr(p.sampler, "model_wrap_cfg"):
        raise RuntimeError("Synchronized mode requires a Forge K-diffusion-compatible sampler")

    regional = prepare_conditioning(p, latents, config, say) if config.region_enabled else None

    # One full-frame noise field + one sampler invocation means ER SDE, Euler a,
    # etc. continue requesting *full-sized* stochastic noise from p.rng.
    noise = p.rng.next()
    if tuple(noise.shape) != tuple(latents.shape):
        raise RuntimeError(f"Full latent noise {tuple(noise.shape)} != {tuple(latents.shape)}")
    noise = _guided(p, noise, latents, config)
    if p.scripts is not None:
        p.scripts.process_before_every_sampling(
            p=p, x=latents, noise=noise, c=p.hr_c, uc=p.hr_uc
        )
    if p.modified_noise is not None:
        noise = p.modified_noise
        p.modified_noise = None
        if tuple(noise.shape) != tuple(latents.shape):
            raise RuntimeError("Another extension supplied noise with incorrect full-image dimensions")

    # Tile width includes the context on both sides; adjacent windows overlap.
    # Native MultiDiffusion receives *pixel*, not latent dimensions.
    try:
        from lib_multidiffusion.tiled_diffusion import TiledDiffusion
    except ImportError as exc:
        raise RuntimeError(
            "Forge Neo's bundled MultiDiffusion library is missing. "
            "Update the Forge Neo installation."
        ) from exc
    from modules import processing
    factor = int(processing.opt_f)
    if config.adaptive_tiling:
        plan = tile_plan(*latents.shape[-2:], config.tile_core, config.tile_pad, True)
        tile_width, tile_height, overlap = plan.width * factor, plan.height * factor, plan.overlap * factor
    else:
        tile_width = tile_height = (config.tile_core + 2 * config.tile_pad) * factor
        overlap = 2 * config.tile_pad * factor
    method = ("Mixture of Diffusers" if config.mode == "Synchronized (Mixture of Diffusers)"
              else "MultiDiffusion")

    unet = p.sd_model.forge_objects.unet
    if getattr(unet, "model_options", {}).get("tiled_diffusion"):
        raise RuntimeError("Another tiled diffusion wrapper is already active; disable it first")

    if regional is not None:
        options = getattr(unet, "model_options", {})
        if options.get("model_function_wrapper") or options.get("conditioning_modifiers"):
            raise RuntimeError("Disable other model or conditioning wrappers for Tile Region Prompting")
        if getattr(unet, "controlnet_linked_list", None) is not None:
            raise RuntimeError("Disable ControlNet for Tile Region Prompting")
        from backend.args import dynamic_args
        if getattr(dynamic_args, "ACTIVE_LLLITE_DIT", None):
            raise RuntimeError("Disable LLLite for Tile Region Prompting")

    p.extra_generation_params["Anima Hires Fix Synced Method"] = method
    p.extra_generation_params["Anima Hires Fix Synced Tile Size"] = tile_width if not config.adaptive_tiling else f"{tile_width}x{tile_height}"
    if config.adaptive_tiling:
        p.extra_generation_params["Anima Hires Fix Adaptive Tiling"] = True
        p.extra_generation_params["Anima Hires Fix Synced Tile Count"] = len(plan.windows)
    p.extra_generation_params["Anima Hires Fix Synced Overlap"] = overlap
    say(f"Synchronized: {method}; {tuple(latents.shape)}; "
        f"tile={tile_width}x{tile_height}px overlap={overlap}px, single full-frame sampler")
    try:
        # Importantly, this happens AFTER process_before_every_sampling hooks,
        # so standard ControlNet/LLLite patches can be applied first.
        p.sd_model.forge_objects.unet = TiledDiffusion.apply(
            p.sd_model.forge_objects.unet,
            method, tile_width, tile_height, overlap, 1
        )
        if config.adaptive_tiling and method == "Mixture of Diffusers":
            configure_adaptive_weights(p.sd_model.forge_objects.unet.model_options.get("model_function_wrapper"))
        if regional is not None:
            patched = p.sd_model.forge_objects.unet
            native = patched.model_options.get("model_function_wrapper")
            windows, conds, baseline = regional
            patched.set_model_unet_function_wrapper(
                RegionalWrapper(native, windows, conds, baseline, latents.shape[-2:]))
        result = p.sampler.sample_img2img(
            p, latents.to(device=shared.device), noise.to(device=shared.device),
            p.hr_c, p.hr_uc,
            steps=p.hr_second_pass_steps or p.steps,
            image_conditioning=image_conditioning,
        )
        if tuple(result.shape) != tuple(latents.shape):
            raise RuntimeError("Synchronized sampler returned an unexpected latent shape")
        if not torch.isfinite(result).all().item():
            raise RuntimeError("Non-finite values in synchronized sampler result")
        return result
    finally:
        # Even when the sampler aborts, don't leave an active tiled model patch.
        p.sd_model.forge_objects.unet = unet


def _set_hires_shift(p):
    """Set the Hires shift with both old and new Forge Neo model APIs.

    ForgeDiffusionEngine.set_shift was changed from (shift, width, height)
    to (shift). A few model-specific implementations still accept image
    dimensions, so preserve them when supported.
    """
    setter = p.sd_model.set_shift
    params = inspect.signature(setter).parameters
    kwargs = {"shift": p.hr_distilled_cfg}
    if "width" in params:
        kwargs["width"] = p.hr_upscale_to_x
    if "height" in params:
        kwargs["height"] = p.hr_upscale_to_y
    return setter(**kwargs)


def replacement_sample_hr_pass(p, samples, decoded_samples,
                               seeds, subseeds, subseed_strength, prompts, config):
    """Full pixel/latent preprocessing + tiled Hires Fix + standard Forge decode."""
    if _check_interrupt():
        return samples

    if config.mode not in SYNC_MODES:
        raise ValueError(f"Unsupported Anima Hires Fix mode: {config.mode}")
    p.is_hr_pass = True
    try:
        devices.torch_gc()
        _set_hires_shift(p)
        if p.sd_model.use_distilled_cfg_scale:
            p.extra_generation_params["Hires Distilled CFG Scale"] = p.hr_distilled_cfg
        if p.sd_model.use_shift:
            p.extra_generation_params["Hires Shift"] = p.hr_distilled_cfg
        if p.hr_sampler_name is not None and p.hr_sampler_name != p.sampler_name:
            p.extra_generation_params["Hires sampler"] = p.hr_sampler_name
        if p.hr_scheduler is not None and p.hr_scheduler != p.scheduler:
            p.extra_generation_params["Hires schedule type"] = p.hr_scheduler
        if p.hr_upscaler is not None:
            p.extra_generation_params["Hires upscaler"] = p.hr_upscaler
        if p.hr_second_pass_steps:
            p.extra_generation_params["Hires steps"] = p.hr_second_pass_steps
        p.extra_generation_params["Denoising strength"] = p.denoising_strength
        p.extra_generation_params["Hires CFG Scale"] = p.hr_cfg
        p.extra_generation_params["Hires prompt"] = p.get_hr_prompt
        p.extra_generation_params["Hires negative prompt"] = p.get_hr_negative_prompt
        p.extra_generation_params["Anima Hires Fix"] = "v0.3.3"
        p.extra_generation_params["Anima Hires Fix Mode"] = config.mode

        if config.noise_mode != "Standard":
            p.extra_generation_params.update({
                "Anima Noise Mode": config.noise_mode,
                "Anima Noise Correlation": config.noise_correlation,
                "Anima Noise Scale": config.noise_scale,
                "Anima Noise Normalize": config.noise_normalize,
                "Anima Noise Compensate": config.noise_compensate,
            })

        target_w, target_h = int(p.hr_upscale_to_x), int(p.hr_upscale_to_y)
        p.sampler = sd_samplers.create_sampler(p.hr_sampler_name or p.sampler_name, p.sd_model)

        def save_intermediate(item, index):
            if not p.save_samples() or not shared.opts.save_images_before_highres_fix:
                return
            if not isinstance(item, Image.Image):
                item = sd_samplers.sample_to_image(item, index, approximation=0)
            info = processing.create_infotext(p, p.all_prompts, p.all_seeds,
                                              p.all_subseeds, [],
                                              iteration=p.iteration,
                                              position_in_batch=index)
            images.save_image(item, p.outpath_samples, "", seeds[index],
                              prompts[index], shared.opts.samples_format,
                              info=info, p=p, suffix="-before-highres-fix")

        if p.latent_scale_mode is not None:
            for i in range(samples.shape[0]):
                save_intermediate(samples, i)
            # Interpolate only H,W. Preserve N,C,T for singleton-frame 5D.
            if samples.ndim == 5:
                n, c, t, h, w = samples.shape
                up = samples.permute(0, 2, 1, 3, 4).reshape(n * t, c, h, w)
            else:
                up = samples
            up = torch.nn.functional.interpolate(
                up, size=(target_h // processing.opt_f, target_w // processing.opt_f),
                mode=p.latent_scale_mode["mode"],
                antialias=p.latent_scale_mode["antialias"])
            if samples.ndim == 5:
                up = up.reshape(n, t, c, up.shape[-2], up.shape[-1]).permute(0, 2, 1, 3, 4)
            samples = up
            if getattr(p, "inpainting_mask_weight", shared.opts.inpainting_mask_weight) < 1.0:
                image_conditioning = p.img2img_image_conditioning(
                    decode_first_stage(p.sd_model, samples), samples)
            else:
                image_conditioning = p.txt2img_image_conditioning(samples)
        else:
            # The original sample() already provided first-pass pixels in [0,1].
            pixels = _normalize_decoded(decoded_samples, config.dynamic_normalize)
            batch_images = []
            for i, x_sample in enumerate(pixels):
                arr = (x_sample.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                image = Image.fromarray(np.moveaxis(arr, 0, 2))
                save_intermediate(image, i)
                image = images.resize_image(0, image, target_w, target_h,
                                            upscaler_name=p.hr_upscaler)
                arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
                batch_images.append(np.moveaxis(arr, 2, 0))
            pixels = torch.from_numpy(np.stack(batch_images)).to(
                shared.device, dtype=torch.float32)
            if shared.opts.sd_vae_encode_method != "Full":
                p.extra_generation_params["VAE Encoder"] = shared.opts.sd_vae_encode_method
            samples = images_tensor_to_samples(
                pixels, approximation_indexes.get(shared.opts.sd_vae_encode_method))
            p.sd_model.ini_latent = None
            devices.torch_gc()
            image_conditioning = p.img2img_image_conditioning(pixels, samples)
            del pixels

        shared.state.nextjob()
        samples = _crop_spatial(samples, p.truncate_y, p.truncate_x)
        # One seeded full-image RNG is shared by the synchronized sampler.
        p.rng = rng.ImageRNG(samples.shape[1:], p.seeds,
                             subseeds=p.subseeds,
                             subseed_strength=p.subseed_strength,
                             seed_resize_from_h=0, seed_resize_from_w=0)
        p.outpath_samples = shared.opts.outdir_hires_samples or p.outpath_samples
        devices.torch_gc()

        if not p.disable_extra_networks:
            with devices.autocast():
                extra_networks.activate(p, p.hr_extra_network_data)
        with devices.autocast():
            p.calculate_hr_conds()
        if p.scripts is not None:
            p.scripts.before_hr(p)
        p.sd_model.forge_objects = p.sd_model.forge_objects_after_applying_lora.shallow_copy()
        apply_token_merging(p.sd_model, p.get_token_merging_ratio(for_hr=True))

        samples = synchronized_second_pass(
            p, samples, image_conditioning, seeds, subseeds, config)
        devices.torch_gc()
        return processing.decode_latent_batch(
            p.sd_model, samples, target_device=devices.cpu, check_for_nans=True)
    finally:
        # Restore state even after a failed tile or an interrupt. Do not
        # silently fall back: a mid-pass failure must be reported to the user.
        p.sampler = None
        p.is_hr_pass = False
        devices.torch_gc()


def install_patch():
    cls = processing.StableDiffusionProcessingTxt2Img
    current = cls.sample_hr_pass
    if getattr(current, "_anima_hires_wrapped", False):
        return
    expected = ["self", "samples", "decoded_samples", "seeds", "subseeds",
                "subseed_strength", "prompts"]
    if list(inspect.signature(current).parameters) != expected:
        say("Incompatible sample_hr_pass signature; extension disabled")
        return

    @wraps(current)
    def wrapper(self, samples, decoded_samples, seeds, subseeds, subseed_strength, prompts):
        config = getattr(self, "_anima_hires_fix_options", None)
        if not _should_apply(self, config):
            return current(self, samples, decoded_samples,
                           seeds, subseeds, subseed_strength, prompts)
        if (getattr(self.sd_model, "is_wan", False) and
                getattr(samples, "ndim", 4) == 5 and samples.shape[2] != 1):
            raise RuntimeError("Anima Hires Fix does not support multi-frame Wan/video latent")
        say(f"Activated for {getattr(self, 'sd_model_name', 'unknown model')}; "
            f"upscaler={self.hr_upscaler}")
        return replacement_sample_hr_pass(self, samples, decoded_samples,
                                          seeds, subseeds, subseed_strength, prompts,
                                          config)

    wrapper._anima_hires_wrapped = True
    wrapper._anima_hires_original = current
    cls.sample_hr_pass = wrapper
    say("Installed Hires Fix interception (disabled unless enabled in txt2img)")
