# SPDX-License-Identifier: AGPL-3.0-only
"""Experimental initial-noise shaping; no RNG calls or model evaluations."""
import math
import torch
import torch.nn.functional as F

ANIMA_CORRELATION_MULTIPLIER_DEFAULT = 0.3
ANIMA_SCALE_MULTIPLIER_DEFAULT = 0.5
ANIMA_CORRELATION_MULTIPLIER_KEY = "anima_hires_fix_anima_correlation_multiplier"
ANIMA_SCALE_MULTIPLIER_KEY = "anima_hires_fix_anima_scale_multiplier"

MODES = ('Standard', 'Locally normalized', 'Image-correlated', 'Distribution-matched', 'Structural guidance')
CORRELATED_MODES = ('Image-correlated', 'Distribution-matched', 'Locally normalized')
NEW_MODES = ('Distribution-matched', 'Locally normalized', 'Structural guidance')
REMOVED_MODES = ('Frequency-selective', 'Hybrid')
NOISE_DESCRIPTIONS = {
    'Standard': 'Uses the original random noise without modification.',
    'Locally normalized': 'Guides noise toward local image details while reducing broad color bias.',
    'Image-correlated': 'Blends random noise with the existing image structure.',
    'Distribution-matched': 'Reorders random noise to follow image structure while preserving its exact distribution.',
    'Structural guidance': 'Reduces noise in flat areas while retaining more randomness near edges.',
}


def compensated_correlation(correlation, sigma, reference=0.5):
    # Only attenuate; never strengthen guidance at low noise levels.
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError('Invalid starting sigma')
    return correlation * min(1.0, reference / max(sigma, 1e-8))


def _rank_match(noise, score):
    # Sort each image/channel/frame independently. Preserve the exact original
    # values, including low-precision values and ties. Stable ranking avoids
    # dependence on unspecified tie ordering.
    original = noise.flatten(-2)
    order = score.flatten(-2).argsort(dim=-1, stable=True)
    values = original.sort(dim=-1).values
    return torch.empty_like(original).scatter_(-1, order, values).reshape_as(noise)


def _structural_activity(source, scale):
    # Unsigned spatial gradients reduced over latent channels. No signed
    # source-channel values are injected into the noise.
    dx = torch.diff(source, dim=-1, append=source[..., -1:])
    dy = torch.diff(source, dim=-2, append=source[..., -1:, :])
    energy = (dx.square() + dy.square()).mean(dim=1, keepdim=True)
    activity = _lowpass(energy, scale).clamp_min(0).sqrt()
    mean = activity.mean(dim=(-2, -1), keepdim=True)
    return activity / (activity + mean).clamp_min(1e-8), mean > 1e-6


def _new_guidance(noise, latent, mode, correlation, scale, normalize):
    n = noise.float()
    source = latent.to(device=n.device, dtype=torch.float32)
    target = _rms(n)
    if mode == 'Structural guidance':
        activity, active = _structural_activity(source, scale)
        # Less random noise in flat regions, more freedom near edges. RMS
        # matching, if enabled, preserves total per-channel noise energy.
        out = n * (1 - correlation * (1 - activity))
    else:
        source = source - source.mean(dim=(-2, -1), keepdim=True)
        source_rms = _rms(source)
        active = source_rms > 1e-6
        if mode == 'Locally normalized':
            local_mean = _lowpass(source, scale)
            variance = (_lowpass(source.square(), scale) - local_mean.square()).clamp_min(0)
            floor = (0.1 * source_rms).clamp_min(1e-6)
            source = ((source - local_mean) / variance.sqrt().maximum(floor)).clamp(-3, 3)
            source = source - source.mean(dim=(-2, -1), keepdim=True)
            source_rms = _rms(source)
            active = active & (source_rms > 1e-6)
        direction = source / source_rms.clamp_min(1e-6) * target
        out = math.sqrt(1 - correlation ** 2) * n + correlation * direction
        if mode == 'Distribution-matched':
            # RMS toggle is deliberately irrelevant: exact histogram matching
            # also preserves the mean, variance, RMS and extrema.
            return torch.where(active, _rank_match(noise, out), noise)
    if normalize:
        rms = _rms(out)
        out = torch.where(rms > 1e-8, out * (target / rms.clamp_min(1e-8)), n)
    return torch.where(active, out.to(noise.dtype), noise)



def _rms(x):
    return x.square().mean(dim=(-2, -1), keepdim=True).sqrt()


def _lowpass(x, scale):
    # Gaussian blur, separable, with replicated image boundaries.
    radius = max(1, math.ceil(3 * scale))
    axis = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (axis / scale).square())
    kernel = kernel / kernel.sum()
    flat = x.reshape(-1, 1, *x.shape[-2:])
    flat = F.conv2d(F.pad(flat, (radius, radius, 0, 0), mode='replicate'), kernel.view(1, 1, 1, -1))
    flat = F.conv2d(F.pad(flat, (0, 0, radius, radius), mode='replicate'), kernel.view(1, 1, -1, 1))
    return flat.reshape_as(x)


@torch.no_grad()
def guide_noise(noise, latent, mode='Standard', correlation=0.15,
                suppression=0.5, scale=2.0, normalize=True):
    if mode not in MODES:
        raise ValueError(f'Unknown noise mode: {mode}')
    if mode == 'Standard':
        return noise
    if not (0 <= correlation <= 1 and 0.5 <= scale <= 8):
        raise ValueError('Noise guidance parameters out of range')
    if mode in NEW_MODES:
        if correlation == 0:
            return noise
        if noise.shape != latent.shape or noise.ndim not in (4, 5):
            raise ValueError('Noise guidance requires matching 4D or 5D tensors')
        with torch.autocast(device_type=noise.device.type, enabled=False):
            return _new_guidance(noise, latent, mode, correlation, scale, normalize)
    # Legacy Image-correlated mode. The suppression argument remains only
    # for callers using the previous positional API.
    if correlation == 0:
        return noise
    if noise.shape != latent.shape or noise.ndim not in (4, 5):
        raise ValueError('Noise guidance requires matching 4D or 5D tensors')
    n = noise.float()
    target = _rms(n)
    source = latent.to(device=n.device, dtype=torch.float32)
    source = source - source.mean(dim=(-2, -1), keepdim=True)
    rms = _rms(source)
    active = rms > 1e-6
    direction = source / rms.clamp_min(1e-6) * target
    mixed = math.sqrt(1 - correlation ** 2) * n + correlation * direction
    out = torch.where(active, mixed, n)
    if normalize:
        rms = _rms(out)
        out = torch.where(rms > 1e-8, out * (target / rms.clamp_min(1e-8)), n)
    return out.to(dtype=noise.dtype)
