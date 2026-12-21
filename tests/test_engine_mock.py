# SPDX-License-Identifier: AGPL-3.0-only
"""CPU smoke test for Forge interfaces. No actual Forge Neo installation required."""
import contextlib
import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


def test_pixel_second_pass_mock(monkeypatch):
    base = types.ModuleType("modules")
    base.__path__ = []
    monkeypatch.setitem(sys.modules, "modules", base)
    names = ["devices", "extra_networks", "images", "processing", "rng",
             "sd_samplers", "shared", "sd_models", "sd_samplers_common"]
    fake = {}
    for name in names:
        m = types.ModuleType("modules." + name)
        monkeypatch.setitem(sys.modules, "modules." + name, m)
        setattr(base, name, m)
        fake[name] = m

    fake["devices"].cpu = torch.device("cpu")
    fake["devices"].torch_gc = lambda: None
    fake["devices"].autocast = contextlib.nullcontext
    fake["shared"].device = torch.device("cpu")
    fake["shared"].state = types.SimpleNamespace(interrupted=False, skipped=False, nextjob=lambda: None)
    fake["shared"].opts = types.SimpleNamespace(
        sd_vae_encode_method="Full", outdir_hires_samples=None,
        inpainting_mask_weight=1.0, save_images_before_highres_fix=False,
        samples_format="png")
    fake["extra_networks"].activate = lambda *a, **k: None
    fake["images"].resize_image = lambda mode, img, w, h, upscaler_name=None: img.resize((w, h))
    fake["sd_models"].apply_token_merging = lambda *a, **k: None
    fake["processing"].opt_f = 8
    fake["processing"].create_infotext = lambda *a, **k: "test"
    fake["processing"].decode_latent_batch = lambda model, batch, **kw: [batch[0]]
    fake["sd_samplers_common"].approximation_indexes = {"Full": 0}
    fake["sd_samplers_common"].decode_first_stage = lambda model, latents: latents
    fake["sd_samplers_common"].images_tensor_to_samples = (
        lambda pixels, method: torch.nn.functional.avg_pool2d(pixels[:, :2], 8))

    class FakeRNG:
        def __init__(self, shape, seeds, **kwargs):
            self.shape = tuple(shape)
            self.seeds = seeds

        def next(self):
            shape = (len(self.seeds),) + self.shape
            return torch.arange(int(np.prod(shape)), dtype=torch.float32).reshape(shape)

    fake["rng"].ImageRNG = FakeRNG
    recorded_noise = []

    fake["sd_samplers"].sample_to_image = lambda a, b, approximation: Image.new("RGB", (16, 16))
    fake["images"].save_image = lambda *a, **kw: None

    class FakeTxt:
        def sample_hr_pass(self, samples, decoded_samples, seeds, subseeds,
                           subseed_strength, prompts):
            return "stock"

    fake["processing"].StableDiffusionProcessingTxt2Img = FakeTxt
    sys.modules.pop("anima_hires_fix.engine", None)
    engine = importlib.import_module("anima_hires_fix.engine")
    engine.install_patch()

    p = FakeTxt()
    p._anima_hires_fix_options = engine.Options(True, "Auto (Anima filename)", 4, 1,
                                               mode="Synchronized (Mixture of Diffusers)")
    p.enable_hr = True
    # The former selector is no longer an activation gate.
    assert engine._should_apply(p, engine.Options(enabled=True, selection="Auto (Anima filename)"))
    p.enable_hr = False
    assert not engine._should_apply(p, engine.Options(enabled=True))
    p.enable_hr = True
    p.sd_model_name = "Anima"
    class FakeModel:
        sd_checkpoint_info = types.SimpleNamespace(filename="anima.safetensors", name="Anima")
        use_distilled_cfg_scale = False
        use_shift = False
        ini_latent = None
        forge_objects_after_applying_lora = types.SimpleNamespace(shallow_copy=lambda: object())
        forge_objects = None
        def set_shift(self, **kwargs):
            pass
    p.sd_model = FakeModel()
    p.hr_distilled_cfg = 3.5
    p.hr_upscale_to_x = 48
    p.hr_upscale_to_y = 48
    p.hr_sampler_name = None
    p.sampler_name = "Euler"
    p.hr_scheduler = None
    p.scheduler = "Normal"
    p.hr_upscaler = "Lanczos"
    p.hr_second_pass_steps = 5
    p.steps = 10
    p.denoising_strength = 0.7
    p.hr_cfg = 1.0
    p.get_hr_prompt = None
    p.get_hr_negative_prompt = None
    p.latent_scale_mode = None
    p.extra_generation_params = {}
    p.sampler = None
    p.save_samples = lambda: False
    p.truncate_y = p.truncate_x = 0
    p.seed_resize_from_h = p.seed_resize_from_w = 0
    p.seeds = [42]
    p.subseeds = [17]
    p.subseed_strength = 0.0
    p.scripts = None
    p.modified_noise = None
    p.disable_extra_networks = True
    p.hr_extra_network_data = []
    p.outpath_samples = "/tmp"
    p.get_token_merging_ratio = lambda for_hr=False: 0
    p.calculate_hr_conds = lambda: (setattr(p, "hr_c", "cond"), setattr(p, "hr_uc", None))
    p.img2img_image_conditioning = lambda pixels, latents: torch.zeros(latents.shape)
    p.is_hr_pass = False

    decoded = torch.rand(1, 3, 16, 16)
    five_d = torch.zeros(1, 2, 1, 3, 4)
    # Both supported modes use one full-frame RNG and sampler invocation.
    seen = []
    unet = types.SimpleNamespace(model_options={})
    fake_copy = lambda: types.SimpleNamespace(unet=unet)
    p.sd_model.forge_objects_after_applying_lora = types.SimpleNamespace(
        shallow_copy=fake_copy)
    fake_tiled = types.ModuleType("lib_multidiffusion.tiled_diffusion")
    fake_pkg = types.ModuleType("lib_multidiffusion")
    fake_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "lib_multidiffusion", fake_pkg)
    monkeypatch.setitem(sys.modules, "lib_multidiffusion.tiled_diffusion", fake_tiled)

    class FakeTiledDiffusion:
        @staticmethod
        def apply(model, method, width, height, overlap, batch):
            seen.append(("apply", method, width, height, overlap, batch))
            assert model is unet
            return types.SimpleNamespace(model_options={"tiled_diffusion": True, "model_function_wrapper": types.SimpleNamespace(get_weight=lambda *_: None)})

    fake_tiled.TiledDiffusion = FakeTiledDiffusion
    class FakeSamplerSynced:
        model_wrap_cfg = object()

        def sample_img2img(self, p, x, noise, c, uc, *, steps, image_conditioning):
            assert p.sd_model.forge_objects.unet.model_options["tiled_diffusion"]
            assert tuple(noise.shape) == tuple(x.shape)
            assert tuple(p.rng.next().shape) == tuple(x.shape)
            recorded_noise.append(noise.detach().cpu().clone())
            seen.append(("sample", tuple(x.shape)))
            if getattr(p, "_raise_on_synced", False):
                raise RuntimeError("synchronized sampler failure")
            return x + 0.2

    fake["sd_samplers"].create_sampler = lambda *args: FakeSamplerSynced()

    class ScriptHooks:
        def __init__(self):
            self.before = 0
            self.sampling = 0
        def before_hr(self, proc):
            self.before += 1
        def process_before_every_sampling(self, **kwargs):
            assert kwargs["x"].shape == kwargs["noise"].shape
            self.sampling += 1

    p.scripts = ScriptHooks()
    p._anima_hires_fix_options = engine.Options(
        True, "Auto (Anima filename)", 4, 1,
        mode="Synchronized (Mixture of Diffusers)")
    p._raise_on_synced = False
    out = p.sample_hr_pass(None, decoded, [42], [17], 0, ["test"])
    assert len(out) == 1 and out[0].shape == (2, 6, 6)
    assert seen == [("apply", "Mixture of Diffusers", 48, 48, 16, 1),
                    ("sample", (1, 2, 6, 6))]
    assert p.scripts.before == 1 and p.scripts.sampling == 1
    assert p.sd_model.forge_objects.unet is unet
    assert not p.is_hr_pass and p.sampler is None
    assert p.extra_generation_params["Anima Hires Fix"] == "v0.3.3"
    assert p.rng.shape == (2, 6, 6)
    assert torch.equal(recorded_noise[-1], p.rng.next())
    assert not hasattr(engine, "tiled_second_pass")
    assert not hasattr(engine, "_repair_seams")
    assert not hasattr(engine.Options(), "repair_seams")
    assert not hasattr(engine.Options(), "shared_initial_noise")
    with pytest.raises(ValueError, match="Unsupported Anima Hires Fix mode"):
        engine.synchronized_second_pass(p, five_d, None, [42], [17], engine.Options(mode="Independent tiles"))

    seen.clear()
    p._anima_hires_fix_options = engine.Options(
        True, "Auto (Anima filename)", 4, 1,
        mode="Synchronized (MultiDiffusion)")
    p.sample_hr_pass(None, decoded, [42], [17], 0, ["test"])
    assert seen[0][1] == "MultiDiffusion"

    baseline = recorded_noise[-1]
    p._anima_hires_fix_options = engine.Options(
        True, "Auto (Anima filename)", 4, 1,
        mode="Synchronized (MultiDiffusion)", noise_mode="Image-correlated")
    p.sample_hr_pass(None, decoded, [42], [17], 0, ["test"])
    assert not torch.equal(recorded_noise[-1], baseline)
    assert p.extra_generation_params["Anima Noise Mode"] == "Image-correlated"

    seen.clear()
    p._anima_hires_fix_options = engine.Options(
        True, "", 4, 1, mode="Synchronized (Mixture of Diffusers)", adaptive_tiling=True)
    p.sample_hr_pass(None, decoded, [42], [17], 0, ["test"])
    assert seen == [("apply", "Mixture of Diffusers", 48, 48, 16, 1),
                    ("sample", (1, 2, 6, 6))]
    assert p.extra_generation_params["Anima Hires Fix Adaptive Tiling"] is True
    assert p.extra_generation_params["Anima Hires Fix Synced Tile Count"] == 1

    # Preview the same schedule slice as Forge; the denoise slider is not sigma.
    fake["sd_samplers_common"].setup_img2img_steps = lambda p, steps: (7, 4)
    p.sampler = FakeSamplerSynced()
    p.sampler.model_wrap = types.SimpleNamespace(predictor=types.SimpleNamespace(prediction_type="const"))
    schedule_calls = []
    def schedule(proc, steps):
        schedule_calls.append(steps)
        return torch.tensor([1., .9, .75, .6, .5, .4, .2, 0.])
    p.sampler.get_sigmas = schedule
    cfg = engine.Options(noise_mode="Distribution-matched", noise_correlation=.3, noise_compensate=True)
    assert engine._effective_correlation(p, cfg) == pytest.approx(.2)
    assert schedule_calls == [7]
    assert p.extra_generation_params["Anima Noise Start Sigma"] == .75
    assert p.extra_generation_params["Anima Noise Compensation Status"] == "Applied"
    p.sampler_noise_scheduler_override = lambda steps: pytest.fail("custom override called")
    assert engine._effective_correlation(p, cfg) == .3
    assert p.extra_generation_params["Anima Noise Compensation Status"] == "Skipped"
    assert schedule_calls == [7]
    p.sampler_noise_scheduler_override = None
    assert engine._effective_correlation(p, engine.Options(noise_compensate=True)) == .15
    assert schedule_calls == [7]

    # Both synchronized modes get exactly one sampler call and the full RNG
    # field. Validate the new paths against the actual helper on 5D inputs.
    p.rng = FakeRNG(five_d.shape[1:], [42])
    source = torch.randn_like(five_d)
    for method in ("Mixture of Diffusers", "MultiDiffusion"):
        for noise_mode in ("Distribution-matched", "Locally normalized", "Structural guidance"):
            seen.clear()
            cfg = engine.Options(noise_mode=noise_mode, noise_correlation=.5, mode=f"Synchronized ({method})")
            baseline_5d = p.rng.next()
            expected = engine.guide_noise(baseline_5d, source, noise_mode, .5)
            engine.synchronized_second_pass(p, source, None, [42], [17], cfg)
            assert torch.equal(recorded_noise[-1], expected)
            assert seen == [("apply", method, 1280, 1280, 512, 1), ("sample", tuple(source.shape))]
            assert p.sd_model.forge_objects.unet is unet

    # Verify actual sampler noise, not just adjusted UI values. The same
    # full-frame seed is used regardless of the UI preset.
    opts = fake["shared"].opts
    config = engine.Options(noise_mode="Locally normalized")
    original_meta = p.extra_generation_params
    p.extra_generation_params = {}
    baseline = p.rng.next()
    ordinary = engine.guide_noise(baseline, source, "Locally normalized", .15, scale=2)
    for preset in ("SDXL", "Illustrious", "My Anima", None):
        opts.forge_preset = preset
        assert torch.equal(engine._guided(p, baseline, source, config), ordinary)
        assert "Anima Noise Correlation Multiplier" not in p.extra_generation_params
    opts.forge_preset = "Anima"
    expected = engine.guide_noise(baseline, source, "Locally normalized", .045, scale=1)
    assert torch.equal(engine._guided(p, baseline, source, config), expected)
    assert p.extra_generation_params["Anima Noise Effective Correlation"] == pytest.approx(.045)
    assert p.extra_generation_params["Anima Noise Effective Scale"] == 1
    assert config.noise_correlation == .15 and config.noise_scale == 2

    for mode in ("Locally normalized", "Image-correlated", "Distribution-matched", "Structural guidance"):
        cfg = engine.Options(noise_mode=mode)
        assert torch.equal(engine._guided(p, baseline, source, cfg),
                           engine.guide_noise(baseline, source, mode, .045, scale=1))

    cfg = engine.Options(noise_mode="Locally normalized", noise_compensate=True)
    expected = engine.guide_noise(baseline, source, "Locally normalized", .03, scale=1)
    torch.testing.assert_close(engine._guided(p, baseline, source, cfg), expected)
    assert p.extra_generation_params["Anima Noise Effective Correlation"] == pytest.approx(.03)

    setattr(opts, engine.ANIMA_CORRELATION_MULTIPLIER_KEY, 1.0)
    setattr(opts, engine.ANIMA_SCALE_MULTIPLIER_KEY, 1.0)
    assert torch.equal(engine._guided(p, baseline, source, config), ordinary)
    setattr(opts, engine.ANIMA_CORRELATION_MULTIPLIER_KEY, 2.0)
    setattr(opts, engine.ANIMA_SCALE_MULTIPLIER_KEY, .05)
    bounded = engine._preset_noise_config(p, engine.Options(
        noise_mode="Locally normalized", noise_correlation=.8, noise_scale=.5))
    assert (bounded.noise_correlation, bounded.noise_scale) == (1, .5)
    setattr(opts, engine.ANIMA_CORRELATION_MULTIPLIER_KEY, 0.0)
    assert engine._guided(p, baseline, source, config) is baseline
    setattr(opts, engine.ANIMA_SCALE_MULTIPLIER_KEY, float("nan"))
    p.extra_generation_params = {}
    assert engine._guided(p, baseline, source, engine.Options()) is baseline
    assert not p.extra_generation_params
    with pytest.raises(ValueError, match="Invalid Anima preset noise multipliers"):
        engine._guided(p, baseline, source, config)
    opts.forge_preset = "SDXL"
    assert torch.equal(engine._guided(p, baseline, source, config), ordinary)
    delattr(opts, engine.ANIMA_CORRELATION_MULTIPLIER_KEY)
    delattr(opts, engine.ANIMA_SCALE_MULTIPLIER_KEY)
    del opts.forge_preset
    p.extra_generation_params = original_meta

    # Failure cleanup leaves no active model patch or Hires flags behind.
    p._raise_on_synced = True
    with pytest.raises(RuntimeError, match="synchronized sampler failure"):
        p.sample_hr_pass(None, decoded, [42], [17], 0, ["test"])
    assert p.sd_model.forge_objects.unet is unet
    assert p.sampler is None and not p.is_hr_pass

    p._anima_hires_fix_options = engine.Options(False)
    assert p.sample_hr_pass(None, decoded, [42], [17], 0, ["test"]) == "stock"
    del sys.modules["anima_hires_fix.engine"]
