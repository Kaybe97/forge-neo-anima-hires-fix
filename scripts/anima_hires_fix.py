# SPDX-License-Identifier: AGPL-3.0-only
"""Forge Neo always-visible txt2img extension UI."""
import gradio as gr
from modules import scripts, script_callbacks, shared
from anima_hires_fix.engine import Options, SYNC_MODES, install_patch, say
from anima_hires_fix.noise import (MODES, REMOVED_MODES, NOISE_DESCRIPTIONS,
    ANIMA_CORRELATION_MULTIPLIER_DEFAULT, ANIMA_SCALE_MULTIPLIER_DEFAULT,
    ANIMA_CORRELATION_MULTIPLIER_KEY, ANIMA_SCALE_MULTIPLIER_KEY)
from anima_hires_fix.regional import preview_map, predict_resolution, resolve_preview_prompt

install_patch()


def register_settings():
    shared.opts.add_option("anima_hires_fix_preview_inset", shared.OptionInfo(
        True, "Progressive tile outline inset in preview",
        section=("anima_hires_fix", "Anima Hires Fix")))
    shared.opts.add_option(ANIMA_CORRELATION_MULTIPLIER_KEY, shared.OptionInfo(
        ANIMA_CORRELATION_MULTIPLIER_DEFAULT, "Anima preset: image correlation / structural strength multiplier",
        gr.Number, {"minimum": 0.0, "maximum": 2.0, "step": 0.01,
                    "info": f"Default: {ANIMA_CORRELATION_MULTIPLIER_DEFAULT:g}"},
        section=("anima_hires_fix", "Anima Hires Fix")))
    shared.opts.add_option(ANIMA_SCALE_MULTIPLIER_KEY, shared.OptionInfo(
        ANIMA_SCALE_MULTIPLIER_DEFAULT, "Anima preset: Gaussian scale multiplier",
        gr.Number, {"minimum": 0.05, "maximum": 2.0, "step": 0.01,
                    "info": f"Default: {ANIMA_SCALE_MULTIPLIER_DEFAULT:g}"},
        section=("anima_hires_fix", "Anima Hires Fix")))


script_callbacks.on_ui_settings(register_settings)


DESCRIPTION_CLASS = "anima-hires-mode-description"
SAMPLING_DESCRIPTIONS = {
    SYNC_MODES[0]: "Overlapping tile predictions are blended with smooth, center-weighted transitions at every sampling step.",
    SYNC_MODES[1]: "Overlapping tile predictions are averaged at every sampling step.",
}


def mode_description(mode):
    mode = mode if mode in SYNC_MODES else SYNC_MODES[0]
    return f"**{mode}:** {SAMPLING_DESCRIPTIONS[mode]}"


def noise_description(mode):
    mode = mode if mode in NOISE_DESCRIPTIONS else "Standard"
    return f"**{mode}:** {NOISE_DESCRIPTIONS[mode]}"


# Use Forge Neo's gallery-specific selection helper. The scoped DOM
# fallback supports older builds without that helper, never a different gallery.
CURRENT_PREVIEW_JS = """(gallery, index, ...rest) => {
    const selected = typeof selected_gallery_index_id === "function"
        ? selected_gallery_index_id("txt2img_gallery")
        : Array.from(gradioApp().querySelectorAll(
            "#txt2img_gallery .thumbnail-item.thumbnail-small"
        )).findIndex(elem => elem.classList.contains("selected"));
    return [gallery, selected, ...rest];
}"""


def selected_gallery_image(gallery, index):
    """Return a copy of the selected PIL image, with no fallback to another item."""
    from PIL import Image
    if not isinstance(index, (int, float)) or isinstance(index, bool):
        return None
    if not gallery or not 0 <= index < len(gallery) or int(index) != index:
        return None
    entry = gallery[int(index)]
    candidate = entry[0] if isinstance(entry, (list, tuple)) and entry else entry
    return candidate.copy() if isinstance(candidate, Image.Image) else None


class Script(scripts.Script):
    sorting_priority = 500
    resolution_ids = ("txt2img_width", "txt2img_height", "txt2img_hr_scale",
                      "txt2img_hr_resize_x", "txt2img_hr_resize_y")

    prompt_ids = ("txt2img_prompt", "hires_prompt", "txt2img_styles")
    gallery_id = "txt2img_gallery"

    def after_component(self, component, **kwargs):
        if getattr(component, "elem_id", None) in (*self.resolution_ids,*self.prompt_ids,self.gallery_id):
            if not hasattr(self, "_resolution_components"):
                self._resolution_components = {}
            self._resolution_components[component.elem_id] = component
            self._bind_preview()

    def _bind_preview(self):
        settings = getattr(self, "_resolution_components", {})
        ids = self.resolution_ids + self.prompt_ids
        if not hasattr(self,"_preview_controls") or not all(key in settings for key in ids):
            return
        button, current, selected_index, core, pad, rules, source, image, report, adaptive, mode = self._preview_controls

        def make_preview(w,h,scale,rx,ry,prompt,hr_prompt,styles,c,p,toggles,src,adaptive,mode):
            try:
                target_w,target_h,factor = predict_resolution(w,h,scale,rx,ry)
                resolved, warning = None, ""
                try:
                    resolved = resolve_preview_prompt(prompt,hr_prompt,styles,20,20)
                except Exception as exc:
                    warning = f"Prompt preview unavailable: {exc}\n"
                result, text = preview_map(target_w,target_h,c,p,toggles,src,factor,
                    bool(adaptive), prompt=resolved,
                    inset=bool(getattr(shared.opts,"anima_hires_fix_preview_inset",True)))
                return result, warning + text
            except Exception as exc:
                return None, f"Unable to estimate Hires tiles: {exc}"

        inputs = [settings[key] for key in ids]
        if not getattr(self,"_preview_bound",False):
            button.click(make_preview, inputs + [core,pad,rules,source,adaptive,mode],
                         [image,report], show_progress=False)
            self._preview_bound = True
        if self.gallery_id in settings and not getattr(self,"_current_bound",False):
            def use_current(gallery,index,w,h,scale,rx,ry,prompt,hr_prompt,styles,c,p,toggles,adaptive,mode):
                src = selected_gallery_image(gallery,index)
                if src is None:
                    return gr.update(), gr.update(), "No image selected in the txt2img output preview. Select an image and try again."
                result,text = make_preview(w,h,scale,rx,ry,prompt,hr_prompt,styles,c,p,toggles,src,adaptive,mode)
                return src,result,text
            current.click(use_current,[settings[self.gallery_id], selected_index] + inputs + [core,pad,rules,adaptive,mode],
                          [source,image,report],js=CURRENT_PREVIEW_JS,show_progress=False)
            self._current_bound = True

    def title(self):
        return "Anima Hires Fix"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if not is_img2img else False

    def ui(self, is_img2img):
        with gr.Accordion("Anima Hires Fix", open=False, elem_id=self.elem_id("accordion")):
            enable = gr.Checkbox(label="Enable second-pass replacement", value=False, elem_id=self.elem_id("enable"))
            # Invisible legacy argument preserves existing positional API/presets.
            selection = gr.Textbox(value="", visible=False, elem_id=self.elem_id("selection"))
            mode = gr.Dropdown(
                label="Second-pass sampling mode",
                choices=list(SYNC_MODES),
                value=SYNC_MODES[0], elem_id=self.elem_id("mode"),
            )
            mode_help = gr.Markdown(mode_description(SYNC_MODES[0]), elem_classes=[DESCRIPTION_CLASS], elem_id=self.elem_id("mode_help"))
            core = gr.Slider(label="Tile core (latent px; 96 = 768 image px)",
                             minimum=48, maximum=128, step=8, value=96, elem_id=self.elem_id("core"))
            pad = gr.Slider(label="Context padding per side (latent px; 32 = 256 image px)",
                            minimum=0, maximum=48, step=8, value=32, elem_id=self.elem_id("pad"))
            adaptive = gr.Checkbox(label="Adaptive rectangular tiles (experimental)", value=False, elem_id=self.elem_id("adaptive_tiling"))
            # Inert, invisible legacy slots preserve script_args positions and
            # preset IDs. No independent-mode setting is read by the engine.
            shared_noise = gr.Checkbox(value=False, visible=False, elem_id=self.elem_id("shared_noise"))
            seams = gr.Checkbox(value=False, visible=False, elem_id=self.elem_id("seams"))
            half = gr.Number(value=12, visible=False, elem_id=self.elem_id("half"))
            strength = gr.Number(value=0.5, visible=False, elem_id=self.elem_id("strength"))
            mode.change(mode_description, [mode], [mode_help], show_progress=False)
            dynamic = gr.Checkbox(label="Additional decoded-pixel min/max stretch (normally leave off)", elem_id=self.elem_id("dynamic"),
                                  value=False)
            with gr.Accordion("Alternative Noise Guidance", open=False, elem_id=self.elem_id("noise_accordion")):
                gr.Markdown("Shapes the initial full-image noise only. The Anima UI preset applies configurable strength and Gaussian scale multipliers (Settings → Anima Hires Fix).", elem_id=self.elem_id("noise_intro"))
                noise_mode = gr.Dropdown(label="Noise mode", choices=[("Locally normalized (Recommended)" if n == "Locally normalized" else n,n) for n in MODES], value="Standard", elem_id=self.elem_id("noise_mode"))
                noise_help = gr.Markdown(noise_description("Standard"), elem_classes=[DESCRIPTION_CLASS], elem_id=self.elem_id("noise_help"))
                noise_mode.change(noise_description, [noise_mode], [noise_help], show_progress=False)
                correlation = gr.Slider(label="Image correlation / structural strength", minimum=0, maximum=1, step=0.01, value=0.15, elem_id=self.elem_id("noise_correlation"))
                suppression = gr.Number(value=0.5, visible=False, elem_id=self.elem_id("noise_suppression"))  # legacy argument only
                scale = gr.Slider(label="Gaussian scale (latent px)", minimum=0.5, maximum=8, step=0.25, value=2, elem_id=self.elem_id("noise_scale"))
                normalize = gr.Checkbox(label="Preserve initial noise RMS", value=True, elem_id=self.elem_id("noise_normalize"))
                compensate = gr.Checkbox(label="Compensate correlation at high starting sigma (experimental)", value=False, elem_id=self.elem_id("noise_compensate"))
            with gr.Accordion("Tile Region Prompting", open=False, elem_id=self.elem_id("region_accordion")):
                regional = gr.Checkbox(label="Enable manual tile tag edits", value=False, elem_id=self.elem_id("region_enabled"))
                # Old replacement rules must never silently become blacklists.
                # Keep these invisible argument positions for previous API calls.
                region_shared = gr.Textbox(value="", visible=False, elem_id=self.elem_id("region_shared"))
                region_rules = gr.Textbox(value="", visible=False, elem_id=self.elem_id("region_rules"))
                preview_w = gr.Number(value=0, visible=False, elem_id=self.elem_id("region_width"))
                preview_h = gr.Number(value=0, visible=False, elem_id=self.elem_id("region_height"))
                blacklist = gr.Textbox(label="Tile tag toggles (one line per assignment)", lines=5,
                    placeholder="1,2: blue eyes, blonde hair\n3: garden\n4: white blouse",
                    value="", elem_id=self.elem_id("region_blacklist"))
                gr.Markdown("Plain tags toggle against the original Hires positive prompt. Explicit weights add or reweight a tag; the same numerical weight removes it. Unassigned tiles retain the full prompt. Existing blacklist presets now toggle tags, including previously unmatched tags. Static Anima and SDXL prompts, batch size 1 only.", elem_id=self.elem_id("region_help"))
                preview_source = gr.Image(label="(Optional) Tile Map Preview Image", type="pil", sources=["upload", "clipboard"], elem_id=self.elem_id("preview_source"))
                current = gr.Button("Use current preview image", elem_id=self.elem_id("preview_use_current"))
                selected_index = gr.Number(value=-1, precision=0, visible=False, elem_id=self.elem_id("preview_selected_index"))
                preview_button = gr.Button("Preview tile map", elem_id=self.elem_id("preview_button"))
                gr.Markdown("Uses the current Hires Fix target dimensions, tile core and context padding. Refresh after changing those settings.", elem_id=self.elem_id("preview_help"))
                preview_image = gr.Image(label="Predicted sampling windows", interactive=False, elem_id=self.elem_id("preview_image"))
                preview_text = gr.Textbox(label="Predicted tile coordinates and prompt changes", lines=6, interactive=False,
                    value="Click Preview tile map to calculate from Hires Fix settings.", elem_id=self.elem_id("preview_text"))
                self._preview_controls = (preview_button, current, selected_index, core, pad, blacklist, preview_source, preview_image, preview_text, adaptive, mode)
                self._preview_bound = False
                self._current_bound = False
                self._bind_preview()
        return [enable, selection, mode, core, pad, shared_noise,
                seams, half, strength, dynamic, noise_mode, correlation, suppression, scale, normalize, compensate, regional, region_shared, region_rules, preview_w, preview_h, blacklist, adaptive]

    def process(self, p, enable, selection, mode, core, pad, shared_noise,
                seams, half, strength, dynamic, noise_mode="Standard", correlation=0.15,
                suppression=0.5, scale=2.0, normalize=True, compensate=False, regional=False, region_shared="", region_rules="", region_width=0, region_height=0, region_blacklist="", adaptive_tiling=False):
        if mode == "Independent tiles":
            say("Independent tiles was removed; using Synchronized (Mixture of Diffusers)")
            mode = SYNC_MODES[0]
        if noise_mode in REMOVED_MODES:
            say(f"Removed noise mode {noise_mode}; using Standard")
            noise_mode = "Standard"
        p._anima_hires_fix_options = Options(
            enabled=bool(enable), selection=str(selection),
            tile_core=int(core), tile_pad=int(pad),
            dynamic_normalize=bool(dynamic), mode=str(mode),
            noise_mode=str(noise_mode), noise_correlation=float(correlation),
            noise_suppression=float(suppression), noise_scale=float(scale),
            noise_normalize=bool(normalize), noise_compensate=bool(compensate),
            region_enabled=bool(regional), region_blacklist=str(region_blacklist or ""), adaptive_tiling=bool(adaptive_tiling),
        )
