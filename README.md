# Anima Hires Fix

An extension for **Forge Neo** that replaces the Hires Fix second pass with overlapping tiled sampling to reduce high-resolution image breakdown and visible tile seams. It uses the normal txt2img Hires Fix controls and does not modify Forge Neo's core files. While primarily intended for Anima models, it has benefits for SDXL/Illustrious/NoobAI models too.

## Installation

1. Remove older copies of Anima Hires Fix from the `extensions/` folder.
2. Paste this repository's URL into the `Extensions > Install from URL` tab and install.
   - OR Clone this repository into `extensions/forge-neo-anima-hires-fix`
   - OR Extract the release ZIP so that `extensions/forge-neo-anima-hires-fix/scripts/` exists.
3. Restart Forge Neo.

## Usage

Enable **Hires. fix** and **Enable second-pass replacement** under **Anima Hires Fix** in txt2img. The extension applies to the selected checkpoint while both are enabled. Disable the extension to use Forge Neo's normal Hires Fix.

### Sampling

- **Synchronized (Mixture of Diffusers)** — blends overlapping tile predictions using smooth, center-weighted transitions at every sampling step.
- **Synchronized (MultiDiffusion)** — averages overlapping tile predictions at every sampling step.

Both methods use one sampler and a shared full-image latent and noise field. Tiles still have limited context, so high denoising strengths can introduce unexpected details.

**Tile core** and **Context padding per side** control the size of each tile and its surrounding context, in latent pixels (typically 1 latent pixel ≈ 8 image pixels). Larger windows generally require more memory.

**Adaptive rectangular tiles** adjusts tile width and height to reduce unnecessary overlap while staying within the nominal square tile's area budget. It does not guarantee lower memory use or faster sampling.

### Alternative Noise Guidance

Modifies the initial noise across the full enlarged latent, without additional model evaluations. These modes can help preserve existing image structure but may also alter colors, textures or details.

| Mode | Description |
| --- | --- |
| Standard | Uses the original seeded random noise. |
| Locally normalized (Recommended) | Guides noise toward local detail while reducing broad color bias through local mean and variance normalization. |
| Image-correlated | Blends random noise with the existing latent structure. |
| Distribution-matched | Rank-matches the correlated score to the original noise values, preserving their per-channel distribution. |
| Structural guidance | Redistributes noise magnitude based on local latent gradients, with less noise in relatively flat areas. |

- **Image correlation / structural strength:** Controls the amount of guidance. Higher values can produce color shifts or halos.
   - Anima is significantly more sensitive to strength compared to SDXL models, so a multiplier applies when the Anima preset is selected to keep the settings mostly in line - the muliplier can be modifed under **Settings → Anima Hires Fix**.
- **Gaussian scale:** Controls the locality of Locally normalized and Structural guidance.
- **Preserve initial noise RMS:** Retains the original per-channel noise RMS. Distribution-matched always preserves the original noise distribution.
- **Compensate correlation at high starting sigma (experimental):** Reduces the strength of correlated guidance at high actual starting noise levels. Applies only to supported flow/const predictors and deterministic schedules; otherwise compensation is skipped.

### Tile Region Prompting

Manually add, remove or reweight positive prompt tags for specific tiles without changing the first-pass prompt or negative prompt. Useful for limiting subject-specific tags to the regions they belong in.

1. Click **Preview tile map** to see numbered, colored sampling windows estimated from the Hires Fix dimensions and tile settings.
2. Optionally upload or paste a reference image into **(Optional) Tile Map Preview Image**, or select an image in the txt2img output preview and click **Use current preview image**. This imports the selected output image, not the live denoising preview.
3. Enter tag edits by tile number. For example:

   ```text
   1,2: blonde hair, blue eyes
   3: garden, (white blouse:1.3)
   ```

   - An unweighted tag is removed if present in the Hires prompt, or added if absent.
   - A weighted tag is added or reweighted. If its original effective weight already matches, it is removed.
   - Unassigned tiles keep the complete Hires prompt.

4. Enable **manual tile tag edits**. The preview reports which tags are added, removed or reweighted. Refresh after changing image dimensions, tile core, context padding, adaptive tiling or prompt.

Tag matching uses whole comma-separated entries, ignoring case and treating underscores as spaces. Regional prompting is limited to Anima and SDXL conditioning, batch size 1, and a single static positive prompt. It does not handle scheduled prompts, AND composition, per-tile LoRAs or local negative prompts. Other conditioning or model wrappers may conflict. The edits affect overlapping windows, not pixel-perfect masks.

Progressive outline inset can be disabled under **Settings → Anima Hires Fix**.

## Upgrading from earlier releases

Independent tiles, seam repair and the automatic/force selector have been removed. Select a synchronized mode when restoring older presets.

## License and credits

Licensed under the **[GNU Affero General Public License v3.0](LICENSE)** (AGPL-3.0-only).

**All newly written extension code was AI-generated using OpenAI ChatGPT under user direction, except code adapted from external sources and contributions.** See [NOTICE.md](NOTICE.md) for attribution to Forge Neo, GJL's technical article, and [TicoRodriguez](https://github.com/TicoRodriguez)'s element-ID contribution.
