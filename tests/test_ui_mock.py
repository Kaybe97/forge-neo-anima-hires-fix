# SPDX-License-Identifier: AGPL-3.0-only
import contextlib
import importlib.util
import sys
import types
from pathlib import Path
from anima_hires_fix.noise import MODES


def test_ui_preserves_prior_positions(monkeypatch):
    gr = types.ModuleType('gradio')
    accordion_labels = []
    component_ids = []
    def record_component(kwargs):
        # Every extension-owned control, including non-generation preview
        # controls and descriptions, must have a stable, unique elem_id.
        component_ids.append(kwargs['elem_id'])
    def accordion(label, **kwargs):
        record_component(kwargs)
        accordion_labels.append(label)
        return contextlib.nullcontext()
    gr.Accordion = accordion
    markdowns = []
    def markdown(*a, **kw):
        record_component(kw)
        component = types.SimpleNamespace(value=a[0] if a else '', **kw)
        markdowns.append(component)
        return component
    gr.Markdown = markdown
    gr.Group = lambda **kw: contextlib.nullcontext(types.SimpleNamespace(**kw))
    gr.update = lambda **kw: kw
    changes = []
    gr.Row = lambda *a, **kw: contextlib.nullcontext()
    def component(**kw):
        record_component(kw)
        return types.SimpleNamespace(**kw, change=lambda *a, **kw: changes.append((a,kw)))
    for name in ('Slider', 'Dropdown', 'Checkbox', 'Textbox', 'Number', 'Image'):
        setattr(gr, name, component)
    # Distinguish the two widget types for the settings registration test.
    gr.Number = lambda _component=component, **kw: _component(**kw)
    clicks = []
    def button(*a, **kw):
        record_component(kw)
        return types.SimpleNamespace(**kw, click=lambda *a, **kw: clicks.append((a, kw)))
    gr.Button = button
    monkeypatch.setitem(sys.modules, 'gradio', gr)
    modules = types.ModuleType('modules')
    class BaseScript:
        def elem_id(self, name):
            return 'test_' + name
    modules.scripts = types.SimpleNamespace(Script=BaseScript)
    callbacks=[]
    settings={}
    modules.script_callbacks=types.SimpleNamespace(on_ui_settings=callbacks.append)
    modules.shared=types.SimpleNamespace(opts=types.SimpleNamespace(add_option=lambda k,v:settings.update({k:v})), OptionInfo=lambda *a,**kw:(a,kw))
    monkeypatch.setitem(sys.modules, 'modules', modules)
    engine = types.ModuleType('anima_hires_fix.engine')
    engine.SYNC_MODES = ('Synchronized (Mixture of Diffusers)', 'Synchronized (MultiDiffusion)')
    engine.Options = lambda **kw: types.SimpleNamespace(**kw)
    engine.install_patch = lambda: None
    engine.say = lambda message: None
    monkeypatch.setitem(sys.modules, 'anima_hires_fix.engine', engine)
    path = Path(__file__).resolve().parents[1] / 'scripts/anima_hires_fix.py'
    spec = importlib.util.spec_from_file_location('test_ui', path)
    ui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui)
    script = ui.Script()
    native = [types.SimpleNamespace(elem_id=id) for id in script.resolution_ids + script.prompt_ids]
    for component in native:
        script.after_component(component)
    controls = script.ui(False)
    assert clicks[0][0][1][:8] == native
    assert clicks[0][0][1][8:11] == [controls[i] for i in (3,4,21)]
    gallery = types.SimpleNamespace(elem_id=script.gallery_id)
    script.after_component(gallery)
    assert clicks[1][0][1][0] is gallery
    assert clicks[1][0][1][1].value == -1
    assert clicks[1][0][1][2:10] == native
    assert clicks[1][1]['js'] == ui.CURRENT_PREVIEW_JS
    assert 'Alternative Noise Guidance' in accordion_labels
    assert 'Tile Region Prompting' in accordion_labels
    assert clicks[1][0][2][0].label == '(Optional) Tile Map Preview Image' 
    assert len(clicks)==2
    monkeypatch.setattr(ui,'predict_resolution',lambda *args:(128,128,8))
    monkeypatch.setattr(ui,'resolve_preview_prompt',lambda *args:'hair, (eyes:1.2)')
    from PIL import Image
    source, image, report = clicks[1][0][0]([(Image.new('RGB',(5,5),'red'),None),(Image.new('RGB',(5,5),'blue'),None)],0,
        64,64,2,0,0,'hair','',[],8,0,'1: hair, (eyes:1.5), bow',False,'Synchronized (MultiDiffusion)')
    assert source.getpixel((0,0)) == (255,0,0) and image.size == (128,128)
    assert 'Added: bow' in report and 'Removed: hair' in report and 'Reweighted: (eyes:1.2) → (eyes:1.5)' in report
    for gallery_data, index in [([],0), ([(source,None)],-1), ([(source,None)],1)]:
        no_source, no_image, warning = clicks[1][0][0](gallery_data,index,64,64,2,0,0,'hair','',[],8,0,'',False,'Synchronized (MultiDiffusion)')
        assert no_source == no_image == {}
        assert 'No image selected' in warning
    callbacks[0]()
    assert settings['anima_hires_fix_preview_inset'][0][0] is True
    assert settings['anima_hires_fix_anima_correlation_multiplier'][0][0] == 0.3
    assert settings['anima_hires_fix_anima_scale_multiplier'][0][0] == 0.5
    assert settings['anima_hires_fix_anima_correlation_multiplier'][0][3]['step'] == .01
    assert settings['anima_hires_fix_anima_scale_multiplier'][0][3]['step'] == .01
    for key, default in (('anima_hires_fix_anima_correlation_multiplier', 0.3),
                         ('anima_hires_fix_anima_scale_multiplier', 0.5)):
        args, _ = settings[key]
        assert args[2] is gr.Number and args[2] is not gr.Slider
        assert args[3]['info'] == f'Default: {default:g}'
        assert args[3]['maximum'] == 2.0
    assert settings['anima_hires_fix_anima_correlation_multiplier'][0][3]['minimum'] == 0.0
    assert settings['anima_hires_fix_anima_scale_multiplier'][0][3]['minimum'] == 0.05
    assert controls[11].step == .01 and controls[11].value == .15
    assert controls[13].step == .25 and controls[13].value == 2

    assert controls[2].choices == list(engine.SYNC_MODES)
    assert all(controls[i].visible is False for i in (5,6,7,8))
    for name in engine.SYNC_MODES:
        assert changes[0][0][0](name) == f"**{name}:** {ui.SAMPLING_DESCRIPTIONS[name]}"
    for name in MODES:
        assert changes[1][0][0](name) == f"**{name}:** {ui.NOISE_DESCRIPTIONS[name]}"
    assert all(getattr(component, 'elem_classes', None) == [ui.DESCRIPTION_CLASS]
        for component in (changes[0][0][2][0],changes[1][0][2][0]))
    css = (path.parents[1] / 'style.css').read_text()
    assert 'font-size: 0.875rem' in css and '--body-text-color-subdued' in css
    assert 'font-size: var(--body-text-size, 1rem)' in css
    assert 'color: var(--body-text-color, inherit)' in css and 'font-weight: 700' in css
    for key in ('anima_hires_fix_anima_correlation_multiplier', 'anima_hires_fix_anima_scale_multiplier'):
        assert f'#setting_{key}' in css
    assert 'grid-column: 2;' in css and 'grid-row: 2;' in css
    assert 'grid-template-columns: minmax(0, 8rem) max-content minmax(0, 1fr);' in css
    assert 'max-width: 8rem !important;' in css
    assert len(component_ids) == len(set(component_ids))
    assert set(component_ids) == {c.elem_id for c in controls} | {'test_' + suffix for suffix in (
        'accordion','mode_help','noise_accordion','noise_intro','noise_help',
        'region_accordion','region_help','preview_source','preview_use_current',
        'preview_selected_index','preview_button','preview_help','preview_image','preview_text')}
    assert clicks[1][0][1][1].elem_id == 'test_preview_selected_index'
    assert [x.elem_id for x in clicks[1][0][2]] == [
        'test_preview_source','test_preview_image','test_preview_text']
    assert not any('Independent tiles' in component.value for component in markdowns)
    from PIL import Image
    red=Image.new('RGB',(5,5),'red'); blue=Image.new('RGB',(5,5),'blue')
    items = [(red,None),(blue,None)]
    assert ui.selected_gallery_image(items,0).getpixel((0,0))==(255,0,0)
    assert ui.selected_gallery_image(items,1.0).getpixel((0,0))==(0,0,255)
    assert ui.selected_gallery_image(items,0) is not red
    for invalid in (-1, 2, None, 0.5, float('nan'), float('inf'), True, '0'):
        assert ui.selected_gallery_image(items,invalid) is None
    assert ui.selected_gallery_image([],0) is None
    assert ui.selected_gallery_image([('not an image',None)],0) is None
    assert [c.elem_id for c in controls] == ['test_' + id for id in (
        'enable','selection','mode','core','pad','shared_noise','seams','half','strength',
        'dynamic','noise_mode','noise_correlation','noise_suppression','noise_scale',
        'noise_normalize','noise_compensate','region_enabled','region_shared','region_rules','region_width','region_height','region_blacklist','adaptive_tiling')]
    assert [value for label,value in controls[10].choices] == list(MODES)
    assert controls[10].choices[1] == ('Locally normalized (Recommended)','Locally normalized')
    assert controls[12].visible is False
    assert controls[10].value == 'Standard'
    assert controls[1].visible is False
    assert controls[15].value is False
    assert controls[16].value is False
    p = types.SimpleNamespace()
    values = [c.value for c in controls]
    script.process(p, *values[:10])
    assert p._anima_hires_fix_options.mode == engine.SYNC_MODES[0]
    old_values = list(values)
    old_values[2] = 'Independent tiles'
    old_values[5:9] = [True, True, 16, 0.7]
    script.process(p, *old_values)
    assert p._anima_hires_fix_options.mode == engine.SYNC_MODES[0]
    assert not hasattr(p._anima_hires_fix_options, 'repair_seams')
    assert not hasattr(p._anima_hires_fix_options, 'shared_initial_noise')
    assert p._anima_hires_fix_options.noise_mode == 'Standard'
    script.process(p, *values[:15])
    assert p._anima_hires_fix_options.noise_compensate is False
    values[10] = 'Distribution-matched'
    values[15] = True
    values[16] = True
    values[17] = "quality"
    values[18] = "1: old replacement"
    values[21] = "1: hair"
    values[22] = True
    script.process(p, *values)
    assert p._anima_hires_fix_options.adaptive_tiling is True
    assert p._anima_hires_fix_options.noise_mode == 'Distribution-matched'
    assert p._anima_hires_fix_options.noise_compensate is True
    assert p._anima_hires_fix_options.region_enabled is True
    assert p._anima_hires_fix_options.region_blacklist == "1: hair"
    values[10]='Hybrid'
    script.process(p, *values)
    assert p._anima_hires_fix_options.noise_mode == 'Standard'
    script.process(p, *values[:21])
    assert p._anima_hires_fix_options.region_blacklist == ""
