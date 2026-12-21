# SPDX-License-Identifier: AGPL-3.0-only
import types
import pytest
import torch
from PIL import Image
from anima_hires_fix.regional import tile_windows, parse_blacklists, filter_prompt, toggle_prompt, tile_plan, preview_map, tile_color, RegionalWrapper


def test_native_geometry_and_rules():
    windows = tile_windows(384, 288, 96, 48)
    assert [w.box for w in windows] == [
        (0,0,192,192), (96,0,288,192), (0,96,192,288),
        (96,96,288,288), (0,192,192,384), (96,192,288,384)]
    # Non-divisible edge spacing: native windows are redistributed.
    assert [w.x for w in tile_windows(304,208,96,48)[:2]] == [0,16]
    assert parse_blacklists("1,2: face\n3: \n6: (garden:1.2)", 6) == {
        1:("face",),2:("face",),3:(),6:("(garden:1.2)",)}
    for bad in ["0: face", "7: face", "1: face\n1: hair", "face"]:
        with pytest.raises(ValueError):
            parse_blacklists(bad, 6)
    image, report = preview_map(2304,3072,96,48,"1: face",Image.new("RGB",(64,64)))
    assert image.size == (720,960)
    assert "Tile 6" in report and "toggle: face" in report
    assert len({tile_color(i) for i in range(1, 7)}) == 6
    for i in range(1, 7):
        assert tile_color(i) in set(image.getdata())
    _, bad_report = preview_map(2304,3072,96,48,"99: face")
    assert "Tile edit error" in bad_report and "Tile 6" in bad_report


def test_filter_prompt():
    source = r"masterpiece, (blue eyes:1.2), blonde_hair, blue eyeshadow, (a, b:1.2), [smile], escaped\,comma, BREAK, landscape"
    result, removed = filter_prompt(source, ["BLUE EYES", "blonde hair", "smile", "a"])
    assert result == r"masterpiece, blue eyeshadow, (a, b:1.2), escaped\,comma, BREAK, landscape"
    assert removed == ["(blue eyes:1.2)", "blonde_hair", "[smile]"]
    assert filter_prompt(source, ["unmatched"]) == (source, [])
    assert filter_prompt(source, []) == (source, [])
    assert filter_prompt("hair, hair, (hair:1.1)", ["hair"])[0] == ""
    assert filter_prompt("a, ((hair:1.2)), b", ["hair"])[0] == "a, b"
    assert filter_prompt("a, (hair, face:1.2), b", ["hair"])[0] == "a, (hair, face:1.2), b"


def test_predict_resolution(monkeypatch):
    import sys
    from anima_hires_fix.regional import predict_resolution
    called = []
    class Processing:
        def __init__(self, **kw):
            self.__dict__.update(kw)
        def calculate_target_resolution(self):
            called.append(self.__dict__.copy())
            self.hr_upscale_to_x = self.hr_resize_x or int(self.width * self.hr_scale)
            self.hr_upscale_to_y = self.hr_resize_y or int(self.height * self.hr_scale)
    modules = types.ModuleType("modules")
    modules.processing = types.SimpleNamespace(opt_f=8, StableDiffusionProcessingTxt2Img=Processing)
    monkeypatch.setitem(sys.modules,"modules",modules)
    assert predict_resolution(832,1216,2,0,0) == (1664,2432,8)
    assert predict_resolution(832,1216,2,2048,3072) == (2048,3072,8)
    assert called[-1]["enable_hr"] is True


class FakeNative:
    def __init__(self, windows):
        self.batched_bboxes = [[types.SimpleNamespace(box=w.box)] for w in windows]
        self.windows = windows

    def __call__(self, model_function,args):
        outputs = []
        for w in self.windows:
            outputs.append(model_function(args["input"][...,w.y:w.y+w.h,w.x:w.x+w.w],
                                           args["timestep"], **args["c"]))
        return outputs


@pytest.mark.parametrize("marks", [[0], [1], [0,1], [1,0]])
def test_wrapper_conditional_only(marks):
    windows = tile_windows(12,8,4,1)
    base = torch.ones(1,3,4)
    neg = torch.zeros_like(base)
    ctx = torch.stack([base if m == 0 else neg for m in marks])
    x = torch.zeros(len(marks),16,1,12,8)
    cond = torch.full_like(base,2)
    wrapper = RegionalWrapper(FakeNative(windows), windows, {2:cond}, base, (12,8))
    seen = []
    def model_function(tile, t, **c):
        seen.append(c["c_crossattn"].clone())
        return tile
    args = dict(input=x,timestep=torch.ones(len(marks)),c={"c_crossattn":ctx},cond_or_uncond=marks)
    wrapper(model_function,args)
    for i, actual in enumerate(seen,1):
        expected = torch.stack([cond if m == 0 and i == 2 else base if m == 0 else neg for m in marks])
        assert torch.equal(actual,expected)
    assert torch.equal(args["c"]["c_crossattn"],ctx)
    # Each model invocation restarts from tile 1.
    seen.clear()
    wrapper(model_function,args)
    assert len(seen) == len(windows)


def test_geometry_and_condition_fail_closed():
    windows = tile_windows(12,8,4,1)
    native = FakeNative(windows)
    base = torch.ones(1,3,4)
    wrapper = RegionalWrapper(native,windows,{1:base},base,(12,8))
    args=dict(input=torch.zeros(1,16,1,12,8),timestep=torch.ones(1),
              c={"c_crossattn":torch.stack([base*2])},cond_or_uncond=[0])
    with pytest.raises(RuntimeError,match="changed"):
        wrapper(lambda x,t,**kw:x,args)
    args["c"]["c_crossattn"] = torch.stack([base])
    native.batched_bboxes[0][0].box = (1,2,3,4)
    with pytest.raises(RuntimeError,match="geometry changed"):
        wrapper(lambda x,t,**kw:x,args)


def test_prepare_conditioning(monkeypatch):
    import sys
    from anima_hires_fix.regional import prepare_conditioning
    modules = types.ModuleType("modules")
    modules.processing = types.SimpleNamespace(opt_f=8)
    modules.prompt_parser = types.SimpleNamespace(SdConditioning=lambda prompts, **kw: prompts,
        get_multicond_prompt_list=lambda source: (None, source, None),
        get_learned_conditioning_prompt_schedules=lambda source, *args: [[(10, text)] for text in source])
    modules.sd_samplers = types.SimpleNamespace(find_sampler_config=lambda _: None)
    modules.shared = types.SimpleNamespace(opts=types.SimpleNamespace(anima_do_reference=False))
    monkeypatch.setitem(sys.modules,"modules",modules)
    base = torch.ones(1,3,4)
    term = types.SimpleNamespace(weight=1,schedules=[types.SimpleNamespace(cond=base)])
    seen = []
    def encode(prompts):
        seen.extend(prompts)
        return [base * (i+2) for i in range(len(prompts))]
    p = types.SimpleNamespace(
        sd_model=types.SimpleNamespace(text_processing_engine_qwen=object(),get_learned_conditioning=encode),
        hr_c=types.SimpleNamespace(batch=[[term]]),
        hr_upscale_to_x=64,hr_upscale_to_y=96,hr_distilled_cfg=3.5,extra_generation_params={},
        hr_prompts=["quality, face, garden"], hr_second_pass_steps=10, steps=10, firstpass_steps=10, hr_sampler_name=None, sampler_name="Euler")
    cfg = types.SimpleNamespace(tile_core=4,tile_pad=1,region_blacklist="1,2: face\n3: garden")
    x = torch.zeros(1,16,1,12,8)
    windows, conds, baseline = prepare_conditioning(p,x,cfg,lambda _:None)
    assert seen == ["quality, garden","quality, face"]
    assert torch.equal(conds[1],conds[2])
    assert not torch.equal(conds[1],conds[3])
    assert torch.equal(baseline,base)
    assert p.extra_generation_params["Anima Regional Image Size"]=="64x96"
    cfg.region_blacklist="1: nonexistent"
    _, edited, _ = prepare_conditioning(p,x,cfg,lambda _:None)
    assert set(edited)=={1}
    assert seen[-1]=="quality, face, garden, nonexistent"
    cfg.region_blacklist="1: face, (face:1.3)"
    _, edited, _ = prepare_conditioning(p,x,cfg,lambda _:None)
    assert set(edited)=={1}
    assert seen[-1]=="quality, (face:1.3), garden"
    cfg.region_blacklist="1: face"
    p.hr_upscale_to_x=128
    with pytest.raises(ValueError,match="differs from actual"):
        prepare_conditioning(p,x,cfg,lambda _:None)
    p.hr_upscale_to_x=64
    term.schedules.append(types.SimpleNamespace(cond=base))
    with pytest.raises(ValueError,match="static"):
        prepare_conditioning(p,x,cfg,lambda _:None)


@pytest.mark.parametrize("marks", [[0], [1], [0,1], [1,0]])
@pytest.mark.parametrize("length", [3, 2, 5])
def test_sdxl_regional_wrapper(marks, length):
    from anima_hires_fix.regional import model_fields
    windows = tile_windows(12,8,4,1)
    original = dict(crossattn=torch.ones(3,4),vector=torch.arange(6.))
    negative = dict(crossattn=torch.zeros(3,4),vector=torch.full((6,),-1.))
    regional = dict(crossattn=torch.full((length,4),3.),vector=torch.full((6,),8.))
    c = {k:torch.stack([model_fields(original if m==0 else negative)[k] for m in marks]) for k in ("c_crossattn","y")}
    c["transformer_options"] = dict(cond_or_uncond=marks[:], cond_mark=torch.tensor(marks),
        cond_indices=[i for i,m in enumerate(marks) if m==0],
        uncond_indices=[i for i,m in enumerate(marks) if m==1],sigmas=torch.tensor([1.]))
    initial = {k:v.clone() for k,v in c.items() if isinstance(v,torch.Tensor)}
    seen = []
    def fn(tile, t, **cond):
        o=cond["transformer_options"]
        assert o["cond_mark"].tolist()==list(o["cond_or_uncond"])
        assert o["cond_indices"]==[i for i,m in enumerate(o["cond_or_uncond"]) if m==0]
        assert o["uncond_indices"]==[i for i,m in enumerate(o["cond_or_uncond"]) if m==1]
        assert tile.shape[0]==t.shape[0]==cond["y"].shape[0]==len(o["cond_or_uncond"])
        for i,m in enumerate(o["cond_or_uncond"]):
            seen.append((m,cond["c_crossattn"][i].clone(),cond["y"][i].clone()))
        return cond["y"].mean(1).reshape(-1,1,1,1).expand_as(tile).clone()
    x=torch.zeros(len(marks),4,12,8)
    wrapper=RegionalWrapper(FakeNative(windows),windows,{2:regional},original,(12,8))
    result=wrapper(fn,dict(input=x,timestep=torch.ones(len(marks)),c=c,cond_or_uncond=marks))
    assert len(result)==len(windows)
    for tile_index,out in enumerate(result,1):
        for j,m in enumerate(marks):
            expected=regional if m==0 and tile_index==2 else original if m==0 else negative
            observed=seen[(tile_index-1)*len(marks)+j]
            assert observed[0]==m
            assert torch.equal(observed[1],expected["crossattn"])
            assert torch.equal(observed[2],expected["vector"])
            assert torch.all(out[j]==expected["vector"].mean())
    for k,v in initial.items():
        assert torch.equal(c[k],v)
    assert c["transformer_options"]["cond_or_uncond"]==marks


def test_sdxl_prepare_conditioning(monkeypatch):
    import sys
    from anima_hires_fix.regional import prepare_conditioning
    class Conditioning(list):
        def __init__(self,prompts,**kw):
            super().__init__(prompts)
            self.__dict__.update(kw)
    modules=types.ModuleType("modules")
    modules.processing=types.SimpleNamespace(opt_f=8)
    modules.prompt_parser=types.SimpleNamespace(SdConditioning=Conditioning,
        get_multicond_prompt_list=lambda source:(None,source,None),
        get_learned_conditioning_prompt_schedules=lambda source,*args:[[(10,t)] for t in source])
    modules.sd_samplers=types.SimpleNamespace(find_sampler_config=lambda _:None)
    # Anima-specific reference option should not prevent SDXL.
    modules.shared=types.SimpleNamespace(opts=types.SimpleNamespace(anima_do_reference=True))
    monkeypatch.setitem(sys.modules,"modules",modules)
    base=dict(crossattn=torch.ones(154,4),vector=torch.ones(6))
    term=types.SimpleNamespace(weight=1,schedules=[types.SimpleNamespace(cond=base)])
    seen=[]
    def encode(prompts):
        assert len(prompts)==1
        assert prompts.copy_from.width==64 and prompts.copy_from.height==96
        seen.extend(prompts)
        return dict(crossattn=torch.full((1,77,4),2.),vector=torch.full((1,6),3.))
    p=types.SimpleNamespace(sd_model=types.SimpleNamespace(is_sdxl=True,get_learned_conditioning=encode),
        hr_c=types.SimpleNamespace(batch=[[term]]),hr_upscale_to_x=64,hr_upscale_to_y=96,
        hr_distilled_cfg=3.5,extra_generation_params={},hr_prompts=["quality, face, garden"],
        hr_second_pass_steps=10,steps=10,firstpass_steps=10,hr_sampler_name=None,sampler_name="Euler")
    cfg=types.SimpleNamespace(tile_core=4,tile_pad=1,region_blacklist="1,2: face")
    x=torch.zeros(1,4,12,8)
    windows,conds,baseline=prepare_conditioning(p,x,cfg,lambda _:None)
    assert seen==["quality, garden"]
    assert set(conds)=={1,2}
    assert conds[1]["crossattn"].shape==(77,4)
    assert torch.equal(conds[1]["vector"],torch.full((6,),3.))
    assert torch.equal(baseline["crossattn"],base["crossattn"])
    cfg.region_blacklist="1: face, (face:1.3)"
    _, edited, _ = prepare_conditioning(p,x,cfg,lambda _:None)
    assert set(edited)=={1}
    assert seen[-1]=="quality, (face:1.3), garden"
    with pytest.raises(ValueError,match="batch size 1"):
        prepare_conditioning(p,x.repeat(2,1,1,1),cfg,lambda _:None)

def test_toggle_tags():
    original = "masterpiece, (blue eyes:1.2), blonde_hair, garden"
    text, removed, added = toggle_prompt(original, ["BLUE EYES", "blonde hair", "(red hair:1.3)", "red_hair", "clouds"])
    assert text == "masterpiece, garden, (red hair:1.3), clouds"
    assert removed == ["(blue eyes:1.2)", "blonde_hair"]
    assert added == ["(red hair:1.3)", "clouds"]
    assert toggle_prompt(original, []) == (original, [], [])
    assert toggle_prompt("", ["garden"])[0] == "garden"
    assert toggle_prompt("hair, hair", ["hair"])[0] == ""
    for tag in ("<lora:example:1>", "[a:b:5]", "a AND b", "[a|b]"):
        with pytest.raises(ValueError,match="static tags"):
            toggle_prompt(original,[tag])


def test_adaptive_example():
    fixed=tile_plan(304,208,96,32)
    adaptive=tile_plan(304,208,96,32,True)
    assert len(fixed.windows)==6
    assert (adaptive.width,adaptive.height,adaptive.overlap)==(136,184,64)
    assert [w.box for w in adaptive.windows]==[(0,0,136,184),(72,0,208,184),(0,120,136,304),(72,120,208,304)]
    _, report=preview_map(1664,2432,96,32,"1: face",adaptive=True)
    assert "4 windows" in report and "1088 × 1472" in report and "toggle: face" in report


@pytest.mark.parametrize("h,w",[(304,208),(208,304),(384,288),(49,208),(208,49),(64,64),(11,13),(8,200),(100,100),(302,216)])
@pytest.mark.parametrize("core,pad",[(96,32),(128,48),(48,0)])
def test_adaptive_geometry(h,w,core,pad):
    plan=tile_plan(h,w,core,pad,True)
    side=core+2*pad
    assert plan.width*plan.height <= side**2
    assert max(plan.width,plan.height)<=side*3//2
    coverage=torch.zeros(h,w,dtype=torch.int32)
    for window in plan.windows:
        assert 0<=window.x<window.x+window.w<=w
        assert 0<=window.y<window.y+window.h<=h
        coverage[window.y:window.y+window.h,window.x:window.x+window.w]+=1
    assert coverage.min()>=1
    for axis,extent in (("x",plan.windows[0].w),("y",plan.windows[0].h)):
        offsets=sorted({getattr(win,axis) for win in plan.windows})
        assert all(extent-(b-a)>=plan.overlap for a,b in zip(offsets,offsets[1:]))


def test_rectangular_gaussian():
    from anima_hires_fix.regional import rectangular_gaussian, configure_adaptive_weights
    for w,h in [(8,200),(200,8),(136,184),(160,160)]:
        weights=rectangular_gaussian(w,h)
        assert weights.shape==(h,w)
        assert weights.isfinite().all() and weights.min()>0
        native=types.SimpleNamespace(get_weight=lambda *_:None, weights=torch.empty(1))
        configure_adaptive_weights(native)
        assert torch.equal(native.get_weight(w,h),weights)


@pytest.mark.parametrize("rules",[
    ["(blue eyes:1.3)"],["blue eyes","(blue eyes:1.3)"],
    ["(blue eyes:1.3)","blue_eyes"],["(blue eyes:1.1)","(blue eyes:1.3)"],
])
def test_reweight_tags(rules):
    original="masterpiece, (blue eyes:0.8), garden"
    text,removed,added=toggle_prompt(original,rules)
    assert text=="masterpiece, (blue eyes:1.3), garden"
    assert removed==["(blue eyes:0.8)"] and added==["(blue eyes:1.3)"]


def test_weight_reset_and_removal():
    assert toggle_prompt("a, hair, b",["(hair:1.5)"])[0]=="a, (hair:1.5), b"
    assert toggle_prompt("a, (hair:1.5), b",["(hair:1)"])[0]=="a, (hair:1), b"
    assert toggle_prompt("a, (hair:1.5), b",["hair"])[0]=="a, b"
    assert toggle_prompt("a, (hair:1.5), b",["(hair:1.50)"])==("a, b",["(hair:1.5)"],[])
    assert toggle_prompt("a, hair, (hair:0.8), b",["(hair:1.3)"])[0]=="a, (hair:1.3), b"
    assert toggle_prompt("a, b",["(hair:1.5)"])[0]=="a, b, (hair:1.5)"
    assert toggle_prompt("a, (hair:1.3), b",["((hair:1.5))"])[0]=="a, ((hair:1.5)), b"


def test_preview_exact_boundaries():
    # No overlap: tile 2 and 4 must be outlined on the exact left edge.
    image, _ = preview_map(128,128,8,0,"",factor=8,inset=False)
    assert image.getpixel((64,50))==tile_color(2)
    assert image.getpixel((64,114))==tile_color(4)

def test_same_weight_and_preview_report():
    from anima_hires_fix.regional import edit_prompt
    original = "masterpiece, (blue eyes:1.3), blonde hair, garden"
    result, removed, added, reweighted = edit_prompt(original, ["(blue eyes:1.30)", "(garden:0.8)", "red ribbon"])
    assert result == "masterpiece, blonde hair, (garden:0.8), red ribbon"
    assert removed == ["(blue eyes:1.3)"]
    assert added == ["red ribbon"]
    assert reweighted == [("garden", "(garden:0.8)")]
    assert edit_prompt("hair", ["(hair:1)"])[0] == ""
    assert edit_prompt("(hair)", ["(hair:1.1)"])[0] == ""
    assert edit_prompt("((hair))", ["(hair:1.21)"])[0] == ""
    _, report = preview_map(1664,2432,96,32,"1: (blue eyes:1.30), (garden:0.8), red ribbon",prompt=original)
    assert "Added: red ribbon" in report and "Removed: (blue eyes:1.3)" in report
    assert "Reweighted: garden → (garden:0.8)" in report
    assert "Tile 2:" in report and "full Hires prompt" in report


def test_preview_inset_config():
    im,_ = preview_map(128,128,8,0,"",factor=8,inset=True)
    assert im.getpixel((66,50))==tile_color(2)
    assert im.getpixel((64,50))!=tile_color(2)
