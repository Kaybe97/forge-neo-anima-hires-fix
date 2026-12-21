import pytest
import torch
from anima_hires_fix.noise import guide_noise, _lowpass

@pytest.mark.parametrize('shape', [(2, 4, 32, 40), (2, 4, 1, 32, 40)])
def test_modes(shape):
    g = torch.Generator().manual_seed(42)
    n = torch.randn(shape, generator=g)
    x = torch.randn(shape, generator=g)
    assert guide_noise(n, x) is n
    assert guide_noise(n, x, 'Image-correlated', 0, 0) is n
    for mode in ('Image-correlated',):
        y = guide_noise(n, x, mode, .3, .5)
        assert y.shape == n.shape and y.dtype == n.dtype
        assert torch.isfinite(y).all()
        assert torch.equal(y, guide_noise(n, x, mode, .3, .5))
        torch.testing.assert_close(y.square().mean((-2,-1)), n.square().mean((-2,-1)))
        assert not torch.equal(y, n)
    y = guide_noise(n, x, 'Image-correlated', .5)
    assert (y*x).mean() > (n*x).mean() + .3
    for removed in ('Frequency-selective','Hybrid'):
        with pytest.raises(ValueError,match='Unknown noise mode'):
            guide_noise(n,x,removed)
    assert torch.equal(guide_noise(n,x,'Image-correlated',.5,0),guide_noise(n,x,'Image-correlated',.5,1))

def test_constant_and_small():
    n = torch.randn(1, 2, 1, 2, dtype=torch.float16)
    x = torch.ones_like(n)
    assert torch.equal(guide_noise(n, x, 'Image-correlated', 1), n)
    assert torch.isfinite(guide_noise(n, x, 'Locally normalized', 1, 1, 8)).all()


@pytest.mark.parametrize('shape', [(2, 4, 32, 40), (2, 16, 1, 32, 40)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_new_modes(shape, dtype):
    g = torch.Generator().manual_seed(193)
    n = torch.randn(shape, generator=g).to(dtype)
    source = torch.randn(shape, generator=g).to(dtype)
    before = n.clone()
    source_before = source.clone()
    state = torch.random.get_rng_state()
    for mode in ('Distribution-matched', 'Locally normalized', 'Structural guidance'):
        assert guide_noise(n, source, mode, 0) is n
        result = guide_noise(n, source, mode, .4)
        assert result.shape == n.shape and result.dtype == dtype
        assert torch.isfinite(result).all()
        assert torch.equal(result, guide_noise(n, source, mode, .4))
        assert not torch.equal(result, n)
        torch.testing.assert_close(result.float().square().mean((-2,-1)),
                                   n.float().square().mean((-2,-1)), rtol=.01, atol=.001)
        flat = torch.ones_like(source)
        assert torch.equal(guide_noise(n, flat, mode, 1), n)
    assert torch.equal(n, before) and torch.equal(source, source_before)
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_distribution_exact(dtype):
    g = torch.Generator().manual_seed(123)
    n = torch.randn(2, 4, 64, 64, generator=g).to(dtype)
    x = torch.randn(2, 4, 64, 64, generator=g).to(dtype)
    baseline = n.flatten(-2).sort(-1).values
    out = guide_noise(n, x, 'Distribution-matched', .5, normalize=False)
    assert torch.equal(out.flatten(-2).sort(-1).values, baseline)
    assert torch.equal(out, guide_noise(n, x, 'Distribution-matched', .5, normalize=True))
    assert (out.float()*x.float()).mean() > (n.float()*x.float()).mean() + .3


def test_local_removes_broad_color_bias():
    g = torch.Generator().manual_seed(42)
    n = torch.randn(1, 4, 128, 128, generator=g)
    x = torch.zeros_like(n)
    x[..., 64:] = 4
    x += torch.randn(x.shape, generator=g) * .1
    global_corr = guide_noise(n, x, 'Image-correlated', .5)
    local_corr = guide_noise(n, x, 'Locally normalized', .5)
    def regional_bias(y):
        return (y[..., :48].mean() - y[..., 80:].mean()).abs()
    assert regional_bias(local_corr) < regional_bias(global_corr) * .3


def test_structural_activity_and_sign_invariance():
    g = torch.Generator().manual_seed(17)
    n = torch.randn(1, 4, 64, 96, generator=g)
    x = torch.zeros_like(n)
    x[..., 48:] = torch.randn(x[..., 48:].shape, generator=g)
    out = guide_noise(n, x, 'Structural guidance', .7)
    assert torch.equal(out, guide_noise(n, -x, 'Structural guidance', .7))
    assert out[..., :32].square().mean() < out[..., 64:].square().mean()
    assert out[..., :32].square().mean() < n[..., :32].square().mean()
    assert torch.isfinite(guide_noise(n[..., :1, :1], x[..., :1, :1], 'Structural guidance', 1)).all()


def test_compensation():
    from anima_hires_fix.noise import compensated_correlation
    assert compensated_correlation(.15, .3) == .15
    assert compensated_correlation(.15, .5) == .15
    assert compensated_correlation(.15, .75) == pytest.approx(.1)
    assert compensated_correlation(.3, 1.) == .15
    with pytest.raises(ValueError):
        compensated_correlation(.15, float('nan'))
