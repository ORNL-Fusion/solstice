"""unet: output layout, and identity with the reference network (when solpex is installed)."""
import pytest

torch = pytest.importorskip("torch")

from solstice.models import build_model  # noqa: E402


def _net(**kw):
    cfg = dict(param_dim=5, out_features=4, ny=36, nx=96, base=8, n_cells=36 * 96)
    cfg.update(kw)
    net = build_model("unet", cfg).eval()
    for p in net.parameters():          # FiLM starts at identity: give every layer a value
        torch.nn.init.normal_(p, std=0.2)
    return net


def test_cell_order():
    net = _net()
    p = torch.randn(3, 5)
    img, rows = net.image(p), net(params=p, x=None, edge_index=None)
    assert rows.shape == (3 * 36 * 96, 4)
    rows = rows.reshape(3, 96, 36, 4)                       # (case, ix, iy, field)
    assert torch.equal(rows[1, 70, 20], img[1, :, 20, 70])


def test_needs_structured_mesh():
    with pytest.raises(ValueError):
        build_model("unet", dict(param_dim=5, out_features=4, ny=36, nx=96, n_cells=3000))


@pytest.mark.parametrize("depth", [2, 3])
def test_same_network_as_solpex(depth):
    solpex = pytest.importorskip("solpex.models")
    torch.manual_seed(0)
    ref = solpex.UNet(in_ch=1, out_ch=4, base=8, P=5, film_hidden=128, depth=depth).eval()
    for p in ref.parameters():
        torch.nn.init.normal_(p, std=0.2)
    net = build_model("unet", dict(param_dim=5, out_features=4, ny=36, nx=96, base=8, depth=depth))
    net.load_solpex(ref.state_dict())
    net.eval()
    p = torch.randn(2, 5)
    with torch.no_grad():
        assert torch.allclose(net.image(p), ref(torch.ones(2, 1, 36, 96), params=p), atol=1e-6, rtol=1e-5)
