from types import SimpleNamespace

import torch
import torch.nn as nn

from models import GTR, SPARC
from utils.losses import ForecastLoss


def configs(**overrides):
    values = dict(
        seq_len=24, pred_len=12, enc_in=7, cycle=24, d_model=32, dropout=0.0,
        use_revin=1, individual=0, gtr_agg=0, sparc_patch_len=8, sparc_dim=16,
        sparc_latents=4, sparc_dropout=0.0, sparc_temperature=0.2, sparc_bands=4,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_sparc_starts_exactly_at_gtr():
    for bands in (1, 4):
        cfg = configs(sparc_bands=bands)
        torch.manual_seed(123)
        baseline = GTR.Model(cfg).eval()
        torch.manual_seed(123)
        model = SPARC.Model(cfg).eval()
        x = torch.randn(3, cfg.seq_len, cfg.enc_in)
        cycle_index = torch.tensor([0, 3, 9])
        with torch.no_grad():
            torch.testing.assert_close(model(x, cycle_index), baseline(x, cycle_index),
                                       rtol=0, atol=0)


def test_paper_configuration_has_1841_parameters():
    cfg = configs(seq_len=96, sparc_patch_len=16, sparc_dim=32, sparc_latents=8)
    model = SPARC.Model(cfg)
    assert sum(p.numel() for p in model.SPARC.parameters()) == 1841
    # The count does not depend on the number of channels.
    model = SPARC.Model(configs(seq_len=96, enc_in=883, sparc_patch_len=16,
                                sparc_dim=32, sparc_latents=8))
    assert sum(p.numel() for p in model.SPARC.parameters()) == 1841


def test_shape_and_decoder_gradient():
    cfg = configs(seq_len=25)
    model = SPARC.Model(cfg).train()
    output = model(torch.randn(2, cfg.seq_len, cfg.enc_in), torch.tensor([0, 4]))
    assert output.shape == (2, cfg.pred_len, cfg.enc_in)
    output.square().mean().backward()
    gradient = model.SPARC.patch_decoder.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_bands_sum_back_to_the_input():
    x = torch.randn(2, 5, 96, dtype=torch.float64)
    edges = SPARC.band_edges(96, 4)
    assert edges[0] == 0 and edges[-1] == 49 and len(edges) == 5
    parts = SPARC.split_bands(x, edges)
    assert parts.shape == (2, 5, 4, 96)
    torch.testing.assert_close(parts.sum(dim=2), x, rtol=0, atol=1e-10)


def test_sparc_is_channel_permutation_equivariant():
    module = SPARC.Model(configs()).SPARC.eval()
    with torch.no_grad():
        module.patch_decoder.weight.normal_(std=0.1)
    x = torch.randn(2, 7, 24)
    perm = torch.randperm(7)
    with torch.no_grad():
        torch.testing.assert_close(module(x[:, perm]), module(x)[:, perm], rtol=1e-5, atol=1e-6)


def test_band_embedding_receives_gradient_once_mixing_is_active():
    model = SPARC.Model(configs()).train()
    with torch.no_grad():
        model.SPARC.patch_decoder.weight.normal_(std=0.1)
    model(torch.randn(2, 24, 7), torch.tensor([0, 4])).square().mean().backward()
    grad = model.SPARC.band_emb.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_default_loss_matches_mse_and_fdl1_is_differentiable():
    pred, true = torch.randn(4, 12, 7), torch.randn(4, 12, 7)
    assert torch.allclose(ForecastLoss('mse', 0.0)(pred, true), nn.MSELoss()(pred, true))
    pred.requires_grad_(True)
    loss = ForecastLoss('mae', 0.5)(pred, true)
    loss.backward()
    assert torch.isfinite(loss) and pred.grad is not None
