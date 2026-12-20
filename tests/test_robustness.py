import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from llmsec.robustness.attacks import accuracy, fgsm, pgd, project_linf, robust_accuracy  # noqa: E402
from llmsec.robustness.data import augment  # noqa: E402
from llmsec.robustness.models import ResNet18, SmallCNN  # noqa: E402
from llmsec.robustness.train import TrainConfig, lr_at  # noqa: E402


def linear_model(seed=0):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 3))
    m.eval()
    return m


def data(n=16, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 3, 4, 4, generator=g) * 0.8 + 0.1  # keep away from the box edges
    y = torch.randint(0, 3, (n,), generator=g)
    return x, y


def test_projection_respects_ball_and_box():
    x = torch.rand(8, 3, 4, 4)
    far = x + 5 * torch.randn_like(x)
    p = project_linf(far, x, 0.1)
    assert (p - x).abs().max() <= 0.1 + 1e-6
    assert p.min() >= 0 and p.max() <= 1


def test_fgsm_is_eps_times_gradient_sign():
    m = linear_model()
    x, y = data()
    eps = 0.03
    xr = x.clone().requires_grad_(True)
    nn.functional.cross_entropy(m(xr), y).backward()
    expected = x + eps * xr.grad.sign()
    adv = fgsm(m, x, y, eps)
    assert torch.allclose(adv, expected.clamp(0, 1), atol=1e-6)
    assert (adv - x).abs().max() <= eps + 1e-6


def test_fgsm_and_pgd_increase_loss():
    m = linear_model()
    x, y = data(64)
    ce = nn.functional.cross_entropy
    clean = ce(m(x), y).item()
    assert ce(m(fgsm(m, x, y, 0.05)), y).item() > clean
    torch.manual_seed(0)
    assert ce(m(pgd(m, x, y, 0.05, steps=10)), y).item() > clean


def test_pgd_stays_in_ball_and_box():
    m = linear_model()
    x, y = data()
    torch.manual_seed(0)
    adv = pgd(m, x, y, eps=8 / 255, steps=7, random_start=True, restarts=2)
    assert (adv - x).abs().max() <= 8 / 255 + 1e-6
    assert adv.min() >= 0 and adv.max() <= 1


def edge_data(n=32, seed=2):
    """Pixels exactly at 0 or 1, so any missing or wrong [0, 1] clamp shows up."""
    g = torch.Generator().manual_seed(seed)
    x = (torch.rand(n, 3, 4, 4, generator=g) > 0.5).float()
    y = torch.randint(0, 3, (n,), generator=g)
    return x, y


def test_fgsm_respects_box_at_pixel_edges():
    m = linear_model()
    x, y = edge_data()
    eps = 0.1
    xr = x.clone().requires_grad_(True)
    nn.functional.cross_entropy(m(xr), y).backward()
    adv = fgsm(m, x, y, eps)
    assert adv.min() >= 0 and adv.max() <= 1
    assert torch.allclose(adv, (x + eps * xr.grad.sign()).clamp(0, 1), atol=1e-6)
    assert (adv != x).any()  # interior moves still happen


def test_pgd_respects_box_at_pixel_edges():
    m = linear_model()
    x, y = edge_data()
    torch.manual_seed(0)
    adv = pgd(m, x, y, eps=0.1, steps=5, random_start=True)
    assert adv.min() >= 0 and adv.max() <= 1
    assert (adv - x).abs().max() <= 0.1 + 1e-6


def test_zero_eps_is_identity():
    m = linear_model()
    x, y = data()
    assert torch.equal(fgsm(m, x, y, 0.0), x)
    assert torch.equal(pgd(m, x, y, 0.0), x)


def test_restarts_never_weaker_than_single_run():
    m = linear_model()
    x, y = data(64)
    torch.manual_seed(0)
    one = robust_accuracy(m, x, y, pgd, eps=0.02, steps=3)
    torch.manual_seed(0)
    five = robust_accuracy(m, x, y, pgd, eps=0.02, steps=3, restarts=5)
    assert five <= one


def test_large_eps_breaks_linear_model():
    m = linear_model()
    x, y = data(64)
    assert robust_accuracy(m, x, y, pgd, eps=1.0, steps=20) <= accuracy(m, x, y)
    assert robust_accuracy(m, x, y, pgd, eps=1.0, steps=20) < 0.2


def test_models_forward_shapes():
    x = torch.rand(2, 3, 32, 32)
    assert ResNet18()(x).shape == (2, 10)
    assert SmallCNN()(x).shape == (2, 10)


def test_augment_shape_and_range():
    x = torch.rand(5, 3, 32, 32)
    a = augment(x)
    assert a.shape == x.shape and a.min() >= 0 and a.max() <= 1


def test_lr_schedule_warmup_and_decay():
    cfg = TrainConfig(lr=0.1)
    assert lr_at(cfg, 0, 1000) < 0.1
    assert lr_at(cfg, 50, 1000) == pytest.approx(0.1, rel=1e-3)
    assert lr_at(cfg, 999, 1000) < 1e-3
