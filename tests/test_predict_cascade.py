import torch
from torch import nn

from cardiomri_gpu.inference import predict_cascade


class PointwiseMyo(nn.Module):
    """1x1 convolution: equivariant to flips, so TTA must not change the output."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 2, 1)
        with torch.no_grad():            # myocardium where x >= 0.5: a mask with background,
            self.conv.weight[:] = torch.tensor([-10.0, 10.0]).view(2, 1, 1, 1)
            self.conv.bias[:] = torch.tensor([5.0, -5.0])   # so the distance map is defined

    def forward(self, x):
        return self.conv(x)


class PointwiseScar(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1)

    def forward(self, x):
        probs = torch.softmax(self.conv(x), dim=1)
        return {"probs": probs, "uncertainty": probs[:, :1]}


def test_tta_and_ensemble_of_equivariant_identical_models_change_nothing():
    torch.manual_seed(0)
    models = {"myo": PointwiseMyo(), "scar": PointwiseScar()}
    image = torch.rand(3, 40, 50)
    spacing = (1.5, 1.5, 10.0)
    centre = (19.5, 24.5)
    single = predict_cascade(image, spacing, [models], centre, 60.0, 32)
    tta = predict_cascade(image, spacing, [models], centre, 60.0, 32, tta=True)
    pair = predict_cascade(image, spacing, [models, models], centre, 60.0, 32)
    for other in (tta, pair):
        assert torch.allclose(single.scar, other.scar, atol=1e-5)
        assert torch.allclose(single.myocardium, other.myocardium, atol=1e-5)


def test_myocardium_override_is_what_scarsegnet_sees():
    torch.manual_seed(0)
    models = {"myo": PointwiseMyo(), "scar": PointwiseScar()}
    image = torch.rand(2, 40, 40)
    mask = torch.zeros(2, 40, 40)
    mask[:, 10:30, 10:30] = 1
    out = predict_cascade(image, (1.0, 1.0, 1.0), [models], (19.5, 19.5), 40.0, 40,
                          myocardium_override=mask)
    assert torch.allclose(out.myocardium, mask, atol=1e-5)


def test_refine_mode_runs_scarsegnet_twice_and_keeps_myosegnet_output():
    from cardiomri_gpu.inference import predict_volume_physical
    torch.manual_seed(0)
    models = {"myo": PointwiseMyo(), "scar": PointwiseScar()}
    calls = []
    models["scar"].register_forward_hook(lambda *a: calls.append(1))
    image = torch.rand(2, 40, 40)
    one = predict_cascade(image, (1.0, 1.0, 1.0), [models], (19.5, 19.5), 40.0, 40)
    calls.clear()
    two = predict_cascade(image, (1.0, 1.0, 1.0), [models], (19.5, 19.5), 40.0, 40,
                          myo_mode="refine")
    assert len(calls) == 2
    assert torch.allclose(one.myocardium, two.myocardium)
    full = predict_volume_physical(image, (1.0, 1.0, 1.0), models, "fib", 40.0, 40,
                                   centre=(19.5, 19.5), myo_mode="refine")
    assert torch.allclose(full.scar, two.scar, atol=1e-6)
