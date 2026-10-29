"""predict_controls (cv_controls.py) against the control branch of predict_volume_physical."""
import torch

from cardiomri_gpu.inference import predict_controls, predict_volume_physical
from cardiomri_gpu.models import UNet2D


def _setup(key: str):
    torch.manual_seed(0)
    image = torch.rand(4, 48, 56) * 100.0
    net = UNet2D(3 if key == "b25" else 1, 3, channels=(4, 8)).eval()
    return image, net


def test_single_network_matches_predict_volume_physical():
    for key in ("b2", "b25"):
        image, net = _setup(key)
        spacing, centre = (1.5, 1.4, 10.0), (23.0, 30.0)
        ours = predict_controls(image, spacing, [net], key, centre, 140.0, 32)
        reference = predict_volume_physical(image, spacing, {key: net}, key, 140.0, 32,
                                            centre=centre)
        assert torch.allclose(ours.myocardium, reference.myocardium, atol=1e-6)
        assert torch.allclose(ours.scar, reference.scar, atol=1e-6)


def test_ensemble_and_entropy():
    image, net = _setup("b2")
    other = UNet2D(1, 3, channels=(4, 8)).eval()
    spacing, centre = (1.5, 1.4, 10.0), (23.0, 30.0)
    single = [predict_controls(image, spacing, [n], "b2", centre, 140.0, 32) for n in (net, other)]
    both = predict_controls(image, spacing, [net, other], "b2", centre, 140.0, 32)
    assert torch.allclose(both.scar, (single[0].scar + single[1].scar) / 2, atol=1e-6)
    assert torch.allclose(both.uncertainty, (single[0].uncertainty + single[1].uncertainty) / 2,
                          atol=1e-6)
    # normalised entropy lies in [0, 1] inside the ROI (restored outside it as zeros)
    assert float(both.uncertainty.min()) >= -1e-6
    assert float(both.uncertainty.max()) <= 1.0 + 1e-6
