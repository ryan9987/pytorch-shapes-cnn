import os
import sys
import subprocess
import pytest


def test_demo_runs():
    demo_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'demo.py'))
    res = subprocess.run([sys.executable, demo_path], capture_output=True)
    if res.returncode != 0:
        print('STDOUT:\n', res.stdout.decode(errors='ignore'))
        print('STDERR:\n', res.stderr.decode(errors='ignore'))
    assert res.returncode == 0


def test_smallcnn_forward():
    torch = pytest.importorskip('torch')
    from model import SmallCNN, count_params

    model = SmallCNN()
    model.eval()
    x = torch.randn(4, 1, 32, 32)
    out = model(x)

    # output shape should be (batch, num_classes)
    assert out.shape[0] == 4
    assert out.shape[1] == 2
    # no NaNs
    assert torch.isfinite(out).all()
    # params > 0
    assert count_params(model) > 0
