import torch
from models import N_FEATURES, SEQ_LEN, build_model, count_params


def batch(B=4, real=40):
    x = torch.randn(B, SEQ_LEN, N_FEATURES)
    fm = torch.zeros(B, SEQ_LEN); fm[:, :real] = 1
    return x, fm


def test_output_shape_both_models():
    # why: both classifiers must return one logit per class for a (B,64,142) batch
    x, fm = batch()
    for name in ("cnn_transformer", "gru"):
        assert build_model(name, 151).eval()(x, fm).shape == (4, 151)


def test_default_size_matches_report():
    # why: the report quotes ~1.4M parameters; a silent architecture change should fail loudly
    assert 1_300_000 < count_params(build_model("cnn_transformer", 151)) < 1_500_000


def test_padding_frames_do_not_change_output():
    # why: padded frames are masked everywhere (conv, attention, pooling); garbage there must not leak into logits
    torch.manual_seed(0)
    x, fm = batch()
    for name in ("cnn_transformer", "gru"):
        m = build_model(name, 10).eval()
        y1 = m(x, fm)
        x2 = x.clone(); x2[:, 40:] = torch.randn_like(x2[:, 40:]) * 100
        assert torch.allclose(y1, m(x2, fm), atol=1e-4), name


def test_gradients_flow():
    # why: guards against a detached graph / dead layer: every parameter must receive a gradient
    x, fm = batch()
    m = build_model("cnn_transformer", 10)
    m(x, fm).sum().backward()
    assert all(p.grad is not None for p in m.parameters())
