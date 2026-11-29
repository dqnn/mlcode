"""ch5/ch6 unit test：只测逻辑，不下载数据、不训完整模型。"""
import os
import sys

import pytest
import torch
from torch import nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'ch5_Deep_Learning_Computation'))
sys.path.insert(0, os.path.join(HERE, '..', 'ch6_Convolutional_Neural_Networks'))

from layers_and_blocks import MLP, MySequential, FixedHiddenMLP, NestMLP  # noqa: E402
from parameter_management import init_normal, init_xavier  # noqa: E402
from custom_layers import CenteredLayer, MyLinear  # noqa: E402
from conv2d_from_scratch import corr2d, Conv2D  # noqa: E402
from padding_stride import comp_conv2d  # noqa: E402
from multi_channel import corr2d_multi_in, corr2d_multi_in_out, corr2d_multi_in_out_1x1  # noqa: E402
from pooling import pool2d  # noqa: E402
from lenet import LeNet  # noqa: E402


# ---------------- ch5 ----------------
def test_mlp_forward_shape():
    assert MLP()(torch.rand(2, 20)).shape == (2, 10)


def test_my_sequential_forward_shape():
    net = MySequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))
    assert net(torch.rand(2, 20)).shape == (2, 10)


def test_fixed_hidden_mlp_returns_scalar():
    out = FixedHiddenMLP()(torch.rand(2, 20))
    assert out.dim() == 0


def test_nest_mlp_shape():
    assert NestMLP()(torch.rand(2, 20)).shape == (2, 16)


def test_parameter_access_and_init():
    net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    assert tuple(net[0].weight.shape) == (8, 4)
    net.apply(init_normal)
    assert abs(float(net[0].weight.data.mean())) < 0.05
    net.apply(init_xavier)
    assert net[0].weight.data.abs().max().item() > 0


def test_parameter_sharing():
    shared = nn.Linear(8, 8)
    net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), shared,
                        nn.ReLU(), shared, nn.ReLU(), nn.Linear(8, 1))
    net(torch.rand(2, 4))
    assert net[2] is net[4]
    net[2].weight.data[0, 0] = 100
    assert float(net[4].weight.data[0, 0]) == 100


def test_deferred_init():
    net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))
    assert isinstance(net[0].weight, nn.parameter.UninitializedParameter)
    assert net(torch.rand(2, 20)).shape == (2, 10)
    assert tuple(net[0].weight.shape) == (256, 20)


def test_centered_layer():
    out = CenteredLayer()(torch.FloatTensor([1, 2, 3, 4, 5]))
    assert abs(float(out.mean())) < 1e-6


def test_my_linear_matches_nn_linear():
    linear = nn.Linear(5, 3)
    my = MyLinear(5, 3)
    my.weight.data = linear.weight.data.T.clone()
    my.bias.data = linear.bias.data.clone()
    X = torch.rand(2, 5)
    assert torch.allclose(my(X), linear(X), atol=1e-6)


def test_my_linear_trains():
    """回归测试：MyLinear 的 forward 必须让梯度流通（不能用 .data），否则训不动。"""
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(3, 20, generator=g) * 2
    y = torch.randint(0, 3, (300,), generator=g)
    X = centers[y] + torch.randn(300, 20, generator=g)
    net = nn.Sequential(MyLinear(20, 32), nn.ReLU(), MyLinear(32, 3))
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    l0 = loss_fn(net(X), y).item()
    for _ in range(30):
        opt.zero_grad()
        l = loss_fn(net(X), y)
        l.backward()
        opt.step()
    assert l.item() < l0, (l0, l.item())


def test_file_io_round_trip(tmp_path):
    x = torch.arange(4)
    torch.save(x, str(tmp_path / 'x-file'))
    assert torch.equal(x, torch.load(str(tmp_path / 'x-file'), weights_only=True))
    mydict = {'x': x, 'y': torch.zeros(4)}
    torch.save(mydict, str(tmp_path / 'mydict'))
    assert torch.equal(mydict['x'], torch.load(str(tmp_path / 'mydict'), weights_only=True)['x'])

    class SmallMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = nn.Linear(20, 8)
            self.output = nn.Linear(8, 2)

        def forward(self, x):
            return self.output(torch.relu(self.hidden(x)))

    net = SmallMLP()
    X = torch.randn(2, 20)
    Y = net(X)
    torch.save(net.state_dict(), str(tmp_path / 'mlp.params'))
    clone = SmallMLP()
    clone.load_state_dict(torch.load(str(tmp_path / 'mlp.params'), weights_only=True))
    assert torch.allclose(clone(X), Y)


# ---------------- ch6 ----------------
def test_corr2d_matches_conv2d():
    X = torch.rand(5, 6)
    K = torch.rand(2, 3)
    expected = F.conv2d(X.reshape(1, 1, 5, 6), K.reshape(1, 1, 2, 3)).reshape(4, 4)
    assert torch.allclose(corr2d(X, K), expected)


def test_corr2d_edge_detection():
    X = torch.ones((6, 8))
    X[:, 2:6] = 0
    Y = corr2d(X, torch.tensor([[1.0, -1.0]]))
    assert Y[0, 1] == 1 and Y[0, 5] == -1


def test_conv2d_learns_edge_kernel():
    X = torch.ones((6, 8))
    X[:, 2:6] = 0
    Y = corr2d(X, torch.tensor([[1.0, -1.0]]))
    conv2d = Conv2D((1, 2))
    for _ in range(10):
        Y_hat = conv2d(X)
        l = (Y_hat - Y) ** 2
        conv2d.zero_grad()
        l.sum().backward()
        conv2d.weight.data[:] -= 3e-2 * conv2d.weight.grad
    assert abs(float(conv2d.weight.data[0, 0]) - 1) < 0.1
    assert abs(float(conv2d.weight.data[0, 1]) + 1) < 0.1


def test_padding_stride_shapes():
    X = torch.rand(size=(8, 8))
    assert comp_conv2d(nn.Conv2d(1, 1, kernel_size=3, padding=1), X).shape == (8, 8)
    assert comp_conv2d(nn.Conv2d(1, 1, kernel_size=3, padding=1, stride=2), X).shape == (4, 4)
    assert comp_conv2d(nn.Conv2d(1, 1, kernel_size=3, padding=1, stride=(3, 4)), X).shape == (3, 2)


def test_multi_in_matches_conv2d():
    X = torch.tensor([[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
                      [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]])
    K = torch.tensor([[[0.0, 1.0], [2.0, 3.0]], [[1.0, 2.0], [3.0, 4.0]]])
    out = corr2d_multi_in(X, K)
    conv = nn.Conv2d(2, 1, kernel_size=2, bias=False)
    conv.weight.data = K.reshape(1, 2, 2, 2)
    assert torch.allclose(conv(X.reshape(1, 2, 3, 3)).reshape(2, 2), out)


def test_multi_in_out_matches_conv2d():
    X = torch.tensor([[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
                      [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]])
    K = torch.tensor([[[0.0, 1.0], [2.0, 3.0]], [[1.0, 2.0], [3.0, 4.0]]])
    K = torch.stack((K, K + 1, K + 2), 0)
    out = corr2d_multi_in_out(X, K)
    assert out.shape == (3, 2, 2)
    conv = nn.Conv2d(2, 3, kernel_size=2, bias=False)
    conv.weight.data = K
    assert torch.allclose(conv(X.reshape(1, 2, 3, 3)).reshape(3, 2, 2), out)


def test_1x1_conv_equivalence():
    X = torch.normal(0, 1, (3, 3, 3))
    K = torch.normal(0, 1, (2, 3, 1, 1))
    Y1 = corr2d_multi_in_out_1x1(X, K)
    Y2 = corr2d_multi_in_out(X, K)
    assert Y1.shape == Y2.shape == (2, 3, 3)
    assert torch.allclose(Y1, Y2)


def test_pool2d_matches_torch():
    X = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    assert torch.allclose(pool2d(X, (2, 2)),
                          F.max_pool2d(X.reshape(1, 1, 3, 3), 2, stride=1).reshape(2, 2))
    assert torch.allclose(pool2d(X, (2, 2), 'avg'),
                          F.avg_pool2d(X.reshape(1, 1, 3, 3), 2, stride=1).reshape(2, 2))


def test_lenet_forward_shape():
    assert LeNet()(torch.rand(2, 1, 28, 28)).shape == (2, 10)


def test_lenet_training_step_reduces_loss():
    """不用下载数据：合成数据上跑几步，loss 能降就说明训练循环没问题。"""
    torch.manual_seed(0)
    net = LeNet()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    X = torch.rand(64, 1, 28, 28)
    y = torch.randint(0, 10, (64,))
    first = None
    for _ in range(20):
        opt.zero_grad()
        l = loss_fn(net(X), y)
        if first is None:
            first = l.item()
        l.backward()
        opt.step()
    assert l.item() < first, (first, l.item())


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
