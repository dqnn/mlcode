"""d2l 5.4 自定义层：不带参数的层、带参数的层。"""
import torch
from torch import nn
from torch.nn import functional as F


class CenteredLayer(nn.Module):
    """不带参数的层：输入减去均值。"""

    def __init__(self):
        super().__init__()

    def forward(self, X):
        return X - X.mean()


class MyLinear(nn.Module):
    """带参数的层：手写全连接层。"""

    def __init__(self, in_units, units):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_units, units))
        self.bias = nn.Parameter(torch.randn(units,))

    def forward(self, X):
        # 注意：不要写 self.weight.data，.data 会把参数从计算图里摘掉，
        # 梯度传不到 weight，优化器就训不动这一层
        return torch.matmul(X, self.weight) + self.bias


if __name__ == '__main__':
    layer = CenteredLayer()
    out = layer(torch.FloatTensor([1, 2, 3, 4, 5]))
    assert abs(float(out.mean())) < 1e-6
    print('CenteredLayer 输出均值：', float(out.mean()))

    net = nn.Sequential(MyLinear(64, 8), MyLinear(8, 1))
    X = torch.rand(2, 64)
    assert net(X).shape == (2, 1)
    print('MyLinear 串联输出形状：', tuple(net(X).shape))

    # 和 nn.Linear 对照：同一组权重，前向结果一致
    linear = nn.Linear(5, 3)
    my = MyLinear(5, 3)
    my.weight.data = linear.weight.data.T.clone()
    my.bias.data = linear.bias.data.clone()
    X = torch.rand(2, 5)
    assert torch.allclose(my(X), linear(X), atol=1e-6)
    print('MyLinear 与 nn.Linear 前向一致')
    print('5.4 自定义层：通过')
