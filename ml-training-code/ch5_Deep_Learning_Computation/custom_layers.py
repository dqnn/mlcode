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

    # 例子：用 MyLinear 搭的网络能正常训练，loss 会降
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(3, 20, generator=g) * 2
    y = torch.randint(0, 3, (300,), generator=g)
    X = centers[y] + torch.randn(300, 20, generator=g)
    net = nn.Sequential(MyLinear(20, 32), nn.ReLU(), MyLinear(32, 3))
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    l0 = float(loss_fn(net(X), y))
    for _ in range(30):
        opt.zero_grad()
        l = loss_fn(net(X), y)
        l.backward()
        opt.step()
    print(f'例子：MyLinear 网络训 30 步，loss {l0:.2f} -> {float(l.detach()):.2f}')
    assert float(l.detach()) < l0
    print('5.4 自定义层：通过')
