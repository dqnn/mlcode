"""d2l 5.1 层和块：自定义块、自己写 Sequential、嵌套块、控制流。"""
import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.out = nn.Linear(256, 10)

    def forward(self, X):
        return self.out(F.relu(self.hidden(X)))


class MySequential(nn.Module):
    """手写 Sequential：按顺序把模块串起来。"""

    def __init__(self, *args):
        super().__init__()
        for idx, module in enumerate(args):
            self.add_module(str(idx), module)

    def forward(self, X):
        for module in self.children():
            X = module(X)
        return X


class FixedHiddenMLP(nn.Module):
    """带固定随机权重和 while 循环的块，前向里可以有控制流。"""

    def __init__(self):
        super().__init__()
        self.rand_weight = torch.rand((20, 20), requires_grad=False)
        self.linear = nn.Linear(20, 20)

    def forward(self, X):
        X = self.linear(X)
        X = F.relu(torch.mm(X, self.rand_weight) + 1)
        X = self.linear(X)
        while X.abs().sum() > 1:
            X /= 2
        return X.sum()


class NestMLP(nn.Module):
    """嵌套：一个块里装另一个 Sequential。"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(20, 64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.ReLU())
        self.linear = nn.Linear(32, 16)

    def forward(self, X):
        return self.linear(self.net(X))


if __name__ == '__main__':
    X = torch.rand(2, 20)
    net = MLP()
    assert net(X).shape == (2, 10)
    print('MLP 输出形状：', tuple(net(X).shape))

    net = MySequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))
    assert net(X).shape == (2, 10)
    print('MySequential 输出形状：', tuple(net(X).shape))

    net = nn.Sequential(NestMLP(), nn.Linear(16, 20), FixedHiddenMLP())
    out = net(X)
    assert out.dim() == 0  # FixedHiddenMLP 最后返回一个标量
    print('嵌套块 + 控制流输出（标量）：', float(out.detach()))

    # 例子：用自定义块 MLP 在合成数据上训 30 步，loss 能降
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(3, 20, generator=g) * 2
    y = torch.randint(0, 3, (300,), generator=g)
    X = centers[y] + torch.randn(300, 20, generator=g)
    net = MLP()
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    l0 = float(loss_fn(net(X), y))
    for _ in range(30):
        opt.zero_grad()
        l = loss_fn(net(X), y)
        l.backward()
        opt.step()
    print(f'例子：MLP 训 30 步，loss {l0:.2f} -> {float(l.detach()):.2f}')
    assert float(l.detach()) < l0
    print('5.1 层和块：通过')
