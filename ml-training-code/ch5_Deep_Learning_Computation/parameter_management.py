"""d2l 5.2 参数管理：访问参数、初始化、参数共享。"""
import torch
from torch import nn


def block1():
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4), nn.ReLU())


def block2():
    net = nn.Sequential()
    for i in range(4):
        net.add_module(f'block {i}', block1())
    return net


def init_normal(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, mean=0, std=0.01)
        nn.init.zeros_(m.bias)


def init_xavier(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)


if __name__ == '__main__':
    net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    X = torch.rand(size=(2, 4))
    print('第 0 层权重形状：', tuple(net[0].weight.data.shape))
    print('所有参数：')
    for name, param in net.named_parameters():
        print(' ', name, tuple(param.shape))

    # 自定义初始化：正态分布
    net.apply(init_normal)
    print('正态初始化后第 0 层权重均值（约 0）：', float(net[0].weight.data.mean()))
    assert abs(float(net[0].weight.data.mean())) < 0.01
    # Xavier 初始化
    net.apply(init_xavier)
    print('Xavier 初始化后权重范围：', float(net[0].weight.data.min()),
          float(net[0].weight.data.max()))

    # 参数共享：同一个层用两次，参数是同一个对象
    shared = nn.Linear(8, 8)
    net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), shared,
                        nn.ReLU(), shared, nn.ReLU(), nn.Linear(8, 1))
    net(X)
    print('第 2 层和第 4 层是同一个模块：', net[2] is net[4])
    assert net[2] is net[4]
    # 改一处，另一处跟着变，才是真共享
    net[2].weight.data[0, 0] = 100
    assert float(net[4].weight.data[0, 0]) == 100
    print('改第 2 层权重，第 4 层跟着变：共享生效')

    # 例子：初始化方式影响输出尺度
    torch.manual_seed(0)
    net_default = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))
    net_xavier = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))
    net_xavier.apply(init_xavier)
    X = torch.randn(100, 20)
    print('例子：默认初始化输出 std', round(float(net_default(X).std()), 3),
          '；Xavier 初始化输出 std', round(float(net_xavier(X).std()), 3))
    print('5.2 参数管理：通过')
