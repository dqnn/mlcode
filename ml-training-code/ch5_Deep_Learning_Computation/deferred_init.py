"""d2l 5.3 延后初始化：不知道输入维度时，先建层、第一次前向时再定参数形状。"""
import torch
from torch import nn


if __name__ == '__main__':
    net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))
    print('前向之前第 0 层权重：', net[0].weight)
    assert isinstance(net[0].weight, nn.parameter.UninitializedParameter)
    X = torch.rand(2, 20)
    Y = net(X)
    assert Y.shape == (2, 10)
    print('前向之后第 0 层权重形状：', tuple(net[0].weight.shape))
    assert tuple(net[0].weight.shape) == (256, 20)
    print('5.3 延后初始化：通过')
