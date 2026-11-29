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

    # 例子：同一个结构，输入维度不同都能用，参数形状第一次前向时才定
    net20 = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))
    net30 = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))
    print('例子：输入 20 维 ->', tuple(net20(torch.rand(2, 20)).shape),
          '；输入 30 维 ->', tuple(net30(torch.rand(2, 30)).shape))
    print('第一层权重形状：20 维输入', tuple(net20[0].weight.shape),
          '；30 维输入', tuple(net30[0].weight.shape))
    print('5.3 延后初始化：通过')
