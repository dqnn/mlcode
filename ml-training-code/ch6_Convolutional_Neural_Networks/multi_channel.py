"""d2l 6.4 多输入多输出通道：逐通道卷积再求和，1x1 卷积等价于全连接层。"""
import torch
from torch import nn

from conv2d_from_scratch import corr2d


def corr2d_multi_in(X, K):
    """多输入通道：每个通道分别卷积，再相加。"""
    return sum(corr2d(x, k) for x, k in zip(X, K))


def corr2d_multi_in_out(X, K):
    """多输出通道：对每个输出通道做一次多输入卷积，再堆起来。"""
    return torch.stack([corr2d_multi_in(X, k) for k in K], 0)


def corr2d_multi_in_out_1x1(X, K):
    """1x1 卷积：等价于对每个像素做全连接层。"""
    c_i, h, w = X.shape
    c_o = K.shape[0]
    X = X.reshape((c_i, h * w))
    K = K.reshape((c_o, c_i))
    Y = torch.matmul(K, X)
    return Y.reshape((c_o, h, w))


if __name__ == '__main__':
    X = torch.tensor([[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
                      [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]])
    K = torch.tensor([[[0.0, 1.0], [2.0, 3.0]], [[1.0, 2.0], [3.0, 4.0]]])
    out = corr2d_multi_in(X, K)
    print('多输入通道输出：\n', out)
    assert out.shape == (2, 2)
    # 和 nn.Conv2d 对照
    conv = nn.Conv2d(2, 1, kernel_size=2, bias=False)
    conv.weight.data = K.reshape(1, 2, 2, 2)
    assert torch.allclose(conv(X.reshape(1, 2, 3, 3)).reshape(2, 2), out)
    print('多输入通道与 nn.Conv2d 一致')

    K = torch.stack((K, K + 1, K + 2), 0)
    out = corr2d_multi_in_out(X, K)
    assert out.shape == (3, 2, 2)
    conv = nn.Conv2d(2, 3, kernel_size=2, bias=False)
    conv.weight.data = K
    assert torch.allclose(conv(X.reshape(1, 2, 3, 3)).reshape(3, 2, 2), out)
    print('多输出通道与 nn.Conv2d 一致，输出形状：', tuple(out.shape))

    X = torch.normal(0, 1, (3, 3, 3))
    K = torch.normal(0, 1, (2, 3, 1, 1))
    Y1 = corr2d_multi_in_out_1x1(X, K)
    Y2 = corr2d_multi_in_out(X, K)
    assert Y1.shape == Y2.shape == (2, 3, 3)
    assert torch.allclose(Y1, Y2)
    print('1x1 卷积两种写法一致，输出形状：', tuple(Y1.shape))

    # 例子：1x1 卷积把 RGB 三通道混成一通道灰度图
    X = torch.rand(3, 4, 4)
    K = torch.tensor([[[[1.0 / 3]], [[1.0 / 3]], [[1.0 / 3]]]])  # (1, 3, 1, 1)
    Y = corr2d_multi_in_out_1x1(X, K)
    print('例子：RGB', tuple(X.shape), '-> 灰度', tuple(Y.shape))
    assert torch.allclose(Y[0], X.mean(dim=0))
    print('灰度值 = 三通道均值')
    print('6.4 多输入多输出通道：通过')
