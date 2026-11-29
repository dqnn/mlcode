"""d2l 6.3 填充和步幅：输出形状 = (输入 + 2*填充 - 核) / 步幅 + 1。"""
import torch
from torch import nn


def comp_conv2d(conv2d, X):
    X = X.reshape((1, 1) + X.shape)
    Y = conv2d(X)
    return Y.reshape(Y.shape[2:])


if __name__ == '__main__':
    X = torch.rand(size=(8, 8))
    # 填充 1，核 3：输出和输入一样大
    conv2d = nn.Conv2d(1, 1, kernel_size=3, padding=1)
    Y = comp_conv2d(conv2d, X)
    assert Y.shape == (8, 8)
    print('padding=1, kernel=3：(8, 8) ->', tuple(Y.shape))
    # 填充 2，核 5：输出和输入一样大
    conv2d = nn.Conv2d(1, 1, kernel_size=(5, 3), padding=(2, 1))
    Y = comp_conv2d(conv2d, X)
    assert Y.shape == (8, 8)
    print('padding=(2, 1), kernel=(5, 3)：(8, 8) ->', tuple(Y.shape))
    # 步幅 2：输出减半
    conv2d = nn.Conv2d(1, 1, kernel_size=3, padding=1, stride=2)
    Y = comp_conv2d(conv2d, X)
    assert Y.shape == (4, 4)
    print('stride=2：(8, 8) ->', tuple(Y.shape))
    # 步幅 (3, 4)：行列分别算
    conv2d = nn.Conv2d(1, 1, kernel_size=3, padding=1, stride=(3, 4))
    Y = comp_conv2d(conv2d, X)
    assert Y.shape == (3, 2)
    print('stride=(3, 4)：(8, 8) ->', tuple(Y.shape))

    # 例子：两层卷积，有 padding 尺寸不变，没 padding 越卷越小
    X = torch.rand(size=(8, 8))
    keep = [nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.Conv2d(1, 1, kernel_size=3, padding=1)]
    shrink = [nn.Conv2d(1, 1, kernel_size=3), nn.Conv2d(1, 1, kernel_size=3)]
    y1 = comp_conv2d(keep[0], X)
    y2 = comp_conv2d(keep[1], y1)
    print('例子：有 padding：(8, 8) ->', tuple(y1.shape), '->', tuple(y2.shape))
    y1 = comp_conv2d(shrink[0], X)
    y2 = comp_conv2d(shrink[1], y1)
    print('例子：没 padding：(8, 8) ->', tuple(y1.shape), '->', tuple(y2.shape))
    print('6.3 填充和步幅：通过')
