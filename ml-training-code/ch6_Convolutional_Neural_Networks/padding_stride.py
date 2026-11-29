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
    print('6.3 填充和步幅：通过')
