"""d2l 6.2 图像卷积：手写二维互相关运算、卷积层，学一个边缘检测核。"""
import torch
from torch import nn
import torch.nn.functional as F


def corr2d(X, K):
    """二维互相关运算。"""
    h, w = K.shape
    Y = torch.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (X[i:i + h, j:j + w] * K).sum()
    return Y


class Conv2D(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(kernel_size))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return corr2d(x, self.weight) + self.bias


if __name__ == '__main__':
    X = torch.ones((6, 8))
    X[:, 2:6] = 0
    K = torch.tensor([[1.0, -1.0]])
    Y = corr2d(X, K)
    print('边缘检测结果：\n', Y)
    assert Y[0, 1] == 1 and Y[0, 5] == -1  # 左右两条边

    # 和 PyTorch 的 conv2d 对照
    X = torch.rand(5, 6)
    K = torch.rand(2, 3)
    assert torch.allclose(corr2d(X, K), F.conv2d(X.reshape(1, 1, 5, 6),
                                                 K.reshape(1, 1, 2, 3)).reshape(4, 4))
    print('手写 corr2d 与 F.conv2d 一致')

    # 学一个卷积核：从输入 X 拟合出目标 Y
    conv2d = Conv2D((1, 2))
    X = torch.ones((6, 8))
    X[:, 2:6] = 0
    Y = corr2d(X, torch.tensor([[1.0, -1.0]]))
    for i in range(10):
        Y_hat = conv2d(X)
        l = (Y_hat - Y) ** 2
        conv2d.zero_grad()
        l.sum().backward()
        conv2d.weight.data[:] -= 3e-2 * conv2d.weight.grad
        if (i + 1) % 2 == 0:
            print(f'epoch {i + 1}, loss {float(l.sum().detach()):.3f}')
    print('学到的卷积核（应接近 [1, -1]）：', conv2d.weight.data.reshape(-1).tolist())
    assert abs(float(conv2d.weight.data[0, 0]) - 1) < 0.1
    assert abs(float(conv2d.weight.data[0, 1]) + 1) < 0.1

    # 例子：用 [1, -1] 核在一张小图上找竖边，# 是左边缘，- 是右边缘
    img = torch.zeros((8, 8))
    img[2:6, 3:6] = 1  # 中间一个白色方块

    def show(t):
        for row in t:
            print(''.join('#' if float(v) > 0.5 else ('-' if float(v) < -0.5 else '.')
                          for v in row))

    print('例子：原图')
    show(img)
    print('竖边检测结果：')
    show(corr2d(img, torch.tensor([[1.0, -1.0]])))
    print('6.2 图像卷积：通过')
