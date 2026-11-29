"""d2l 6.5 汇聚层：手写最大汇聚和平均汇聚。"""
import torch
import torch.nn.functional as F


def pool2d(X, pool_size, mode='max'):
    p_h, p_w = pool_size
    Y = torch.zeros((X.shape[0] - p_h + 1, X.shape[1] - p_w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            if mode == 'max':
                Y[i, j] = X[i:i + p_h, j:j + p_w].max()
            elif mode == 'avg':
                Y[i, j] = X[i:i + p_h, j:j + p_w].mean()
    return Y


if __name__ == '__main__':
    X = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    out = pool2d(X, (2, 2))
    print('最大汇聚 (2, 2)：\n', out)
    assert out.shape == (2, 2) and float(out[0, 0]) == 4.0
    assert torch.allclose(out, F.max_pool2d(X.reshape(1, 1, 3, 3), 2, stride=1).reshape(2, 2))
    print('最大汇聚与 F.max_pool2d 一致')
    out = pool2d(X, (2, 2), 'avg')
    assert float(out[0, 0]) == 2.0
    assert torch.allclose(out, F.avg_pool2d(X.reshape(1, 1, 3, 3), 2, stride=1).reshape(2, 2))
    print('平均汇聚与 F.avg_pool2d 一致')
    # 汇聚没有参数，不改变通道数，只缩小宽高
    X = torch.rand(2, 3, 4)  # 2 通道
    Y = torch.stack([pool2d(x, (2, 2)) for x in X], 0)
    assert Y.shape == (2, 2, 3)
    print('多通道汇聚输出形状：', tuple(Y.shape))

    # 例子：4x4 图里一个亮点，最大汇聚后亮点还在，平均汇聚后被抹平
    X = torch.zeros((4, 4))
    X[1, 1] = 10.0
    print('例子：原图\n', X)
    print('最大汇聚 (2, 2)：\n', pool2d(X, (2, 2)))
    print('平均汇聚 (2, 2)：\n', pool2d(X, (2, 2), 'avg'))
    print('6.5 汇聚层：通过')
