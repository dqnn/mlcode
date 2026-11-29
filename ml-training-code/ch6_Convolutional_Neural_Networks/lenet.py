"""d2l 6.6 卷积神经网络 LeNet：在 Fashion-MNIST 上训练 10 个 epoch（Adam）。"""
import os
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils import data
from torchvision import datasets, transforms


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, X):
        X = F.avg_pool2d(F.sigmoid(self.conv1(X)), 2)
        X = F.avg_pool2d(F.sigmoid(self.conv2(X)), 2)
        X = X.reshape(-1, 16 * 5 * 5)
        X = F.sigmoid(self.fc1(X))
        X = F.sigmoid(self.fc2(X))
        return self.fc3(X)


def evaluate_accuracy(net, data_iter):
    net.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in data_iter:
            correct += (net(X).argmax(dim=1) == y).sum().item()
            total += y.numel()
    net.train()
    return correct / total


if __name__ == '__main__':
    torch.manual_seed(0)
    data_root = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             '..', 'data', 'fashion-mnist')
    trans = transforms.ToTensor()
    train_set = datasets.FashionMNIST(root=data_root, train=True,
                                      transform=trans, download=True)
    test_set = datasets.FashionMNIST(root=data_root, train=False,
                                     transform=trans, download=True)
    # 随机子集（注意：Fashion-MNIST 是按类别顺序存放的，不能直接取前 N 个）
    train_idx = torch.randperm(len(train_set))[:20000]
    test_idx = torch.randperm(len(test_set))[:2000]
    train_set = data.Subset(train_set, train_idx)
    test_set = data.Subset(test_set, test_idx)
    train_iter = data.DataLoader(train_set, batch_size=256, shuffle=True)
    test_iter = data.DataLoader(test_set, batch_size=256)

    net = LeNet()
    print('LeNet 参数量：', sum(p.numel() for p in net.parameters()))
    loss = nn.CrossEntropyLoss()
    # 注意：不要用 d2l 原版的 SGD(lr=0.9)。实测各层梯度量级差几千倍
    # （conv1 约 1e-4，fc3 约 0.5），普通 SGD 同一个学习率顾不过来，
    # loss 会一直卡在 ln(10)≈2.3。Adam 按参数自适应步长，才能训动。
    trainer = torch.optim.Adam(net.parameters(), lr=0.01)
    for epoch in range(10):
        for X, y in train_iter:
            trainer.zero_grad()
            l = loss(net(X), y)
            l.backward()
            trainer.step()
        print(f'epoch {epoch + 1}, train loss {float(l.detach()):.3f}')
    acc = evaluate_accuracy(net, test_iter)
    print(f'test acc: {acc:.4f}')
    assert acc > 0.75, acc

    # 例子：训完看 5 张测试图的预测
    classes = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    net.eval()
    with torch.no_grad():
        for i in range(5):
            x, y = test_set[i]
            pred = net(x.unsqueeze(0)).argmax(dim=1).item()
            print(f'例子：第 {i + 1} 张：真实 {classes[y]}，预测 {classes[pred]}')
    print('6.6 卷积神经网络 LeNet：通过')
