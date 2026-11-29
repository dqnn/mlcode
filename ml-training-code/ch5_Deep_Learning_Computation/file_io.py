"""d2l 5.5 读写文件：存取张量、存取模型参数。"""
import tempfile
import torch
from torch import nn


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        # 存取张量
        x = torch.arange(4)
        torch.save(x, tmp + '/x-file')
        x2 = torch.load(tmp + '/x-file', weights_only=True)
        assert torch.equal(x, x2)
        print('张量存取一致：', x2.tolist())

        # 存取张量列表 / 字典
        y = torch.zeros(4)
        torch.save([x, y], tmp + '/x-files')
        x2, y2 = torch.load(tmp + '/x-files', weights_only=True)
        assert torch.equal(x, x2) and torch.equal(y, y2)
        mydict = {'x': x, 'y': y}
        torch.save(mydict, tmp + '/mydict')
        mydict2 = torch.load(tmp + '/mydict', weights_only=True)
        assert torch.equal(mydict['x'], mydict2['x'])
        print('张量列表 / 字典存取一致')

        # 存取模型参数
        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.hidden = nn.Linear(20, 256)
                self.output = nn.Linear(256, 10)

            def forward(self, x):
                return self.output(torch.relu(self.hidden(x)))

        net = MLP()
        X = torch.randn(size=(2, 20))
        Y = net(X)
        torch.save(net.state_dict(), tmp + '/mlp.params')
        clone = MLP()
        clone.load_state_dict(torch.load(tmp + '/mlp.params', weights_only=True))
        assert torch.allclose(clone(X), Y)
        print('模型参数存取后前向一致')

        # 例子：断点续训——训 5 步存盘，加载后接着训，loss 继续降
        net = MLP()
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        loss_fn = nn.CrossEntropyLoss()
        X = torch.randn(64, 20)
        y = torch.randint(0, 10, (64,))
        for _ in range(5):
            opt.zero_grad()
            l = loss_fn(net(X), y)
            l.backward()
            opt.step()
        l_mid = float(l.detach())
        torch.save({'net': net.state_dict(), 'opt': opt.state_dict()},
                   tmp + '/checkpoint')
        net2 = MLP()
        opt2 = torch.optim.Adam(net2.parameters(), lr=0.01)
        ckpt = torch.load(tmp + '/checkpoint', weights_only=True)
        net2.load_state_dict(ckpt['net'])
        opt2.load_state_dict(ckpt['opt'])
        assert torch.allclose(net2(X), net(X))
        for _ in range(5):
            opt2.zero_grad()
            l = loss_fn(net2(X), y)
            l.backward()
            opt2.step()
        print(f'例子：断点续训，存盘时 loss {l_mid:.2f}，接着训 5 步后 {float(l.detach()):.2f}')
        assert float(l.detach()) < l_mid
    print('5.5 读写文件：通过')
