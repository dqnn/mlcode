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
    print('5.5 读写文件：通过')
