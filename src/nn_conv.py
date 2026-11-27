"""卷积网络版（torch CPU）。和 nn.py 的全连接版本接口一致，可在管道里互换。

结构：输入 N_PLANES × 10 × 9 → 3×3 卷积 → 若干残差块（3×3 卷积 + BN）→
策略头用一对 1×1 卷积分别给出"起始格特征"和"落点特征"，两者点积得到
90×90 的着法打分；价值头用 1×1 卷积压到 32 通道，再接两层全连接出 tanh。

为什么要卷积：棋盘是网格，局部关系（马腿、炮架、车线、控制格）在平移下是
同一套模式。全连接把这些模式在每个格子上分别学一遍，等于把样本需求乘了 90。
1×1 卷积给出的"起始格 × 落点"点积同时保留了"哪个子从哪走"和"走到哪个格"。

环境变量：CONV_CH（通道数，默认 64）、CONV_BLOCKS（残差块数，默认 4）。
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from xiangqi import N_PLANES

N_IN = N_PLANES * 90
N_POL = 90 * 90
CH = int(os.environ.get("CONV_CH", 64))
BLOCKS = int(os.environ.get("CONV_BLOCKS", 4))
HEAD_CH = int(os.environ.get("CONV_HEAD", 32))
VAL_FC = int(os.environ.get("CONV_VAL_FC", 256))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 4)))


class _Block(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class _Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Conv2d(N_PLANES, CH, 3, padding=1, bias=False)
        self.inb = nn.BatchNorm2d(CH)
        self.blocks = nn.Sequential(*[_Block(CH) for _ in range(BLOCKS)])
        self.pf = nn.Conv2d(CH, HEAD_CH, 1, bias=False)
        self.pt = nn.Conv2d(CH, HEAD_CH, 1, bias=False)
        self.vc = nn.Conv2d(CH, HEAD_CH, 1, bias=False)
        self.v1 = nn.Linear(HEAD_CH * 90, VAL_FC)
        self.v2 = nn.Linear(VAL_FC, 1)

    def trunk(self, x):
        h = F.relu(self.inb(self.inp(x)))
        return self.blocks(h)

    def forward(self, x):
        h = self.trunk(x)
        pf = self.pf(h).flatten(2)                     # (B,H,90) 起始格
        pt = self.pt(h).flatten(2)                     # (B,H,90) 落点
        logits = torch.bmm(pf.transpose(1, 2), pt)     # (B,90,90)
        logits = logits.reshape(x.shape[0], N_POL)
        v = F.relu(self.v1(self.vc(h).flatten(1)))
        return logits, torch.tanh(self.v2(v))


class ConvNet:
    """接口与 nn.Net 对齐：p / train_step / evaluate_sparse / save / load / copy_from。"""

    def __init__(self, seed=0):
        torch.manual_seed(seed)
        self.net = _Body()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=1e-4)
        self.t = 0

    # ---------------------------------------------------------------- 权重视图
    @property
    def p(self):
        """按名字返回 numpy 视图，便于外部（learner / 诊断脚本）读取。"""
        return {k: v.detach().numpy() for k, v in self.net.state_dict().items()}

    def copy_from(self, other):
        self.net.load_state_dict(other.net.state_dict())

    def save(self, path):
        if path.endswith(".tmp.npz"):
            real = path[:-8] + ".npz"
        else:
            real = path
        np.savez(real, **{k: v.cpu().numpy() for k, v in self.net.state_dict().items()})

    @classmethod
    def load(cls, path):
        net = cls(0)
        d = np.load(path)
        sd = net.net.state_dict()
        if "inp.weight" not in d.files:
            raise ValueError(f"{path} 是全连接权重，不能载入卷积网络")
        for k in sd:
            if k in d.files and d[k].shape == sd[k].shape:
                sd[k] = torch.from_numpy(d[k].astype(np.float32))
        net.net.load_state_dict(sd)
        return net

    # ---------------------------------------------------------------- 前向
    def forward(self, x):
        """x: (B, N_IN) -> logits (B,8100), value (B,1)，numpy 进出。"""
        self.net.eval()
        with torch.no_grad():
            xb = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).reshape(
                -1, N_PLANES, 10, 9)
            logits, v = self.net(xb)
        return logits.numpy(), v.numpy()

    def evaluate_sparse(self, feats, idx):
        """稀疏特征下标 -> (只在这几个着法上的概率, 局面价值)。"""
        v = np.zeros(N_IN, dtype=np.float32)
        v[feats] = 1.0
        self.net.eval()
        with torch.no_grad():
            xb = torch.from_numpy(v).reshape(1, N_PLANES, 10, 9)
            logits, val = self.net(xb)
        sub = logits[0].numpy()[idx]
        sub = sub - sub.max()
        e = np.exp(sub)
        return e / e.sum(), float(val[0, 0])

    # ---------------------------------------------------------------- 训练
    def train_step(self, x, pi, z, lr=1e-3, weight_decay=1e-4, policy_weight=1.0,
                   pmask=None, vmask=None):
        self.t += 1
        self.net.train()
        xb = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).reshape(
            -1, N_PLANES, 10, 9)
        pib = torch.from_numpy(np.ascontiguousarray(pi, dtype=np.float32))
        zb = torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32)).reshape(-1, 1)
        logits, val = self.net(xb)
        lp = -(pib * F.log_softmax(logits, dim=1)).sum(1)
        if pmask is not None:
            lp = lp * torch.from_numpy(np.ascontiguousarray(pmask, dtype=np.float32)).reshape(-1)
        lp = lp.mean() * policy_weight
        lv = (val - zb) ** 2
        if vmask is not None:
            lv = lv * torch.from_numpy(np.ascontiguousarray(vmask, dtype=np.float32)).reshape(-1, 1)
        lv = lv.mean()
        for g in self.opt.param_groups:
            g["lr"] = lr
            g["weight_decay"] = weight_decay
        self.opt.zero_grad(set_to_none=True)
        (lp + lv).backward()
        self.opt.step()
        return float(lp), float(lv)

    def train_value(self, x, z, lr=2e-3):
        self.net.train()
        xb = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).reshape(
            -1, N_PLANES, 10, 9)
        zb = torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32)).reshape(-1, 1)
        _, val = self.net(xb)
        loss = ((val - zb) ** 2).mean()
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        return float(loss)
