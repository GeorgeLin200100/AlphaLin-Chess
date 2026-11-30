"""卷积网络的 numpy 实现（不依赖 torch，机器上装不了 torch 的 CPU 轮子）。

结构和 nn_conv.py 一致：3×3 卷积 + 残差块，策略头用一对 1×1 卷积分别给出
"起始格特征"和"落点特征"，点积成 90×90 的着法打分；价值头 1×1 卷积 + 两层全连接。

为什么值得试：棋盘是网格，马腿、炮架、车线、控制格这些局部关系在平移下是同一套
模式。全连接把每个格子当成独立输入，同样的模式要在 90 个位置各学一遍。

卷积用 im2col 变矩阵乘，反向也走矩阵乘，numpy 能吃到 BLAS。
"""
import os

import numpy as np

from xiangqi import N_PLANES

N_IN = N_PLANES * 90
N_POL = 90 * 90
CH = int(os.environ.get("CONV_CH", 40))
BLOCKS = int(os.environ.get("CONV_BLOCKS", 4))
HEAD_CH = int(os.environ.get("CONV_HEAD", 16))
VAL_FC = int(os.environ.get("CONV_VAL_FC", 192))
H, W = 10, 9


def _im2col(x, pad=1):
    """(B,C,H,W) -> (B, C*9, H*W)"""
    B, C = x.shape[0], x.shape[1]
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    cols = np.empty((B, C, 3, 3, H, W), np.float32)
    for i in range(3):
        for j in range(3):
            cols[:, :, i, j] = xp[:, :, i:i + H, j:j + W]
    return cols.reshape(B, C * 9, H * W)


def _col2im(dcols, C, pad=1):
    """(B, C*9, H*W) -> (B,C,H,W)"""
    B = dcols.shape[0]
    d = dcols.reshape(B, C, 3, 3, H, W)
    dxp = np.zeros((B, C, H + 2 * pad, W + 2 * pad), np.float32)
    for i in range(3):
        for j in range(3):
            dxp[:, :, i:i + H, j:j + W] += d[:, :, i, j]
    return dxp[:, :, pad:pad + H, pad:pad + W]


class ConvNet:
    """接口与 nn.Net 对齐：p / train_step / evaluate_sparse / save / load / copy_from。"""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)

        def he(fan_in, shape):
            return (rng.standard_normal(shape) * np.sqrt(2.0 / fan_in)).astype(np.float32)

        p = {}
        p["in_W"] = he(N_PLANES * 9, (CH, N_PLANES * 9))
        p["in_b"] = np.zeros(CH, np.float32)
        for k in range(BLOCKS):
            p[f"b{k}_W1"] = he(CH * 9, (CH, CH * 9))
            p[f"b{k}_b1"] = np.zeros(CH, np.float32)
            p[f"b{k}_W2"] = he(CH * 9, (CH, CH * 9))
            p[f"b{k}_b2"] = np.zeros(CH, np.float32)
        p["pf_W"] = he(CH, (HEAD_CH, CH))
        p["pt_W"] = he(CH, (HEAD_CH, CH))
        p["vc_W"] = he(CH, (HEAD_CH, CH))
        p["v1_W"] = he(HEAD_CH * 90, (HEAD_CH * 90, VAL_FC))
        p["v1_b"] = np.zeros(VAL_FC, np.float32)
        # 最后一层必须小初始化：它接的是 4320 个全正激活，He 初始化会把输出直接推到
        # tanh 的饱和区，饱和后梯度为 0，价值头就永远学不回来了
        p["v2_W"] = (rng.standard_normal((VAL_FC, 1)) * 0.01).astype(np.float32)
        p["v2_b"] = np.zeros(1, np.float32)
        self.p = p
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}
        self.t = 0

    # ------------------------------------------------------------ 骨干
    def _conv(self, cols, Wm, b):
        return np.einsum("oc,bcl->bol", Wm, cols, optimize=True) + b[None, :, None]

    def _trunk(self, x):
        """x: (B,N_PLANES,H,W) -> h: (B,CH,H,W)，cache 里存反向要用的中间量。"""
        B = x.shape[0]
        cols = _im2col(x)
        z = self._conv(cols, self.p["in_W"], self.p["in_b"])          # (B,CH,L)
        h = np.maximum(z, 0).reshape(B, CH, H, W)
        cache = [(cols, z)]
        for k in range(BLOCKS):
            c1 = _im2col(h)
            z1 = self._conv(c1, self.p[f"b{k}_W1"], self.p[f"b{k}_b1"])
            a1 = np.maximum(z1, 0).reshape(B, CH, H, W)
            c2 = _im2col(a1)
            z2 = self._conv(c2, self.p[f"b{k}_W2"], self.p[f"b{k}_b2"])
            s = h.reshape(B, CH, H * W) + z2     # 残差相加之后才过 relu
            h = np.maximum(s, 0).reshape(B, CH, H, W)
            cache.append([c1, z1, c2, z2, s])
        return h, cache

    def _heads(self, h):
        B = h.shape[0]
        pfm = np.einsum("oc,bchw->bohw", self.p["pf_W"], h, optimize=True).reshape(B, HEAD_CH, 90)
        ptm = np.einsum("oc,bchw->bohw", self.p["pt_W"], h, optimize=True).reshape(B, HEAD_CH, 90)
        logits = np.einsum("bhi,bhj->bij", pfm, ptm, optimize=True).reshape(B, N_POL)
        vc = np.einsum("oc,bchw->bohw", self.p["vc_W"], h, optimize=True).reshape(B, HEAD_CH * 90)
        mu = vc.mean(axis=1, keepdims=True)
        sd = vc.std(axis=1, keepdims=True) + 1e-5
        vcn = (vc - mu) / sd                      # 逐样本标准化，防止常数项把 tanh 打饱和
        g1 = vcn @ self.p["v1_W"] + self.p["v1_b"]
        k1 = np.maximum(g1, 0)
        val = np.tanh(k1 @ self.p["v2_W"] + self.p["v2_b"])
        return logits, val, (pfm, ptm, vc, vcn, sd, g1, k1)

    def forward(self, x):
        self.net_mode = "eval"
        xb = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, N_PLANES, H, W)
        h, _ = self._trunk(xb)
        logits, val, _ = self._heads(h)
        return logits, val

    def evaluate_sparse(self, feats, idx):
        buf = getattr(self, "_in_buf", None)
        if buf is None:
            buf = np.zeros(N_IN, np.float32)
            self._in_buf = buf
        else:
            buf[:] = 0.0
        buf[feats] = 1.0
        x = buf
        logits, val = self.forward(x[None, :])
        sub = logits[0][idx]
        sub = sub - sub.max()
        e = np.exp(sub)
        return e / e.sum(), float(val[0, 0])

    # ------------------------------------------------------------ 训练
    def _adam(self, name, g, lr, wd):
        b1_, b2_ = 0.9, 0.999
        self.m[name] = b1_ * self.m[name] + (1 - b1_) * g
        self.v[name] = b2_ * self.v[name] + (1 - b2_) * g * g
        lr_t = lr * np.sqrt(1 - b2_ ** self.t) / (1 - b1_ ** self.t)
        self.p[name] -= (lr_t * self.m[name] / (np.sqrt(self.v[name]) + 1e-8)
                         + lr * wd * self.p[name]).astype(np.float32)

    def train_step(self, x, pi, z, lr=1e-3, weight_decay=1e-4, policy_weight=1.0,
                   pmask=None, vmask=None):
        self.t += 1
        B = x.shape[0]
        xb = np.ascontiguousarray(x, dtype=np.float32).reshape(B, N_PLANES, H, W)
        h, cache = self._trunk(xb)
        logits, val, hc = self._heads(h)
        pfm, ptm, vc, vcn, sd, g1, k1 = hc

        # ---- 策略
        lg = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(lg)
        prob = e / e.sum(axis=1, keepdims=True)
        lp = float(-(pi * np.log(prob + 1e-9)).sum(axis=1).mean())
        dlog = (prob - pi) * (policy_weight / B)
        if pmask is not None:
            dlog *= pmask.reshape(-1, 1)
        dlog3 = dlog.reshape(B, 90, 90)
        dpfm = np.einsum("bij,bhj->bhi", dlog3, ptm, optimize=True)
        dptm = np.einsum("bij,bhi->bhj", dlog3, pfm, optimize=True)
        dW_pf = np.einsum("bohw,bchw->oc", dpfm.reshape(B, HEAD_CH, 10, 9), h, optimize=True)
        dW_pt = np.einsum("bohw,bchw->oc", dptm.reshape(B, HEAD_CH, 10, 9), h, optimize=True)
        dh = (np.einsum("oc,bohw->bchw", self.p["pf_W"], dpfm.reshape(B, HEAD_CH, 10, 9), optimize=True)
              + np.einsum("oc,bohw->bchw", self.p["pt_W"], dptm.reshape(B, HEAD_CH, 10, 9), optimize=True))

        # ---- 价值
        lv_raw = (val - z.reshape(-1, 1)) ** 2
        if vmask is not None:
            lv_raw = lv_raw * vmask.reshape(-1, 1)
        lv = float(lv_raw.mean())
        dv = 2 * (val - z.reshape(-1, 1)) * (1 - val ** 2) / B
        if vmask is not None:
            dv *= vmask.reshape(-1, 1)
        dW_v2 = k1.T @ dv
        db_v2 = dv.sum(0)
        dk1 = dv @ self.p["v2_W"].T
        dg1 = dk1 * (g1 > 0)
        dW_v1 = vcn.T @ dg1
        db_v1 = dg1.sum(0)
        dvcn = dg1 @ self.p["v1_W"].T
        dvc = (dvcn - dvcn.mean(axis=1, keepdims=True)
               - vcn * (dvcn * vcn).mean(axis=1, keepdims=True)) / sd     # 标准化层的反向
        dvc = dvc.reshape(B, HEAD_CH, 10, 9)
        dW_vc = np.einsum("bohw,bchw->oc", dvc, h, optimize=True)
        dh = dh + np.einsum("oc,bohw->bchw", self.p["vc_W"], dvc, optimize=True)

        # ---- 回传到残差块
        dh3 = dh.reshape(B, CH, H * W)
        for k in reversed(range(BLOCKS)):
            c1, z1, c2, z2, s = cache[k + 1]
            ds = dh3 * (s > 0)
            dW2 = np.einsum("bol,bcl->oc", ds, c2, optimize=True)
            db2 = ds.sum((0, 2))
            da1 = np.einsum("oc,bol->bcl", self.p[f"b{k}_W2"], ds, optimize=True)
            da1 = _col2im(da1, CH)                               # (B,CH,H,W)
            dz1 = da1.reshape(B, CH, H * W) * (z1 > 0)
            dW1 = np.einsum("bol,bcl->oc", dz1, c1, optimize=True)
            db1 = dz1.sum((0, 2))
            dhin = np.einsum("oc,bol->bcl", self.p[f"b{k}_W1"], dz1, optimize=True)
            dh3 = ds + _col2im(dhin, CH).reshape(B, CH, H * W)    # 短路 + 残差支路
            for name, g in ((f"b{k}_W1", dW1), (f"b{k}_b1", db1),
                            (f"b{k}_W2", dW2), (f"b{k}_b2", db2)):
                self._adam(name, g, lr, weight_decay)

        cols, z0 = cache[0]
        dz0 = dh3 * (z0 > 0)
        dW_in = np.einsum("bol,bcl->oc", dz0, cols, optimize=True)
        db_in = dz0.sum((0, 2))
        self._adam("in_W", dW_in, lr, weight_decay)
        self._adam("in_b", db_in, lr, weight_decay)
        for name, g in (("pf_W", dW_pf), ("pt_W", dW_pt), ("vc_W", dW_vc),
                        ("v1_W", dW_v1), ("v1_b", db_v1), ("v2_W", dW_v2), ("v2_b", db_v2)):
            self._adam(name, g, lr, weight_decay)
        return lp, lv

    def train_value(self, x, z, lr=2e-3):
        """只训价值（子力热启动用）：策略头不参与，梯度也不回传到它的权重。"""
        self.t += 1
        B = x.shape[0]
        xb = np.ascontiguousarray(x, dtype=np.float32).reshape(B, N_PLANES, H, W)
        h, cache = self._trunk(xb)
        logits, val, hc = self._heads(h)
        pfm, ptm, vc, vcn, sd, g1, k1 = hc
        loss = float(((val - z.reshape(-1, 1)) ** 2).mean())
        dv = 2 * (val - z.reshape(-1, 1)) * (1 - val ** 2) / B
        dW_v2 = k1.T @ dv
        db_v2 = dv.sum(0)
        dk1 = dv @ self.p["v2_W"].T
        dg1 = dk1 * (g1 > 0)
        dW_v1 = vcn.T @ dg1
        db_v1 = dg1.sum(0)
        dvcn = dg1 @ self.p["v1_W"].T
        dvc = (dvcn - dvcn.mean(axis=1, keepdims=True)
               - vcn * (dvcn * vcn).mean(axis=1, keepdims=True)) / sd     # 标准化层的反向
        dvc = dvc.reshape(B, HEAD_CH, 10, 9)
        dW_vc = np.einsum("bohw,bchw->oc", dvc, h, optimize=True)
        dh = np.einsum("oc,bohw->bchw", self.p["vc_W"], dvc, optimize=True)
        dh3 = dh.reshape(B, CH, H * W)
        for k in reversed(range(BLOCKS)):
            c1, z1, c2, z2, s = cache[k + 1]
            ds = dh3 * (s > 0)
            dW2 = np.einsum("bol,bcl->oc", ds, c2, optimize=True)
            db2 = ds.sum((0, 2))
            da1 = _col2im(np.einsum("oc,bol->bcl", self.p[f"b{k}_W2"], ds, optimize=True), CH)
            dz1 = da1.reshape(B, CH, H * W) * (z1 > 0)
            dW1 = np.einsum("bol,bcl->oc", dz1, c1, optimize=True)
            db1 = dz1.sum((0, 2))
            dhin = np.einsum("oc,bol->bcl", self.p[f"b{k}_W1"], dz1, optimize=True)
            dh3 = ds + _col2im(dhin, CH).reshape(B, CH, H * W)
            for name, g in ((f"b{k}_W1", dW1), (f"b{k}_b1", db1),
                            (f"b{k}_W2", dW2), (f"b{k}_b2", db2)):
                self._adam(name, g, lr, 0.0)
        cols, z0 = cache[0]
        dz0 = dh3 * (z0 > 0)
        self._adam("in_W", np.einsum("bol,bcl->oc", dz0, cols, optimize=True), lr, 0.0)
        self._adam("in_b", dz0.sum((0, 2)), lr, 0.0)
        for name, g in (("vc_W", dW_vc), ("v1_W", dW_v1), ("v1_b", db_v1),
                        ("v2_W", dW_v2), ("v2_b", db_v2)):
            self._adam(name, g, lr, 0.0)
        return loss

    # ------------------------------------------------------------ 存取
    def copy_from(self, other):
        for k in self.p:
            self.p[k][...] = other.p[k]

    def save(self, path):
        np.savez(path, **self.p)

    @classmethod
    def load(cls, path):
        net = cls(0)
        d = np.load(path)
        if "in_W" not in d.files:
            raise ValueError(f"{path} 不是卷积权重")
        for k in net.p:
            if k in d.files and d[k].shape == net.p[k].shape:
                net.p[k] = d[k].astype(np.float32)
        return net
