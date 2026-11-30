"""C 内核加速的卷积网络包装：接口与 ConvNet 完全一致，只有前向换成 C。

用法：环境变量 EVAL=c 时，nn.py 会把 Net 换成这里的 FastConv。
训练仍然走 numpy（train_step 直接委托给内部 ConvNet），只把推理加速——
搜索里 90% 的时间是一次前向，而训练是一次一个 batch 的反向，两者不冲突。

权重同步：每次 load(ckpt) 时把 npz 导成 C 能读的平坦 float32 再 xq_load。
1.4MB 的导出约 10ms，相对一局几分钟可以忽略。
"""
import ctypes
import os
import tempfile

import numpy as np

from nn_conv_np import ConvNet

LIB = os.environ.get("XQ_LIB", "/root/xiangqi-c/libxq.so")


def _dump(ckpt, out):
    """按 weights_t 的字段顺序导出（同类参数集中，不按块交错）。"""
    d = np.load(ckpt)
    order = ["in_W", "in_b"]
    order += [f"b{k}_W1" for k in range(3)]
    order += [f"b{k}_b1" for k in range(3)]
    order += [f"b{k}_W2" for k in range(3)]
    order += [f"b{k}_b2" for k in range(3)]
    order += ["pf_W", "pt_W", "vc_W", "v1_W", "v1_b", "v2_W", "v2_b"]
    with open(out, "wb") as f:
        for key in order:
            f.write(np.ascontiguousarray(d[key], dtype=np.float32).tobytes())


class FastConv(ConvNet):
    _lib = None

    @classmethod
    def lib(cls):
        if cls._lib is None:
            L = ctypes.CDLL(LIB)
            L.xq_load.argtypes = [ctypes.c_char_p]
            L.xq_load.restype = ctypes.c_int
            L.xq_eval_batch.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_float),
                                        ctypes.POINTER(ctypes.c_float)]
            cls._lib = L
        return cls._lib

    def __init__(self, seed=0):
        super().__init__(seed=seed)
        self._dirty = True
        self._bin = None
        self._buf_logits = None
        self._buf_val = None

    # ------------------------------------------------------------ 权重同步
    def _sync(self):
        """把当前 self.p 写到临时文件并让 C 载入（不经过 npz，省一次序列化）。"""
        if self._bin is None:
            fd, path = tempfile.mkstemp(suffix=".bin", prefix="xq_w_")
            os.close(fd)
            self._bin = path
        order = ["in_W", "in_b"]
        order += [f"b{k}_W1" for k in range(3)]
        order += [f"b{k}_b1" for k in range(3)]
        order += [f"b{k}_W2" for k in range(3)]
        order += [f"b{k}_b2" for k in range(3)]
        order += ["pf_W", "pt_W", "vc_W", "v1_W", "v1_b", "v2_W", "v2_b"]
        with open(self._bin, "wb") as f:
            for key in order:
                f.write(np.ascontiguousarray(self.p[key], dtype=np.float32).tobytes())
        if not self.lib().xq_load(self._bin.encode()):
            raise RuntimeError("C 内核载入权重失败")
        self._dirty = False

    # ------------------------------------------------------------ 前向
    def forward(self, x):
        xb = x if (isinstance(x, np.ndarray) and x.dtype == np.float32 and x.flags["C_CONTIGUOUS"]
                   and x.size % (23 * 90) == 0) else np.ascontiguousarray(x, dtype=np.float32)
        xb = xb.reshape(-1, 23 * 90)
        B = xb.shape[0]
        if getattr(self, "_dirty", True):
            self._sync()
        if self._buf_logits is None or self._buf_logits.shape[0] < B:
            self._buf_logits = np.zeros((max(B, 8), 8100), np.float32)
            self._buf_val = np.zeros(max(B, 8), np.float32)
        P = ctypes.POINTER(ctypes.c_float)
        self.lib().xq_eval_batch(xb.ctypes.data_as(P), B,
                                 self._buf_logits.ctypes.data_as(P),
                                 self._buf_val.ctypes.data_as(P))
        return self._buf_logits[:B].copy(), self._buf_val[:B].reshape(B, 1).copy()

    # ------------------------------------------------------------ 存取
    @classmethod
    def load(cls, path):
        net = cls()
        base = ConvNet.load(path)
        net.p = base.p
        net.m = base.m
        net.v = base.v
        net._sync()
        return net

    def save(self, path):
        ConvNet.save(self, path)

    def copy_from(self, other):
        ConvNet.copy_from(self, other)
        self._dirty = True

    # 训练侧：numpy 反向，训完把 C 的副本标脏，下次前向重新同步
    def train_step(self, *a, **kw):
        out = ConvNet.train_step(self, *a, **kw)
        self._dirty = True
        return out

    def train_value(self, *a, **kw):
        out = ConvNet.train_value(self, *a, **kw)
        self._dirty = True
        return out

    def __del__(self):
        try:
            if self._bin and os.path.exists(self._bin):
                os.unlink(self._bin)
        except Exception:
            pass
