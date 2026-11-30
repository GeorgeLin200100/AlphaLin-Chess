"""C 搜索的 ctypes 封装：给 mcts.search 当后端用（环境变量 CSEARCH=1 时启用）。

C 侧一次调用把"走法生成 + 特征 + 网络 + PUCT + 根节点安全过滤"全做完，
Python 只负责把棋盘转成 FEN、把访问次数搬回来。

权重同步（验证性 patch）：
  原版只在第一次调用时 xq_load_all(WEIGHTS)，之后 learner 每轮发布的
  model.npz / 重新 dump 的 xq_weights.bin 都读不进来——进程里永远是启动时
  那份权重。这里改成"每次 search 前 stat 一下权重文件，签名变了就重读"：
  签名 = (st_mtime_ns, st_size, st_ino)，比 mtime 单独用更抗"同秒替换"。
  另外 reload_weights(path) 原来把 path 参数丢了（仍然读 WEIGHTS），已修正。
"""
import ctypes
import os
import subprocess
import sys
import threading
import time

LIB = os.environ.get("XQ_SEARCH_LIB", "/root/xiangqi-c/libxq_all.so")
WEIGHTS = os.environ.get("XQ_SEARCH_WEIGHTS", "/root/xiangqi-c/xq_weights.bin")
# 32 通道 × 3 残差块的权重文件固定字节数：13 个字段合计 340545 个 float32。
# 大小不对说明 dump_weights.py 正写到一半（它是 open(...,"wb") 直写，不是原子替换），
# 此时绝不能读——xq_load 是逐个字段读进全局结构体的，读到半个文件会留下混合权重。
EXPECT_BYTES = int(os.environ.get("XQ_SEARCH_WEIGHT_BYTES", "1362180"))

_lib = None
_loaded = False
_loaded_path = None
_loaded_sig = None
_lock = threading.RLock()


def _sig(path):
    st = os.stat(path)
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _ensure_lib():
    global _lib
    if _lib is None:
        L = ctypes.CDLL(LIB)
        L.xq_load_all.argtypes = [ctypes.c_char_p]
        L.xq_load_all.restype = ctypes.c_int
        L.xq_search_ctx.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_float, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_uint32,
            ctypes.POINTER(_Ctx),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        L.xq_search_ctx.restype = ctypes.c_int
        L.xq_search_ex.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_float, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        L.xq_search_ex.restype = ctypes.c_int
        _lib = L
    return _lib


def _load_locked(path):
    """真正调 xq_load_all，成功后才更新签名。失败时不动 _loaded（下次还会重试）。"""
    global _loaded, _loaded_path, _loaded_sig
    if not os.path.exists(path):
        raise RuntimeError(f"C 搜索权重不存在：{path}（learner 还没发布？）")
    size = os.path.getsize(path)
    if EXPECT_BYTES and size != EXPECT_BYTES:
        raise RuntimeError(
            f"C 搜索权重 {path} 大小 {size} != {EXPECT_BYTES}，"
            "多半是 dump_weights.py 正在写；拒绝载入以免拿到混合权重")
    sig = _sig(path)
    if not _ensure_lib().xq_load_all(path.encode()):
        raise RuntimeError(f"C 搜索载入权重失败：{path}")
    _loaded, _loaded_path, _loaded_sig = True, path, sig
    return _ensure_lib()


def ensure_weights(path=None, retries=3, delay=0.02):
    """权重文件有变化就重读；没变化只花一次 stat。返回可用的库句柄。

    文件正在被写（大小不对）时短暂重试，仍不行就抛错——宁可吵，
    也不要悄悄拿旧权重继续跑。
    """
    path = path or WEIGHTS
    with _lock:
        if _loaded and path == _loaded_path:
            try:
                if _sig(path) == _loaded_sig:
                    return _ensure_lib()
            except OSError:
                pass                      # 文件被挪走/正在替换：走下面重新载入
        last = None
        for i in range(max(1, retries)):
            try:
                return _load_locked(path)
            except RuntimeError as e:
                last = e
                if "大小" not in str(e) and "不存在" not in str(e):
                    raise
                if i + 1 < retries:
                    time.sleep(delay)
        if last is not None:
            raise last
        raise RuntimeError(f"C 搜索载入权重失败：{path}")


def lib(path=None):
    """兼容旧接口：确保库和权重都就绪。"""
    with _lock:
        _ensure_lib()
        return ensure_weights(path)


def reload_weights(path=None):
    """强制重读。path 给定时顺带把全局 WEIGHTS 切过去（原版把 path 丢掉了）。"""
    global WEIGHTS, _loaded
    with _lock:
        if path:
            WEIGHTS = path
        _loaded = False
        return ensure_weights()


def reload_from_checkpoint(ckpt, out=None, dump_script=None):
    """缺失的那一环：把 model.npz 导成 C 能读的 .bin，再让 C 重读。

    dump 到临时文件再 os.replace，避免 C 侧读到写了一半的文件。
    只应在 learner.publish() 这种"单写者"位置调用；actor 只需 ensure_weights()
    自动跟进即可。
    """
    out = out or WEIGHTS
    script = dump_script or os.environ.get(
        "XQ_DUMP_SCRIPT", "/root/xiangqi-c/dump_weights.py")
    tmp = out + f".tmp{os.getpid()}"
    env = {**os.environ, "NET": "conv", "CONV_CH": "32", "CONV_BLOCKS": "3"}
    try:
        subprocess.run([sys.executable, script, ckpt, tmp], check=True, env=env,
                       stdout=subprocess.DEVNULL)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return reload_weights(out)


def weights_info():
    """给日志用：当前 C 侧真正在使用哪份权重。"""
    with _lock:
        return {"path": _loaded_path, "sig": _loaded_sig, "loaded": _loaded}


class _Ctx(ctypes.Structure):
    _fields_ = [("max_ply", ctypes.c_int), ("no_cap_draw", ctypes.c_int),
                ("use_q", ctypes.c_int), ("init_side", ctypes.c_int),
                ("contempt", ctypes.c_float), ("resign_lead", ctypes.c_float),
                ("hashes", ctypes.POINTER(ctypes.c_uint64)),
                ("hist_mv", ctypes.POINTER(ctypes.c_int8)),
                ("nhash", ctypes.c_int)]


def _build_ctx(board, use_q, max_ply, no_cap_draw, contempt=0.0, resign_lead=0.0,
               max_hist=1024):
    """把 Python 侧的对局状态（哈希历史、手数、无吃子计数）打包给 C。"""
    hl = list(board.h_list)[-max_hist:]
    hashes = (ctypes.c_uint64 * len(hl))(*[int(x) & ((1 << 64) - 1) for x in hl])
    hist = list(board.history)[-max_hist:]
    mv = (ctypes.c_int8 * max(1, len(hist) * 2))()
    for i, h in enumerate(hist):
        mv[2 * i] = int(h[0])
        mv[2 * i + 1] = int(h[1])
    init_side = int(board.side * (-1) ** len(hl))      # 与 repetition_verdict 同一口径
    ctx = _Ctx(max_ply=int(max_ply), no_cap_draw=int(no_cap_draw),
               use_q=1 if use_q else 0, init_side=init_side,
               contempt=float(contempt), resign_lead=float(resign_lead),
               hashes=hashes, hist_mv=mv, nhash=len(hl))
    return ctx, hashes, mv      # 后两者要保活，ctypes 不持有引用


def search(board, sims=100, c_puct=1.6, dirichlet=0.0, dirichlet_mix=0.25,
           safety=True, use_q=False, max_ply=300, no_cap_draw=50,
           contempt=0.0, resign_lead=0.0):
    """返回 (visits: {(frm,to): n}, root_value)。"""
    L = ensure_weights()
    mv = (ctypes.c_int * 128)()
    vis = (ctypes.c_int * 128)()
    val = ctypes.c_float()
    ctx, keep_a, keep_b = _build_ctx(board, use_q, max_ply, no_cap_draw,
                                     contempt, resign_lead)
    # seed 必须每个进程/每次搜索不同，否则多个 actor 拿到同一串 Dirichlet 噪声
    seed = int.from_bytes(os.urandom(4), "little") or 1
    n = L.xq_search_ctx(board.fen().encode(), int(sims), ctypes.c_float(c_puct),
                        1 if safety else 0, ctypes.c_float(dirichlet),
                        ctypes.c_float(dirichlet_mix if dirichlet > 0 else 0.0),
                        ctypes.c_uint32(seed), ctypes.byref(ctx),
                        mv, vis, 128, ctypes.byref(val))
    if n <= 0:
        return {}, float(val.value)
    return {(mv[i] // 100, mv[i] % 100): int(vis[i]) for i in range(n)}, float(val.value)
