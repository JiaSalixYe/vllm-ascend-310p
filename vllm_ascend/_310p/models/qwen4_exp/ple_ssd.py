# SPDX-License-Identifier: Apache-2.0
"""按 safetensors 原始偏移读取 310P 的 BF16 PLE 行。只处理本进程拥有的全局行号。"""
import ctypes
import os
import time

import numpy as np


class DirectRows:
    def __init__(self, checkpoint, hints, library="/ple_ssd.so"):
        if checkpoint.width != 128 or hints is None or not hasattr(os, "O_DIRECT"):
            raise OSError("当前 PLE 表或系统不支持直接读取")
        self.lib = ctypes.CDLL(library, use_errno=True)
        self.lib.ple_open.argtypes = []
        self.lib.ple_open.restype = ctypes.c_void_p
        self.lib.ple_close.argtypes = [ctypes.c_void_p]
        self.lib.ple_close.restype = None
        self.lib.ple_read.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                      ctypes.c_size_t, ctypes.c_void_p]
        self.lib.ple_read.restype = ctypes.c_int64
        self.files = {}
        self.ctx = None
        self.batches = 0
        try:
            fds, offsets = [], []
            for (path, _, left, _), (source, start) in zip(checkpoint.shards, hints, strict=True):
                if path not in self.files:
                    fd = os.open(path, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
                    self.files[path] = fd
                    if not os.path.samestat(os.fstat(fd), os.fstat(source)):
                        raise OSError("PLE 文件已被替换")
                fds.append(self.files[path])
                offsets.append(start - left * 256)
            self.fds = np.asarray(fds, dtype=np.int32)
            self.offsets = np.asarray(offsets, dtype=np.int64)
            self.ends = checkpoint._cpu_shard_ends
            self.ctx = self.lib.ple_open()
            if not self.ctx:
                raise OSError(ctypes.get_errno(), "Linux AIO 初始化失败")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.ctx:
            self.lib.ple_close(self.ctx)
            self.ctx = None
        for fd in self.files.values():
            os.close(fd)
        self.files.clear()

    def _fetch(self, keys):
        shards = np.searchsorted(self.ends, keys, side="right")
        fds = self.fds[shards]
        offsets = self.offsets[shards] + keys * 256
        # 权重逻辑分片与物理顺序不完全一致，提交时按文件和字节偏移排序。
        order = np.lexsort((offsets, fds))
        files = np.ascontiguousarray(fds[order], dtype=np.int32)
        positions = np.ascontiguousarray(offsets[order], dtype=np.int64)
        raw = np.empty((keys.size, 128), dtype=np.int16)
        blocks = self.lib.ple_read(self.ctx, files.ctypes.data, positions.ctypes.data, keys.size, raw.ctypes.data)
        if blocks < 0:
            raise OSError(-blocks, "PLE 直接读取未完成")
        restored = np.empty_like(raw)
        restored[order] = raw
        return restored, blocks

    def gather(self, keys, tags, rows):
        """调用方持有缓存锁。先将命中行复制出槽，再一致地回填缺失行和标签。"""
        start = time.monotonic()
        out = np.empty((keys.size, 128), dtype=np.int16)
        if tags is None:
            missing = np.arange(keys.size)
        else:
            slots = keys % tags.size
            hit = tags[slots] == keys
            if hit.all():
                if keys.size > 128:
                    self._report(keys.size, 0, 0, start)
                return rows[slots]
            out[hit] = rows[slots[hit]]
            missing = np.flatnonzero(~hit)
        blocks = count = 0
        if missing.size:
            unique, inverse = np.unique(keys[missing], return_inverse=True)
            found, blocks = self._fetch(unique)
            count = unique.size
            out[missing] = found[inverse]
            if tags is not None:
                # 一个槽有多个候选时保留最小行号，标签和值必须来自完全相同的行。
                dest, keep = np.unique(unique % tags.size, return_index=True)
                rows[dest] = found[keep]
                tags[dest] = unique[keep]
        if keys.size > 128:
            self._report(keys.size, count, blocks, start)
        return out

    def _report(self, total, count, blocks, start):
        self.batches += 1
        if self.batches <= 16 or self.batches % 128 == 0:
            print("PLE_SSD_BATCH", self.batches, "owned", total, "unique_miss", count,
                  "bytes", 4096 * blocks, "ms", round(1000 * (time.monotonic() - start), 2), flush=True)
