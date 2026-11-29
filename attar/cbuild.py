"""Attar's C++ helpers (csrc/*.cpp): built with g++ on first use into ~/.cache/attar, once per source version, and
loaded with ctypes. A helper that cannot be built (no compiler) reports available() False and error() why; its
callers then take their PyTorch path."""
import ctypes
import hashlib
import os
import subprocess

import torch

CACHE = os.path.join(os.path.expanduser('~'), '.cache', 'attar')        # as paths.zoo_dir: no environment


def threads():
    """OpenMP threads for a helper: PyTorch's intra-op thread count (the physical cores by default). With as many
    OpenMP threads as logical CPUs the two runtimes' spinning threads contend (a 20x slowdown measured on a 10-core /
    20-thread CPU)."""
    return max(1, torch.get_num_threads())


def build(name, src, flags, include=None):
    """Compile src (a .cpp path) with `g++ <flags> [-I include] src` into CACHE/<name>_<tag>.so unless it is there,
    and load it. tag: the sha1 of the source, or with include, of the source and every header of include (so a
    header change rebuilds). Raises when g++ fails."""
    if include is None:
        with open(src, 'rb') as f:
            tag = hashlib.sha1(f.read()).hexdigest()[:12]
    else:
        h = hashlib.sha1()
        for f in sorted(os.listdir(include)):
            if f == os.path.basename(src) or f.endswith('.h'):
                with open(os.path.join(include, f), 'rb') as fh:
                    h.update(f.encode() + fh.read())
        tag = h.hexdigest()[:12]
    os.makedirs(CACHE, exist_ok=True)
    so = os.path.join(CACHE, '%s_%s.so' % (name, tag))
    if not os.path.exists(so):
        tmp = so + '.%d.tmp' % os.getpid()
        cmd = ['g++'] + list(flags) + (['-I', include] if include else []) + [src, '-o', tmp]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        os.replace(tmp, so)
    return ctypes.CDLL(so)


class Helper:
    """A lazily built helper: lib() is the ctypes library (None when the build failed), setup(lib) declares its
    functions' argument types once."""

    def __init__(self, name, src, flags, setup, include=None):
        self.name, self.src, self.flags, self.setup, self.include = name, src, flags, setup, include
        self._lib = self._err = None

    def lib(self):
        if self._lib is None and self._err is None:
            try:
                lib = build(self.name, self.src, self.flags, self.include)
                self.setup(lib)
                self._lib = lib
            except Exception as e:  # noqa: BLE001  (no compiler: the caller falls back)
                self._err = '%s: %s' % (type(e).__name__, getattr(e, 'stderr', '') or e)
        return self._lib

    def available(self):
        return self.lib() is not None

    def error(self):
        self.lib()
        return self._err
