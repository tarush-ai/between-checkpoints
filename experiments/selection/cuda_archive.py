"""Pinned Cerebras archive. No torch.load, CPU tensors, array conversions or model code.
A metadata-only reader admits a small table of pure descriptors, then transfers each
stored byte buffer into a CUDA allocation. All viewing, checks and casts are CUDA.
"""

import zipfile, pickle, io, collections, ctypes
from manifest import sha
import torch
from runtime import D


def describe(storage, offset, shape, stride, *unused):
    return storage, offset, shape, stride


class Descriptors(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils" and name in (
            "_rebuild_tensor",
            "_rebuild_tensor_v2",
        ):
            return describe
        if module == "torch" and name in (
            "FloatStorage",
            "HalfStorage",
            "ByteStorage",
            "BoolStorage",
        ):
            return name
        raise ValueError((module, name))

    def persistent_load(self, x):
        tag, kind, num, location, size = x
        assert tag == "storage" and num.isdecimal() and 0 < size <= 50000000
        return kind, num, size


def load(path, h):
    assert (
        h == "d3aaac9e0af24101eeef40559f4e89fcf873325ace12fa1031518c71fc6d0f82"
        and sha(path) == h
    )
    with zipfile.ZipFile(path) as z:
        (name,) = [s for s in z.namelist() if s.endswith("/data.pkl")]
        root = name[:-8]
        assert z.getinfo(name).file_size < 1000000
        meta = Descriptors(io.BytesIO(z.read(name))).load()
        buffers = {}
        tensors = {}
        for key, ((kind, num, size), offset, shape, stride) in meta.items():
            assert type(key) == str and key.startswith(("transformer.", "lm_head."))
            if num not in buffers:
                dtype = {
                    "FloatStorage": torch.float32,
                    "HalfStorage": torch.float16,
                    "ByteStorage": torch.uint8,
                    "BoolStorage": torch.bool,
                }[kind]
                buf = torch.empty(size, device=D, dtype=dtype)
                src = root + "data/" + num
                assert (
                    buf.is_cuda
                    and z.getinfo(src).file_size == buf.element_size() * size
                )
                raw = z.read(src)
                copy = ctypes.CDLL("libcuda.so.1").cuMemcpyHtoD_v2
                copy.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
                assert copy(buf.data_ptr(), ctypes.c_char_p(raw), len(raw)) == 0
                buffers[num] = buf
            tensors[key] = buffers[num].as_strided(shape, stride, offset)
        if "lm_head.weight" in tensors:
            assert torch.equal(
                tensors["transformer.wte.weight"], tensors["lm_head.weight"]
            )
        return tensors
