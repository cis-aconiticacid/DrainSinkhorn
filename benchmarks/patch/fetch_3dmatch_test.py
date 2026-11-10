"""Fetch the 3DMatch test split (433 fragments + poses) from the PREDATOR zip by HTTP range.

Only the test entries of the 5.2 GB zip are read: the central directory, then each entry's bytes.
Source: https://share.phys.ethz.ch/~gseg/pairwise_reg/3dmatch.zip (PREDATOR, prs-eth/OverlapPredator).
Usage: python fetch_3dmatch_test.py OUT_DIR
"""
import io
import os
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

URL = "https://share.phys.ethz.ch/~gseg/pairwise_reg/3dmatch.zip"


class HttpFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        data = get(self.pos, n)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def get(start, length):
    for attempt in range(6):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{start + length - 1}"})
            data = urllib.request.urlopen(req, timeout=300).read()
            if len(data) == length:
                return data
        except Exception as error:
            last = error
        time.sleep(3)
    raise RuntimeError(last)


def fetch(out, info):
    path = os.path.join(out, info.filename)
    if os.path.exists(path) and os.path.getsize(path) == info.file_size:
        return 0
    head = get(info.header_offset, 30)
    nlen, xlen = struct.unpack("<HH", head[26:30])
    raw = get(info.header_offset + 30 + nlen + xlen, info.compress_size)
    raw = zlib.decompressobj(-15).decompress(raw) if info.compress_type == 8 else raw
    assert len(raw) == info.file_size, info.filename
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(raw)
    return info.compress_size


if __name__ == "__main__":
    out = sys.argv[1]
    z = zipfile.ZipFile(io.BufferedReader(HttpFile(URL), buffer_size=1 << 20))
    test = [i for i in z.infolist() if "/test/" in i.filename and not i.filename.endswith("/")]
    t = time.time()
    with ThreadPoolExecutor(8) as pool:
        total = sum(pool.map(lambda i: fetch(out, i), test))
    print(f"{len(test)} entries, {total / 1e6:.1f} MB fetched in {time.time() - t:.0f}s")
