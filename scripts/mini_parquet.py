#!/usr/bin/env python3
"""Minimal pure-Python Parquet reader: Thrift compact metadata, data page v1/v2, flat columns and one level of
repeated (list) nesting,
PLAIN and dictionary (RLE_DICTIONARY / PLAIN_DICTIONARY) encodings, RLE/bit-packed definition levels, and the
UNCOMPRESSED, SNAPPY and GZIP codecs. Enough for the LMArena leaderboard tables; it reads data and executes nothing.
Usage as a library: read_columns(path, ['col', ...]) -> dict of lists (a list per row for a column inside a list);
schema(path) -> [(name, type, codec)]."""
import struct, zlib

# ---------------------------------------------------------------- thrift compact protocol
class TC:
    def __init__(self, b, pos=0):
        self.b, self.p = b, pos

    def byte(self):
        v = self.b[self.p]; self.p += 1; return v

    def varint(self):
        s = r = 0
        while True:
            x = self.byte(); r |= (x & 0x7F) << s; s += 7
            if not x & 0x80:
                return r

    def zz(self):
        v = self.varint(); return (v >> 1) ^ -(v & 1)

    def binary(self):
        n = self.varint(); v = self.b[self.p:self.p + n]; self.p += n; return v

    def value(self, t):
        if t in (1, 2):
            return t == 1
        if t == 3:
            v = self.byte(); return v - 256 if v > 127 else v
        if t in (4, 5, 6):
            return self.zz()
        if t == 7:
            v = struct.unpack('<d', self.b[self.p:self.p + 8])[0]; self.p += 8; return v
        if t == 8:
            return self.binary()
        if t in (9, 10):
            h = self.byte(); n = h >> 4; et = h & 0x0F
            if n == 15:
                n = self.varint()
            return [self.value(et) for _ in range(n)]
        if t == 11:
            n = self.varint()
            if n:
                kv = self.byte(); return [(self.value(kv >> 4), self.value(kv & 15)) for _ in range(n)]
            return []
        if t == 12:
            return self.struct()
        raise ValueError('thrift type %d' % t)

    def struct(self):
        out = {}; fid = 0
        while True:
            h = self.byte()
            if h == 0:
                return out
            d = h >> 4; t = h & 0x0F
            fid = fid + d if d else self.zz()
            out[fid] = self.value(t)


# ---------------------------------------------------------------- snappy
def unsnappy(b):
    p = 0; n = s = 0
    while True:
        x = b[p]; p += 1; n |= (x & 0x7F) << s; s += 7
        if not x & 0x80:
            break
    out = bytearray()
    while p < len(b):
        tag = b[p]; p += 1; t = tag & 3
        if t == 0:
            ln = tag >> 2
            if ln >= 60:
                k = ln - 59; ln = int.from_bytes(b[p:p + k], 'little'); p += k
            ln += 1; out += b[p:p + ln]; p += ln; continue
        if t == 1:
            ln = ((tag >> 2) & 7) + 4; off = ((tag >> 5) << 8) | b[p]; p += 1
        elif t == 2:
            ln = (tag >> 2) + 1; off = int.from_bytes(b[p:p + 2], 'little'); p += 2
        else:
            ln = (tag >> 2) + 1; off = int.from_bytes(b[p:p + 4], 'little'); p += 4
        start = len(out) - off
        for i in range(ln):
            out.append(out[start + i])
    assert len(out) == n, 'snappy length'
    return bytes(out)


def decompress(codec, b):
    if codec == 0:
        return b
    if codec == 1:
        return unsnappy(b)
    if codec == 2:
        return zlib.decompress(b, 31)
    raise ValueError('codec %d not supported (0 none, 1 snappy, 2 gzip)' % codec)


# ---------------------------------------------------------------- encodings
def rle_bitpacked(b, p, end, width, count):
    out = []
    while len(out) < count and p < end:
        h = s = 0
        while True:
            x = b[p]; p += 1; h |= (x & 0x7F) << s; s += 7
            if not x & 0x80:
                break
        if h & 1:
            groups = h >> 1; nb = groups * width; bits = int.from_bytes(b[p:p + nb], 'little'); p += nb
            mask = (1 << width) - 1
            for i in range(groups * 8):
                out.append((bits >> (i * width)) & mask)
        else:
            run = h >> 1; nb = (width + 7) // 8; v = int.from_bytes(b[p:p + nb], 'little'); p += nb
            out.extend([v] * run)
    return out[:count], p


def plain(b, p, ptype, n):
    out = []
    for _ in range(n):
        if ptype == 6:        # BYTE_ARRAY
            ln = struct.unpack('<i', b[p:p + 4])[0]; p += 4; out.append(b[p:p + ln].decode('utf-8', 'replace')); p += ln
        elif ptype == 5:      # DOUBLE
            out.append(struct.unpack('<d', b[p:p + 8])[0]); p += 8
        elif ptype == 4:      # FLOAT
            out.append(struct.unpack('<f', b[p:p + 4])[0]); p += 4
        elif ptype == 2:      # INT64
            out.append(struct.unpack('<q', b[p:p + 8])[0]); p += 8
        elif ptype == 1:      # INT32
            out.append(struct.unpack('<i', b[p:p + 4])[0]); p += 4
        elif ptype == 0:      # BOOLEAN, bit-packed, least significant bit first
            raise AssertionError('booleans are decoded by plain_bool')
        else:
            raise ValueError('physical type %d' % ptype)
    return out, p


def plain_bool(b, p, n):
    return [bool((b[p + i // 8] >> (i % 8)) & 1) for i in range(n)]


def leaf_levels(elems):
    """For each leaf path: maximum definition and repetition level, and the definition level of the repeated node."""
    out = {}; stack = []

    def walk(i, path, d, r, rep_def):
        e = elems[i]; name = e[4].decode(); rt = e.get(3, 0)
        if i > 0:
            path = path + [name]
            if rt == 1:
                d += 1
            elif rt == 2:
                d += 1; r += 1; rep_def = d
        n = e.get(5, 0); j = i + 1
        if n == 0 and i > 0:
            out['.'.join(path)] = dict(type=e.get(1), max_def=d, max_rep=r, rep_def=rep_def)
            return j
        for _ in range(n):
            j = walk(j, path, d, r, rep_def)
        return j
    walk(0, [], 0, 0, None)
    return out


def meta(data):
    assert data[-4:] == b'PAR1'
    n = struct.unpack('<i', data[-8:-4])[0]
    return TC(data, len(data) - 8 - n).struct()


def schema(path):
    data = open(path, 'rb').read(); m = meta(data)
    rg = m[4][0]; cols = []
    for cc in rg[1]:
        md = cc[3]; cols.append((b'.'.join(md[3]).decode(), md[1], md[4]))
    return cols


def read_columns(path, names):
    data = open(path, 'rb').read(); m = meta(data)
    leaf = leaf_levels(m[2])
    out = {n: [] for n in names}
    bw = lambda x: max(x, 0).bit_length()
    for rg in m[4]:
        for cc in rg[1]:
            md = cc[3]; name = b'.'.join(md[3]).decode()
            if name not in out:
                continue
            L = leaf[name]; ptype, codec = md[1], md[4]; maxd, maxr = L['max_def'], L['max_rep']
            start = md.get(11) if md.get(11) is not None else md[9]
            end = start + md[7]; p = start; dictionary = None; reps_all, defs_all, vals_all = [], [], []
            while p < end and len(defs_all) < md[5]:
                tc = TC(data, p); ph = tc.struct(); p = tc.p
                ptyp, csize = ph[1], ph[3]
                raw = data[p:p + csize]; p += csize
                if ptyp == 2:          # dictionary page
                    dh = ph[7]; page = decompress(codec, raw)
                    dictionary = plain_bool(page, 0, dh[1]) if ptype == 0 else plain(page, 0, ptype, dh[1])[0]
                    continue
                if ptyp == 0:          # data page v1: [rep levels][def levels] values, all compressed together
                    dh = ph[5]; nv, enc = dh[1], dh[2]; page = decompress(codec, raw); q = 0
                    reps = [0] * nv; defs = [maxd] * nv
                    if maxr:
                        ln = struct.unpack('<i', page[q:q + 4])[0]; q += 4
                        reps, _ = rle_bitpacked(page, q, q + ln, bw(maxr), nv); q += ln
                    if maxd:
                        ln = struct.unpack('<i', page[q:q + 4])[0]; q += 4
                        defs, _ = rle_bitpacked(page, q, q + ln, bw(maxd), nv); q += ln
                elif ptyp == 3:        # data page v2: levels uncompressed, then the (maybe compressed) values
                    dh = ph[8]; nv, enc = dh[1], dh[4]; dl, rl = dh[5], dh[6]
                    reps = rle_bitpacked(raw, 0, rl, bw(maxr), nv)[0] if maxr else [0] * nv
                    defs = rle_bitpacked(raw, rl, rl + dl, bw(maxd), nv)[0] if maxd else [maxd] * nv
                    body = raw[rl + dl:]
                    page = decompress(codec, body) if dh.get(7, True) else body; q = 0
                else:
                    continue
                k = sum(1 for d in defs if d == maxd)
                if enc in (2, 8):      # dictionary indices
                    width = page[q]; q += 1
                    idx, _ = rle_bitpacked(page, q, len(page), width, k); present = [dictionary[i] for i in idx]
                elif enc == 0:
                    present = plain_bool(page, q, k) if ptype == 0 else plain(page, q, ptype, k)[0]
                elif enc == 3 and ptype == 0:   # RLE booleans, length-prefixed
                    ln = struct.unpack('<i', page[q:q + 4])[0]; q += 4
                    present = [bool(x) for x in rle_bitpacked(page, q, q + ln, 1, k)[0]]
                else:
                    raise ValueError('encoding %d not supported' % enc)
                it = iter(present)
                reps_all += reps; defs_all += defs
                vals_all += [next(it) if d == maxd else None for d in defs]
            if not maxr:
                out[name].extend(vals_all)
            else:                      # one list per row: a new row at repetition level 0
                rows = []; rd = L['rep_def']
                for r_, d_, v_ in zip(reps_all, defs_all, vals_all):
                    if r_ == 0:
                        rows.append([])
                    if d_ >= rd:
                        rows[-1].append(v_)
                out[name].extend(rows)
    return out
