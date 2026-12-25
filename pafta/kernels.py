"""Hücre hücre ilerleyen raster hesapları (Numba ile derlenir).

Bütün diziler düz (tek boyutlu) verilir; hücre no = satır × genişlik + sütun. Yön kodu 1-8: doğudan saat yönünde,
0: çıkış ya da boş hücre. İlk çağrıda derleme birkaç saniye sürer."""
import numpy as np
from numba import njit, prange

DY = np.array([0, 0, 1, 1, 1, 0, -1, -1, -1], np.int64)
DX = np.array([0, 1, 1, 0, -1, -1, -1, 0, 1], np.int64)
BACK = np.array([0, 5, 6, 7, 8, 1, 2, 3, 4], np.uint8)
_jit = njit(nogil=True, boundscheck=False)


# --- ikili yığın: (öncelik, hücre) ---------------------------------------------------------
@_jit
def _push(key, item, n, k, i):
    if n == len(key):
        key, item = _grow(key), _grow(item)
    p = n
    while p > 0:
        up = (p - 1) >> 1
        if key[up] <= k:
            break
        key[p], item[p] = key[up], item[up]
        p = up
    key[p], item[p] = k, i
    return key, item, n + 1


@_jit
def _pop(key, item, n):
    k, i = key[0], item[0]
    n -= 1
    last, what = key[n], item[n]
    p = 0
    while True:
        c = 2 * p + 1
        if c >= n:
            break
        if c + 1 < n and key[c + 1] < key[c]:
            c += 1
        if key[c] >= last:
            break
        key[p], item[p] = key[c], item[c]
        p = c
    key[p], item[p] = last, what
    return k, i, n


@_jit
def _grow(a):
    b = np.empty(len(a) * 2, a.dtype)
    b[:len(a)] = a
    return b


# --- hidroloji --------------------------------------------------------------------------------
@_jit
def fill(z, h, w, seen):
    """Çukurları taşma düzeyine kadar yerinde doldurur (öncelikli taşkın). Kenar ve boşluğa komşu hücreler çıkıştır.

    seen: sıfırlanmış uint8 dizi."""
    key, item, n = np.empty(1 << 16, z.dtype), np.empty(1 << 16, np.int64), 0
    pit, a, b = np.empty(1 << 16, np.int64), 0, 0       # doldurulan bölgenin kuyruğu
    for r in range(h):
        for c in range(w):
            i = r * w + c
            if np.isnan(z[i]):
                seen[i] = 1
                continue
            out = r == 0 or c == 0 or r == h - 1 or c == w - 1
            if not out:
                for d in range(1, 9):
                    if np.isnan(z[i + DY[d] * w + DX[d]]):
                        out = True
                        break
            if out:
                seen[i] = 1
                key, item, n = _push(key, item, n, z[i], i)
    while n > 0 or a < b:
        if a < b:
            i = pit[a]
            a += 1
            if a == b:
                a = b = 0
        else:
            _, i, n = _pop(key, item, n)
        r, c = i // w, i % w
        for d in range(1, 9):
            y, x = r + DY[d], c + DX[d]
            if y < 0 or x < 0 or y >= h or x >= w:
                continue
            j = y * w + x
            if seen[j]:
                continue
            seen[j] = 1
            if z[j] <= z[i]:
                z[j] = z[i]
                if b == len(pit):
                    if a > len(pit) // 2:       # baştaki boşluğu kullan
                        pit[:b - a] = pit[a:b].copy()
                        a, b = 0, b - a
                    else:
                        pit = _grow(pit)
                pit[b] = j
                b += 1
            else:
                key, item, n = _push(key, item, n, z[j], j)


@_jit
def directions(z, h, w, dx, dy, code):
    """Doldurulmuş yüzeyde en dik iniş; düzlükte en yakın çıkışa. Çıkış hücreleri 0 kalır."""
    far = np.array([1.0, dx, np.hypot(dx, dy), dy, np.hypot(dx, dy), dx, np.hypot(dx, dy), dy, np.hypot(dx, dy)])
    queue, a, b = np.empty(1 << 16, np.int64), 0, 0
    for r in range(h):
        for c in range(w):
            i = r * w + c
            code[i] = 0
            if np.isnan(z[i]):
                continue
            best, to = 1e-15, 0
            for d in range(1, 9):
                y, x = r + DY[d], c + DX[d]
                if y < 0 or x < 0 or y >= h or x >= w:
                    continue
                q = z[y * w + x]
                if q < z[i]:
                    s = (float(z[i]) - float(q)) / far[d]
                    if s > best:
                        best, to = s, d
            code[i] = to
    # düzlükler: yönü belli olan ya da kenardaki hücrelerden içeri doğru genişle
    for r in range(h):
        for c in range(w):
            i = r * w + c
            if np.isnan(z[i]):
                continue
            edge = r == 0 or c == 0 or r == h - 1 or c == w - 1
            open_, flat = code[i] != 0 or edge, False
            for d in range(1, 9):
                y, x = r + DY[d], c + DX[d]
                if y < 0 or x < 0 or y >= h or x >= w:
                    continue
                j = y * w + x
                if np.isnan(z[j]):
                    open_ = True
                elif code[j] == 0 and z[j] == z[i]:
                    flat = True
            if open_ and flat:
                if b == len(queue):
                    queue = _grow(queue)
                queue[b] = i
                b += 1
    seeds = b
    # çıkışlar kuyruktayken yön almasın
    for k in range(seeds):
        if code[queue[k]] == 0:
            code[queue[k]] = 255
    while a < b:        # dalga dalga; her dalgada önce dik komşular, sonra köşegenler
        if a > len(queue) // 2:
            queue[:b - a] = queue[a:b].copy()
            a, b = 0, b - a
        end = b
        for first in (1, 2):
            for k in range(a, end):
                i = queue[k]
                r, c = i // w, i % w
                for e in range(first, 9, 2):
                    y, x = r + DY[e], c + DX[e]
                    if y < 1 or x < 1 or y >= h - 1 or x >= w - 1:
                        continue        # kenarda kalan çıkıştır
                    j = y * w + x
                    if code[j] != 0 or not z[j] == z[i]:
                        continue
                    code[j] = BACK[e]
                    if b == len(queue):
                        queue = _grow(queue)
                    queue[b] = j
                    b += 1
        a = end
    for i in range(h * w):
        if code[i] == 255:
            code[i] = 0


@_jit
def _inflow(code, w, i, h):
    """Hücreye su veren komşu sayısı."""
    r, c, n = i // w, i % w, 0
    for d in range(1, 9):
        y, x = r + DY[d], c + DX[d]
        if 0 <= y < h and 0 <= x < w and code[y * w + x] == BACK[d]:
            n += 1
    return n


@_jit
def accumulate(z, code, h, w, acc, wait):
    """Her hücreye akan hücre sayısı (kendisi dahil); boş hücrede 0. wait: uint8 çalışma dizisi."""
    for i in range(h * w):
        wait[i] = _inflow(code, w, i, h)
        acc[i] = 0 if np.isnan(z[i]) else 1
    for start in range(h * w):
        if wait[start] != 0 or acc[start] == 0:
            continue
        i = start
        while True:
            wait[i] = 255
            d = code[i]
            if d == 0:
                break
            j = i + DY[d] * w + DX[d]
            acc[j] += acc[i]
            wait[j] -= 1
            if wait[j] != 0:
                break
            i = j


@_jit
def basins(code, h, w, label):
    """label > 0 çıkış hücreleri; suyu oraya varan her hücre aynı değeri alır, kalanlar 0 olur."""
    for start in range(h * w):
        i = start
        while label[i] == 0 and code[i] != 0:
            d = code[i]
            i += DY[d] * w + DX[d]
        value = label[i] if label[i] != 0 else -1
        i = start
        while label[i] == 0:
            label[i] = value
            d = code[i]
            if d == 0:
                break
            i += DY[d] * w + DX[d]
    for i in range(h * w):
        if label[i] < 0:
            label[i] = 0


@_jit
def strahler(down):
    """Akarsu derecesi. down: her akarsu hücresinin aşağısındaki hücrenin sırası ya da -1. (derece, besleyen sayısı)"""
    n = len(down)
    feeds, order, first, count = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    for i in range(n):
        if down[i] >= 0:
            feeds[down[i]] += 1
    wait = feeds.copy()
    for start in range(n):
        i = start
        while i >= 0 and wait[i] == 0:
            wait[i] = -1
            order[i] = 1 if first[i] == 0 else first[i] + (count[i] > 1)
            j = down[i]
            if j < 0:
                break
            if order[i] > first[j]:
                first[j], count[j] = order[i], 1
            elif order[i] == first[j]:
                count[j] += 1
            wait[j] -= 1
            i = j
    return order, feeds


@_jit
def reaches(down, feeds):
    """Kaynak ve birleşimler arasındaki parçalar: (hücre sıraları, parça başlangıçları)"""
    cells, n = np.empty(1 << 12, np.int64), 0
    starts, m = np.empty(1 << 8, np.int64), 0
    for s in range(len(down)):
        if feeds[s] == 1 or down[s] < 0:
            continue
        if m == len(starts):
            starts = _grow(starts)
        starts[m] = n
        m += 1
        i, go = s, True
        while True:
            if n == len(cells):
                cells = _grow(cells)
            cells[n] = i
            n += 1
            if not go or down[i] < 0:
                break
            i = down[i]
            go = feeds[i] == 1
    return cells[:n].copy(), starts[:m].copy()


# --- maliyet ve uzaklık -----------------------------------------------------------------------------
@_jit
def spread(cost, h, w, dx, dy, start, dist, code):
    """Birikimli en düşük maliyet (Dijkstra). dist sonsuz, code 0 ile gelir; code geldiği komşuyu gösterir."""
    far = np.array([0.0, dx, np.hypot(dx, dy), dy, np.hypot(dx, dy), dx, np.hypot(dx, dy), dy, np.hypot(dx, dy)]) / 2
    key, item, n = np.empty(1 << 16, np.float64), np.empty(1 << 16, np.int64), 0
    for i in start:
        dist[i] = 0
        key, item, n = _push(key, item, n, 0.0, i)
    while n > 0:
        k, i, n = _pop(key, item, n)
        if k > dist[i]:
            continue
        r, c = i // w, i % w
        for d in range(1, 9):
            y, x = r + DY[d], c + DX[d]
            if y < 0 or x < 0 or y >= h or x >= w:
                continue
            j = y * w + x
            if np.isnan(cost[j]):
                continue
            t = k + (float(cost[i]) + float(cost[j])) * far[d]
            if t < dist[j]:
                dist[j] = t
                code[j] = BACK[d]
                key, item, n = _push(key, item, n, t, j)


@_jit
def trace(code, w, i):
    """Hücreden başlangıca giden yol."""
    out, n = np.empty(1 << 10, np.int64), 0
    while True:
        if n == len(out):
            out = _grow(out)
        out[n] = i
        n += 1
        d = code[i]
        if d == 0:
            return out[:n].copy()
        i += DY[d] * w + DX[d]


@_jit
def columns(hit, gap):
    """Sütun boyunca en yakın dolu hücreye satır sayısı; hiç yoksa çok büyük."""
    h, w = hit.shape
    big = np.int32(1 << 30)
    for c in range(w):
        gap[0, c] = 0 if hit[0, c] else big
    for r in range(1, h):
        for c in range(w):
            gap[r, c] = 0 if hit[r, c] else min(gap[r - 1, c] + 1, big)
    for r in range(h - 2, -1, -1):
        for c in range(w):
            if gap[r + 1, c] + 1 < gap[r, c]:
                gap[r, c] = gap[r + 1, c] + 1


@njit(nogil=True, parallel=True)
def rows(gap, out):
    """Satır boyunca parabollerin alt zarfı: kesin Öklid uzaklığı, hücre cinsinden (Felzenszwalb ve Huttenlocher)."""
    h, w = gap.shape
    for r in prange(h):
        at, edge, k = np.empty(w, np.int64), np.empty(w + 1), -1
        for q in range(w):
            if gap[r, q] >= 1 << 30:
                continue
            f = float(gap[r, q])**2 + float(q)**2
            s = -np.inf
            while k >= 0:
                p = at[k]
                s = (f - float(gap[r, p])**2 - float(p)**2) / (2.0 * (q - p))
                if s > edge[k]:
                    break
                k -= 1
            if k < 0:
                s = -np.inf
            k += 1
            at[k], edge[k] = q, s
        n, k = k, 0
        for q in range(w):
            if n < 0:
                out[r, q] = np.inf
                continue
            while k < n and edge[k + 1] <= q:
                k += 1
            out[r, q] = np.sqrt(float(q - at[k])**2 + float(gap[r, at[k]])**2)


# --- su baskını ve arazi biçimi ---------------------------------------------------------------------------
@_jit
def flood(z, h, w, start, level):
    """Her hücrenin, sudaki `start` hücrelerinden kesintisiz ulaşılıp su altında kaldığı en düşük düzey. level: sonsuz dolu dizi."""
    key, item, n = np.empty(1 << 16, np.float64), np.empty(1 << 16, np.int64), 0
    for i in start:
        if not np.isnan(z[i]):
            level[i] = z[i]
            key, item, n = _push(key, item, n, float(z[i]), i)
    while n > 0:
        k, i, n = _pop(key, item, n)
        if k > level[i]:
            continue
        r, c = i // w, i % w
        for d in range(1, 9):
            y, x = r + DY[d], c + DX[d]
            if y < 0 or x < 0 or y >= h or x >= w:
                continue
            j = y * w + x
            if np.isnan(z[j]):
                continue
            t = max(level[i], z[j])
            if t < level[j]:
                level[j] = t
                key, item, n = _push(key, item, n, float(t), j)


@njit(nogil=True, parallel=True)
def geomorphons(z, dx, dy, reach, skip, flat, out):
    """Arazi biçimi: sekiz yönde ufkun zeminden yüksek (+), alçak (-) ya da düz olduğuna bakar. out: artı sayısı * 16 + eksi sayısı."""
    h, w = z.shape
    far = np.array([0.0, dx, np.hypot(dx, dy), dy, np.hypot(dx, dy), dx, np.hypot(dx, dy), dy, np.hypot(dx, dy)])
    for r in prange(h):
        for c in range(w):
            here = z[r, c]
            if np.isnan(here):
                out[r, c] = 255
                continue
            up = down = 0
            for d in range(1, 9):
                high, low = -10.0, -10.0
                n = 1
                while True:
                    y, x, s = r + DY[d] * n, c + DX[d] * n, far[d] * n
                    if y < 0 or x < 0 or y >= h or x >= w or s > reach:
                        break
                    if s > skip and not np.isnan(z[y, x]):
                        t = (z[y, x] - here) / s
                        high, low = max(high, t), max(low, -t)
                    n += 1
                if high == -10.0:
                    continue
                a, b = np.arctan(high), np.arctan(low)        # yukarı ve aşağı en dik bakış
                if a > b and a > flat:
                    up += 1
                elif b > a and b > flat:
                    down += 1
            out[r, c] = up * 16 + down
