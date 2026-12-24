"""Sınıflandırma ve renk rampaları."""
import numpy as np

RAMPS = {
    "Mavi": ["#e8f1fa", "#8fbfe0", "#2a78b5", "#0b3a66"],
    "Yeşil": ["#edf7ec", "#9dd3a0", "#3f9b62", "#0c4a2b"],
    "Turuncu": ["#fef0dc", "#fbb676", "#e07b39", "#8a3208"],
    "Mor": ["#f3effa", "#bcaadb", "#7a62b3", "#3c2370"],
    "Gri": ["#101010", "#f5f5f5"],
    "Algısal": ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"],
    "Sıcak": ["#ffffcc", "#feb24c", "#f03b20", "#7a0520"],
    "Kırmızı-Mavi": ["#a50026", "#f46d43", "#f7f7f2", "#74add1", "#313695"],
    "Kırmızı-Yeşil": ["#a50026", "#f46d43", "#fee08b", "#66bd63", "#006837"],
    "Arazi": ["#2f7d4a", "#a9cf7a", "#f3e3a2", "#b9824c", "#8a6a5c", "#ffffff"],
}
METHODS = ["Eşit adet", "Eşit aralık", "Doğal kırılma", "Standart sapma"]


def ramp_colors(name, n, reverse=False):
    """n × 3 uint8 renk."""
    stops = RAMPS[name][::-1] if reverse else RAMPS[name]
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in stops], float)
    at = np.linspace(0, len(stops) - 1, n) if n > 1 else np.array([(len(stops) - 1) / 2])
    return np.column_stack([np.interp(at, np.arange(len(stops)), rgb[:, k]) for k in range(3)]).round().astype(np.uint8)


def ramp_hex(name, n, reverse=False):
    return ["#%02x%02x%02x" % tuple(c) for c in ramp_colors(name, n, reverse)]


def breaks(values, method, n):
    """Artan sınıf sınırları (en küçük ve en büyük değer dahil)."""
    v = np.sort(np.asarray(values, float))
    v = v[np.isfinite(v)]
    if not len(v):
        return []
    uniq = np.unique(v)
    if len(uniq) == 1:
        return [float(uniq[0]), float(uniq[0])]
    n = min(n, len(uniq))
    if method == "Eşit aralık":
        out = np.linspace(v[0], v[-1], n + 1)
    elif method == "Standart sapma":
        mean, std = v.mean(), v.std()
        inner = mean + (np.arange(n - 1) - (n - 2) / 2) * std
        inner = inner[(inner > v[0]) & (inner < v[-1])]
        out = np.r_[v[0], inner, v[-1]]
    elif method == "Doğal kırılma":
        out = _natural(v, n)
    else:
        out = np.quantile(v, np.linspace(0, 1, n + 1))
    return [float(x) for x in np.unique(out)]


def _natural(v, n):
    """Fisher-Jenks: sınıf içi değişimi en aza indirir. Büyük veride eşit aralıklı örnek kullanır."""
    s = v if len(v) <= 1000 else np.quantile(v, np.linspace(0, 1, 1000))
    m = len(s)
    c1, c2 = np.r_[0, np.cumsum(s)], np.r_[0, np.cumsum(s * s)]
    idx = np.arange(m + 1)
    cost = np.full(m + 1, np.inf)
    cost[1:] = c2[1:] - c1[1:] ** 2 / idx[1:]
    back = np.zeros((n + 1, m + 1), int)
    for k in range(2, n + 1):
        new = np.full(m + 1, np.inf)
        for j in range(k, m + 1):
            i = idx[k - 1:j]
            total = cost[i] + (c2[j] - c2[i]) - (c1[j] - c1[i]) ** 2 / (j - i)
            b = int(total.argmin())
            new[j], back[k, j] = total[b], i[b]
        cost = new
    cuts, j = [], m
    for k in range(n, 1, -1):
        j = back[k, j]
        cuts.append(s[j - 1])
    return np.r_[v[0], cuts[::-1], v[-1]]


def classify(values, edges):
    """Sınıf numarası; değer yoksa -1. Sınırlar üst sınıra dahildir."""
    v = np.asarray(values, float)
    out = np.clip(np.searchsorted(edges[1:-1], v, side="left"), 0, max(0, len(edges) - 2))
    return np.where(np.isfinite(v), out, -1)
