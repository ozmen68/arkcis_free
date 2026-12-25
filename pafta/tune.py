"""Hazır ağaç modelini kullanıcının kendi örneklerine uyarlama.

Ağın görüntüyü tanıyan gövdesi donuk kalır, yalnızca karar katmanları öğrenir: az örnekle ezberlemez ve işlemcide dakikalar sürer.
Hazır model de aynı denetim parçalarında ölçülür; eğitim onu geçemezse hazır modelin kendisi saklanır."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import deep, nets
from .core import PaftaError

ARCH, TILE, PAD = "retinanet", 400, 50
MOST = 60       # bir turda işlenen en çok parça


def _match(torch, anchors, boxes):
    """Her çapanın eşleştiği nesne: sıra numarası; -1 boş, -2 kararsız."""
    if not len(boxes):
        return torch.full((len(anchors),), -1)
    lo, hi = torch.maximum(anchors[:, None, :2], boxes[None, :, :2]), torch.minimum(anchors[:, None, 2:], boxes[None, :, 2:])
    inter = (hi - lo).clamp(min=0).prod(2)
    area = [(b[:, 2:] - b[:, :2]).prod(1) for b in (anchors, boxes)]
    iou = inter / (area[0][:, None] + area[1][None] - inter).clamp(min=1e-6)
    top, who = iou.max(1)
    out = torch.where(top >= .5, who, torch.where(top < .4, -1, -2))
    best = iou.max(0).values                                # hiçbir çapana tam oturmayan nesne de öğretilir
    a, b = torch.nonzero((iou == best[None]) & (best[None] > .15), as_tuple=True)
    out[a] = b
    return out


def _loss(torch, net, feats, boxes, kinds, known):
    F = torch.nn.functional
    logit, delta = net.head["classification_head"](feats), net.head["regression_head"](feats)
    anchors = torch.cat([net.mid - net.wh / 2, net.mid + net.wh / 2], 1)
    who = _match(torch, anchors, boxes)
    at = net.mid.long().clamp(0, known.shape[0] - 1)
    use, pos = known[at[:, 1], at[:, 0]] & (who != -2), who >= 0
    pos = pos & use
    want = torch.zeros_like(logit)
    want[pos, kinds[who[pos]]] = 1
    p = torch.sigmoid(logit)
    near = p * want + (1 - p) * (1 - want)
    focal = (.25 * want + .75 * (1 - want)) * (1 - near)**2 * F.binary_cross_entropy_with_logits(logit, want, reduction="none")
    n = max(int(pos.sum()), 1)
    out = focal[use].sum() / n
    if pos.any():
        b, wh = boxes[who[pos]], net.wh[pos]
        goal = torch.cat([((b[:, :2] + b[:, 2:]) / 2 - net.mid[pos]) / wh, torch.log((b[:, 2:] - b[:, :2]).clamp(min=1) / wh)], 1)
        out = out + F.l1_loss(delta[pos], goal, reduction="sum") / n
    return out


def _cut(s, i, rng=None):
    """400 piksellik parça: görüntü, bilinen yer, nesneler. rng verilirse rastgele yer, yön ve ışık."""
    im, ok, it = s.images[i], s.known[i], s.items[i].copy()
    side = im.shape[1]
    room = side - TILE
    x, y = ((room // 2, room // 2) if rng is None or room <= 0 else rng.integers(0, room + 1, 2))
    a = np.zeros((len(im), TILE, TILE), "float32") + im[:, ok].mean(1)[:, None, None] if ok.any() else np.zeros((len(im), TILE, TILE), "float32")
    k = np.zeros((TILE, TILE), bool)
    x0, y0 = max(x, 0), max(y, 0)
    dx, dy = x0 - x, y0 - y
    part = im[:, y0:y + TILE, x0:x + TILE]
    h, w = part.shape[1:]
    a[:, dy:dy + h, dx:dx + w], k[dy:dy + h, dx:dx + w] = part, ok[y0:y + TILE, x0:x + TILE]
    it[:, :2] -= [x, y]
    if rng is not None:
        if rng.random() < .5:
            a, k = a[:, :, ::-1], k[:, ::-1]
            it[:, 0] = TILE - it[:, 0]
        if rng.random() < .5:
            a, k = a[:, ::-1], k[::-1]
            it[:, 1] = TILE - it[:, 1]
        if rng.random() < .5:
            a, k = a.transpose(0, 2, 1), k.T
            it = it[:, [1, 0, 3, 2, 4]]
        a = np.clip(a * rng.uniform(.85, 1.15) + rng.normal(0, 8), 0, 255).astype("float32")
    box = np.column_stack([it[:, :2] - it[:, 2:4] / 2, it[:, :2] + it[:, 2:4] / 2])
    seen = np.clip(box, 0, TILE)
    on = np.prod(seen[:, 2:] - seen[:, :2], 1) > .3 * np.maximum(np.prod(it[:, 2:4], 1), 1e-6)
    return np.ascontiguousarray(a), np.ascontiguousarray(k), seen[on], it[on, 4].astype(int)


def _check(torch, net, s, check, overlap):
    found, truth = [], []
    for i in check:
        im, ok, box, kind = _cut(s, i)
        with torch.no_grad():
            b, p = (v.numpy() for v in net(torch.from_numpy(im[None])))
        sc, kd = p.max(1), p.argmax(1)
        on = np.flatnonzero(sc >= .05)
        on = on[np.argsort(-sc[on])][:1500]
        on = on[deep._suppress(b[on], sc[on], overlap)] if len(on) else on
        good = lambda q, ok=ok: ok[tuple(np.clip((q[:, :2] + q[:, 2:]) / 2, 0, TILE - 1).astype(int).T[::-1])]
        on = on[good(b[on])]
        found.append((b[on], sc[on], kd[on]))
        truth.append((box, kind, good(box)))
    n = len(s.classes)
    ap, marks = deep._precision(found, truth, n, .4)

    def f1(t):
        tp, fp, fn = np.sum(deep._at(marks, t), 0)
        return 2 * tp / max(2 * tp + fp + fn, 1)
    best = max(np.arange(.1, .81, .05), key=lambda t: (round(f1(t), 3), -abs(t - .3)))
    rows = [{"sınıf": c, "kesinlik": 100 * tp / (tp + fp) if tp + fp else np.nan, "duyarlılık": 100 * tp / k if k else np.nan,
             "F1": 200 * tp / (2 * tp + fp + fn) if k else np.nan, "ortalama_kesinlik_AP40": 100 * a}
            for c, (k, a), (tp, fp, fn) in zip(s.classes, ap, deep._at(marks, best))]
    return float(np.nanmean([a for k, a in ap if k]) if any(k for k, _ in ap) else 0), round(float(best), 2), rows


def train(before, layer, labels, field, path, area=None, cell=0.0, bands=None, epochs=40, point=0.0, seed=0, report=lambda t: None, stop=lambda: False):
    torch = nets.torch_()
    old = before["bilgi"]
    s = deep.samples(layer, labels, field, deep.OBJECT, area, True, cell or old["cell"], bands or old["bands"], 256, point, seed, report)
    if len(s.bands) != 3:
        raise PaftaError("Bu başlangıç modeli kırmızı, yeşil ve mavi olmak üzere üç bant ister.")
    with deep._open(layer) as src, deep.Grid(src, s.cell, s.bands) as g:
        span = g.to_byte().range
    if span is not None:
        for im in s.images:
            im[:] = np.clip((im - span[0]) / span[1] * 255, 0, 255)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    rng = np.random.default_rng(seed)
    n, was = len(s.classes), len(old["classes"])
    state = dict(before["net"])
    if n != was:            # her sınıf (örneğin ağaç türü) hazır modelin ağaç bilgisiyle başlar
        for k in ("weight", "bias"):
            v = state[f"head.classification_head.cls_logits.{k}"]
            v = v.view(9, was, *v.shape[1:]).mean(1, keepdim=True)
            state[f"head.classification_head.cls_logits.{k}"] = v.repeat(1, n, *[1] * (v.dim() - 2)).reshape(9 * n, *v.shape[2:])
    net = nets.retinanet(n, TILE)
    net.load_state_dict(state, strict=False)
    net.eval()              # normalleştirme katmanları olduğu gibi kalır
    learn, check = np.flatnonzero(~s.val), np.flatnonzero(s.val)
    check = check[:40]
    for p in net.backbone["body"].parameters():
        p.requires_grad_(False)
    fast, slow = list(net.head.parameters()), list(net.backbone["fpn"].parameters())
    opt = torch.optim.AdamW([{"params": fast, "lr": 1e-4}, {"params": slow, "lr": 3e-5}], weight_decay=1e-4)
    score, limit, rows = _check(torch, net, s, check, old["overlap"])
    first = score
    report(f"Hazır modelin denetim başarısı %{100 * score:.0f}")
    keep = lambda: {k: v.detach().clone() for k, v in net.state_dict().items() if not k.startswith("backbone.body")}
    best, history, since = (score, limit, rows, keep(), 0), [{"tur": 0, "kayıp": np.nan, "başarı": 100 * score}], 0
    steps, epochs = min(max(len(learn), 24), MOST), int(epochs)
    rich = np.array([1.0 + 2 * min(len(s.items[i]), 3) for i in learn])
    for epoch in range(1, epochs + 1):
        total, done = 0.0, 0
        for k, i in enumerate(rng.choice(learn, steps, p=rich / rich.sum()), 1):
            if stop():
                break
            im, ok, box, kind = _cut(s, i, rng)
            x = (torch.from_numpy(im[None]) / 255 - net.mean) / net.std
            size = int(TILE * 2)
            with torch.no_grad():
                f = net.backbone["body"](torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False))[2:]
            loss = _loss(torch, net, net.backbone["fpn"](f), torch.from_numpy(box * 2).float(), torch.from_numpy(kind).long(),
                         torch.from_numpy(ok.repeat(2, 0).repeat(2, 1).copy()))
            (loss / 2).backward()
            total, done = total + float(loss.detach()), done + 1
            if k % 2 == 0 or k == steps:
                torch.nn.utils.clip_grad_norm_([*fast, *slow], 1.0)
                opt.step()
                opt.zero_grad()
            if k % 10 == 0:
                report(f"Tur {epoch}/{epochs}: {k}/{steps} parça (en iyi %{100 * best[0]:.0f}, hazır model %{100 * first:.0f})")
        if stop() and not done:
            break
        score, limit, rows = _check(torch, net, s, check, old["overlap"])
        history.append({"tur": epoch, "kayıp": total / max(done, 1), "başarı": 100 * score})
        report(f"Tur {epoch}/{epochs}: başarı %{100 * score:.0f} (hazır model %{100 * first:.0f})")
        since = 0 if score > best[0] + 1e-3 else since + 1
        if score > best[0]:
            best = score, limit, rows, keep(), epoch
        if stop() or since >= 4:
            break
        if since == 2:
            for g in opt.param_groups:
                g["lr"] /= 3
    net.load_state_dict(best[3], strict=False)
    info = {**old, "classes": s.classes, "bands": s.bands, "cell": s.cell, "threshold": best[1], "epochs": best[4], "score": best[0], "first": first,
            "metrics": best[2], "count": s.count, "photos": len(s.images)}
    report("Model kaydediliyor")
    save(torch, net, Path(path), deep.json.loads(deep.json.dumps(info, default=float)))
    return info, pd.DataFrame(history)


def save(torch, net, path, info):
    for p in net.parameters():
        p.requires_grad_(False)
    try:
        deep._export(torch, net.eval(), path, info, torch.zeros(1, 3, TILE, TILE), ["kutu", "guven"], None)
        drop = ("mid", "wh", "mean", "std")
        torch.save({"net": {k: v for k, v in net.state_dict().items() if k not in drop}, "bilgi": info, "mean": None, "std": None}, deep._weights(path))
    except OSError as exc:
        raise PaftaError(f"Model yazılamadı: {path}\n{exc}") from exc
