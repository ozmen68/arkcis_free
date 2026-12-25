"""Otomatik kayıt: program beklenmedik biçimde kapanırsa kaydedilmemiş çalışma geri gelir.

Her açık pencerenin kendi klasörü ve kilidi vardır. Düzgün kapanışta klasör silinir; kilidi boşta kalan klasör yarım kalmış oturumdur."""
import json
import os
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QLockFile, QObject, QRunnable, QThreadPool, QTimer, Signal

from . import core

EVERY = 180                 # saniye
KEEP_DAYS = 30


class _Signals(QObject):
    done = Signal(float, str)


class _Save(QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn, self.signals = fn, _Signals()

    def run(self):
        start, error = time.monotonic(), ""
        try:
            self.fn()
        except Exception as exc:            # yedek alınamadıysa çalışma sürer
            error = str(exc) or type(exc).__name__
        try:
            self.signals.done.emit(time.monotonic() - start, error)
        except RuntimeError:
            pass                            # pencere bu arada kapandı


class AutoSave(QObject):
    """`win` penceresini düzenli aralıkla kendi klasörüne yazar; kullanıcının dosyalarına dokunmaz."""
    failed = Signal(str)

    def __init__(self, win, root, every=EVERY):
        super().__init__(win)
        self.win, self.root, self.every = win, Path(root), every
        self.folder = self.root / uuid.uuid4().hex[:12]
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = QLockFile(str(self.folder / "kilit"))
        self.lock.setStaleLockTime(0)
        self.lock.tryLock(0)
        self.pool = QThreadPool(maxThreadCount=1)
        self.job, self.saved, self._mark, self._drop = None, None, None, False
        self.timer = QTimer(self, singleShot=True)
        self.timer.timeout.connect(self.tick)
        self.timer.start(every * 1000)

    def tick(self):
        if not self.win.modified:
            if self.job is None:
                self.clear()
            self.timer.start(self.every * 1000)
        elif self.job is not None or self.win.changes == self.saved or not (self.win.all_layers() or self.win.layouts):
            self.timer.start(self.every * 1000)
        else:
            self.save()

    def save(self):
        w = self.win
        self._mark, self._drop = w.changes, False
        w.maps[w.map_index].view = list(map(float, w.canvas.extent()))
        first, *rest = [(m.name, [l.snapshot() for l in m.layers], m.crs, m.view) for m in w.maps]
        body = json.loads(json.dumps([w.layouts, w.log.entries, w.extra()], ensure_ascii=False, default=str))      # çizim sürerken değişmesin
        active, info = w.map_index, {"proje": w.project_path, "zaman": time.time(), "katman": len(w.all_layers())}

        def work():
            self.folder.mkdir(parents=True, exist_ok=True)
            core.save_project(self.folder / "oturum.pafta", first[1], first[2], first[3], body[0], first[0], rest, active, body[1], body[2])
            tmp = self.folder / "bilgi.tmp"
            tmp.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.folder / "bilgi.json")
        self.job = _Save(work)
        self.job.signals.done.connect(self._saved)
        self.pool.start(self.job)

    def _saved(self, seconds, error):
        self.job = None
        if error:
            self.failed.emit(error)
        else:
            self.saved = self._mark
        if self._drop:
            self.clear()
        self.timer.start(int(max(self.every, 20 * seconds) * 1000))     # büyük veride daha seyrek

    def clear(self):
        """Çalışma asıl projeye yazıldı ya da bırakıldı: yedek gereksiz."""
        if self.job is not None:
            self._drop = True
            return
        self.saved = None
        for name in ("bilgi.json", "oturum.pafta", "oturum_veri.gpkg"):
            try:
                (self.folder / name).unlink(missing_ok=True)
            except OSError:
                pass

    def close(self):
        """Düzgün kapanış."""
        self.timer.stop()
        self.pool.waitForDone(60000)
        self.job = None
        self.lock.unlock()
        shutil.rmtree(self.folder, ignore_errors=True)


class Found:
    """Yarım kalmış bir oturum. Kilidi elde tutulur; aynı oturumu iki pencere birden açamaz."""

    def __init__(self, folder, info, lock):
        self.folder, self.lock = folder, lock
        self.project = info.get("proje") or None
        self.when = datetime.fromtimestamp(float(info["zaman"]))
        self.count = int(info.get("katman", 0))

    @property
    def path(self):
        return self.folder / "oturum.pafta"

    def text(self):
        name = Path(self.project).stem if self.project else "Adsız proje"
        return f"{name}: {self.when:%d.%m.%Y %H:%M}, {self.count} katman"

    def drop(self):
        self.lock.unlock()
        shutil.rmtree(self.folder, ignore_errors=True)

    def later(self):
        self.lock.unlock()


def unfinished(root, own=None):
    """Yarım kalmış oturumlar, yenisi önce. Boş ve çok eski klasörler temizlenir."""
    out = []
    root = Path(root)
    for folder in root.iterdir() if root.is_dir() else ():
        if not folder.is_dir() or folder == own:
            continue
        lock = QLockFile(str(folder / "kilit"))
        lock.setStaleLockTime(0)                    # yalnızca süreci ölmüş kilit bırakılmış sayılır
        if not lock.tryLock(0):
            continue
        try:
            found = Found(folder, json.loads((folder / "bilgi.json").read_text(encoding="utf-8")), lock)
            old = (datetime.now() - found.when).days > KEEP_DAYS or not found.path.exists()
        except (OSError, ValueError, KeyError, TypeError):
            old = True
        if old:
            lock.unlock()
            shutil.rmtree(folder, ignore_errors=True)
        else:
            out.append(found)
    return sorted(out, key=lambda f: f.when, reverse=True)
