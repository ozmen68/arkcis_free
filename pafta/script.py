"""Python penceresinde ve betiklerde kullanılan `pafta` nesnesi, eklentiler ve komut satırından çalıştırma."""
import hashlib
import sys
import traceback
from pathlib import Path

from . import __version__, core, model, tools
from .core import Layer, PaftaError

HELP = """pafta.katmanlar()                       haritadaki katman adları
pafta.katman("Parseller")               katmanı alır; tablosu katman.gdf içindedir
pafta.ac("C:/veri/yol.shp")             dosya açar (.gdb için: pafta.ac(yol, "katman adı"))
pafta.araclar("eğim")                   araç kimliklerini arar
pafta.yardim("buffer")                  aracın parametreleri
pafta.calistir("buffer", a=katman, metres=50)   aracı çalıştırır, sonucu döndürür
pafta.ekle(sonuc, "Yeni ad")            katmanı haritaya ekler
pafta.kaydet(sonuc, "C:/veri/sonuc.gpkg")       dosyaya yazar
pafta.model("C:/veri/is.paftamodel", girdi=katman)   kayıtlı modeli çalıştırır
pafta.turlar(katman, "il")              katmanı alanın değerlerine böler: [(ad, katman)]
pafta.dosyalar("C:/veri", "raster")     klasördeki dosyaları açar: (ad, katman)
pafta.kosul(katman, "count", ">", 0)    ölçüyü karşılaştırır: count, sum, mean, min, max
pafta.birlestir({"ad": katman}, "tur")  katmanları tek katmanda toplar"""


class Api:
    """`host` arayüzü sağlar: layers(), add(katmanlar). Arayüzsüz çalışmada katmanları kendisi tutar."""

    def __init__(self, layers=None, add=None, folder=None, say=print):
        self._own = []
        self._layers = layers or (lambda: self._own)
        self._add = add or self._own.extend
        self.klasor = str(folder or Path.cwd())
        self._say = say
        self.surum = __version__

    def katmanlar(self):
        return [l.name for l in self._layers()]

    def katman(self, ad):
        found = [l for l in self._layers() if l.name == ad]
        if not found:
            raise PaftaError(f"“{ad}” adlı katman yok. Olanlar: {', '.join(self.katmanlar()) or 'hiç katman yok'}")
        return found[0]

    def ac(self, yol, katman=None):
        if not Path(yol).exists():
            raise PaftaError(f"Dosya yok: {yol}")
        return tools.open_any(yol, katman)

    def ekle(self, katman, ad=None):
        """Katmanı, GeoDataFrame'i ya da bunların listesini haritaya ekler."""
        if isinstance(katman, (list, tuple)):
            return [self.ekle(k, ad) for k in katman]
        layer = katman if isinstance(katman, Layer) else Layer(ad or "Sonuç", katman)
        if ad:
            layer.name = ad
        if not any(l is layer for l in self._layers()):
            self._add([layer])
        return layer

    def araclar(self, ara=""):
        words = core.fold(ara).split()
        found = [t for t in tools.ALL.values() if all(w in core.fold(f"{t.id} {t.title} {t.group}") for w in words)]
        self._say("\n".join(f"{t.id:24} {t.title}" for t in found) or "Araç bulunamadı.")

    def yardim(self, arac=None):
        if arac is None:
            return self._say(HELP)
        t = tools.get(arac)
        lines = [f"{t.title}: {t.note}" if t.note else t.title]
        for key, label, kind, arg in t.params:
            more = f"seçenekler: {', '.join(x for x, _ in arg)}" if kind == "choice" else (
                "isteğe bağlı" if kind in tools.LAYERS and arg else f"varsayılan: {arg}" if arg not in (None, "") else "")
            lines.append(f"  {key:12} {label}" + (f" ({more})" if more else ""))
        if t.suffix:
            lines.append("  cikti        çıktı .tif dosyası (yazılmazsa proje klasöründe yeni ad)")
        return self._say("\n".join(lines))

    def calistir(self, arac, cikti=None, ad=None, rasterler=None, **parametreler):
        """Aracı çalıştırır. Tek sonuç varsa katmanı, birden çoksa listeyi döndürür."""
        tool = tools.get(arac)
        values = {}
        for key, v in parametreler.items():
            p = tool.param(key)
            if p and p[2] in tools.LAYERS and v is not None and not isinstance(v, Layer):
                v = self.katman(v) if isinstance(v, str) else Layer("veri", v)
            elif p and p[2] == "rasters":
                v = [self.katman(x) if isinstance(x, str) else x for x in v]
            values[key] = v
        if rasterler:
            rasters = [model._named(l, n) for n, l in rasterler.items()]
        else:
            rasters = [l for l in self._layers() if l.raster and not l.online]
        if tool.suffix and not cikti:
            first = next((x for v in values.values() for x in (v if isinstance(v, list) else [v]) if isinstance(x, Layer)), None)
            cikti = tools.free_path(self.klasor, f"{first.name}_{tool.suffix}" if first else tool.suffix)
        out = tools.execute(arac, values, cikti, ad, rasters)
        return out[0] if len(out) == 1 else out or None

    def kaydet(self, katman, yol):
        gdf = katman.gdf if isinstance(katman, Layer) else katman
        if gdf is None:
            raise PaftaError("Raster katman zaten dosyada duruyor: " + str(katman.raster))
        name = katman.name if isinstance(katman, Layer) else None
        core.export(gdf, yol, name if Path(yol).suffix.lower() in (".gdb", ".gpkg") else None)
        return str(yol)

    # --- modellerdeki tekrar ve koşulun karşılıkları
    def turlar(self, katman, alan=None):
        return model.split(katman, alan or "")

    def dosyalar(self, klasor, tur="raster"):
        for ad, yol in model.files(klasor, tur):
            yield ad, tools.open_any(yol)

    def liste(self, metin, sayi=True):
        return model.listed(metin, sayi)

    def kosul(self, neyin, olcu, islem, deger, alan=None):
        return model.holds(model.measure(neyin, olcu, alan), islem, deger)

    def birlestir(self, katmanlar, alan="tur"):
        """{ad: katman} ya da {ad: [katmanlar]}; boşsa None."""
        rows = [(", ".join(map(str, k)) if isinstance(k, tuple) else str(k), v) for k, v in katmanlar.items() if v is not None]
        if not rows:
            return None
        if isinstance(rows[0][1], list):
            return [model.merge([(k, v[n]) for k, v in rows], alan) for n in range(len(rows[0][1]))]
        return model.merge(rows, alan)

    def model(self, yol, klasor=None, **girdiler):
        """Girdiler, modeldeki girdi adıyla verilir; boşluk yerine alt çizgi yazılır."""
        m = model.load(yol)
        names = {i["label"].replace(" ", "_"): i["id"] for i in m["inputs"]}
        unknown = set(girdiler) - set(names)
        if unknown:
            raise PaftaError(f"Modelde olmayan girdi: {', '.join(sorted(unknown))}. Olanlar: {', '.join(names) or 'yok'}")
        values = {names[k]: self.katman(v) if isinstance(v, str) and next(
            i for i in m["inputs"] if i["id"] == names[k])["kind"] in tools.LAYERS and not Path(v).is_dir() else v for k, v in girdiler.items()}
        return model.run(m, values, klasor or self.klasor, lambda n, total, text: self._say(f"{n}/{total} {text}"))


def explain(exc, filename, source=""):
    """Kullanıcının kendi satırlarını gösteren kısa hata metni."""
    if isinstance(exc, SyntaxError):
        return "".join(traceback.format_exception_only(exc)).rstrip()
    rows = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == filename]
    lines = source.split("\n")
    where = "".join(f"  satır {f.lineno}: {f.line or (lines[f.lineno - 1].strip() if f.lineno <= len(lines) else '')}\n" for f in rows)
    if isinstance(exc, PaftaError):
        return f"{where}Hata: {exc}"
    return f"{where}{type(exc).__name__}: {exc}"


# --- eklentiler ----------------------------------------------------------------------------
class Plugin:
    """Eklenti dosyasındaki `kur(eklenti)` işlevine verilen nesne."""

    def __init__(self, name):
        self.name, self.tools = name, []

    def arac(self, kimlik, baslik, parametreler, islev, aciklama="", grup=None, cikti=None):
        """`islev(**parametreler)` katman ya da GeoDataFrame döndürür. `cikti` verilirse araç raster üretir ve
        sonucu `cikti_yolu` parametresindeki .tif dosyasına yazar."""
        params = [tuple(p) + (None,) * (4 - len(p)) for p in parametreler]
        known = (*tools.LAYERS, "field", "number_field", "fields", "number", "cell", "cell_m", "check", "choice", "text", "lines", "file")
        for key, _, kind, arg in params:
            if kind.split(":")[0] not in known:
                raise PaftaError(f"{baslik}: “{kind}” diye bir parametre türü yok. Olanlar: {', '.join(known)}")
            if not str(key).isidentifier() or key == "cikti_yolu":
                raise PaftaError(f"{baslik}: “{key}” parametre adı olamaz.")
            if kind == "number" and arg is None or kind == "choice" and not arg:
                raise PaftaError(f"{baslik}: “{key}” için varsayılan değer ya da seçenekler gerekli.")

        def fn(v, path):
            result = islev(**v, cikti_yolu=path) if cikti else islev(**v)
            return result
        self.tools.append(tools.Tool(f"{self.name}.{kimlik}", grup or f"Eklenti: {self.name}", baslik, aciklama, params, fn,
                                     cikti, None, self.name))


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_plugin(path):
    """Eklentiyi çalıştırıp araçlarını kaydeder; hata olursa hiçbirini bırakmaz. Araç sayısını döndürür."""
    path = Path(path)
    unload_plugin(path.stem)
    plugin, space = Plugin(path.stem), {"__name__": f"pafta_eklenti_{path.stem}", "__file__": str(path)}
    try:
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), space)
        if not callable(space.get("kur")):
            raise PaftaError("Dosyada kur(eklenti) işlevi yok.")
        space["kur"](plugin)
        for t in plugin.tools:
            tools.register(t)
    except Exception as exc:
        unload_plugin(path.stem)
        raise PaftaError(f"{path.name} yüklenemedi:\n{explain(exc, str(path))}") from exc
    return len(plugin.tools)


def unload_plugin(name):
    for key in [k for k, t in tools.ALL.items() if t.origin == name]:
        del tools.ALL[key]


EXAMPLE = '''"""Örnek Pafta eklentisi: her nesneyi çevreleyen dikdörtgeni üretir."""


def dikdortgen(katman, pay):
    veri = katman.subset().copy()
    veri[veri.geometry.name] = veri.geometry.envelope.buffer(pay, join_style="mitre")
    return veri


def kur(eklenti):
    eklenti.arac("dikdortgen", "Çevreleyen dikdörtgen",
                 [("katman", "Katman", "vector"), ("pay", "Çevre payı", "number", 0.0)],
                 dikdortgen, "Her nesnenin sınır dikdörtgenini çizer.")
'''


# --- komut satırı ----------------------------------------------------------------------------
def run_file(path, args=(), plugins=()):
    """Betiği arayüz olmadan çalıştırır. Çıktı, betiğin yanındaki .log dosyasına da yazılır. Çıkış kodu döndürür."""
    path = Path(path).resolve()
    log = open(path.with_suffix(".log"), "w", encoding="utf-8")

    class Both:
        def write(self, text):
            log.write(text)
            log.flush()
            if old is not None:
                old.write(text)

        def flush(self):
            pass
    old, old_err, argv = sys.stdout, sys.stderr, sys.argv
    sys.stdout = sys.stderr = Both()
    sys.argv = [str(path), *args]
    try:
        for p in plugins:
            try:
                load_plugin(p)
            except PaftaError as exc:
                print(exc)
        space = {"__name__": "__main__", "__file__": str(path), "pafta": Api(folder=path.parent)}
        exec(compile(path.read_text(encoding="utf-8-sig"), str(path), "exec"), space)
        return 0
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else int(exc.code is not None)
    except Exception as exc:
        print(explain(exc, str(path)))
        return 1
    finally:
        sys.stdout, sys.stderr, sys.argv = old, old_err, argv
        log.close()
