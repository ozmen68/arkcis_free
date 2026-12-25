"""Hazır eğitilmiş model kütüphanesi: indirme, özet denetimi ve programın model biçimine çevirme."""
import hashlib
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import deep, nets, tune
from .core import PaftaError
from .online import AGENT, CACHE

HUB = "https://huggingface.co"
OWN = "https://github.com"      # kendi eğittiğimiz modeller: uygulamanın deposunda ayrı bir dal
OUTLINE = "sınır"
BUILDING = "bina"
FIELD = "tarla"
WORD = "söz"
CLOUD = "bulut"


@dataclass(frozen=True)
class Entry:
    id: str
    title: str
    task: str                 # deep.PIXEL, deep.OBJECT ya da OUTLINE
    text: str
    limits: str
    licence: str
    credit: str
    repo: str
    revision: str             # sabit sürüm: dosya sonradan değişse de aynı model iner
    file: str
    sha256: str
    size: int
    files: tuple = ("model.onnx",)
    terms: str = ""           # lisans metninin adresi (özel koşullu modellerde)
    hub: str = HUB
    more: tuple = ()          # yanında inen dosyalar: (ad, özet, boyut)

    @property
    def page(self):
        return f"{self.hub}/{self.repo}" + (f"/tree/{self.revision}" if self.hub != HUB else "")

    @property
    def url(self):
        if self.hub != HUB:
            return f"https://raw.githubusercontent.com/{self.repo}/{self.revision}/{self.file}"
        return f"{HUB}/{self.repo}/resolve/{self.revision}/{self.file}"


# modelin kendi sınıf sırası (19 çıktıdan geçerli 15'i): çıktı numarası, ad, renk
LAND = [(0, "Bina", "#db0e9a"), (1, "Geçirimli yüzey", "#938e7b"), (2, "Geçirimsiz yüzey (yol, otopark)", "#f80c00"), (3, "Çıplak toprak", "#a97101"), (4, "Su", "#1553ae"),
        (5, "İğne yapraklı ağaç", "#194a26"), (6, "Geniş yapraklı ağaç", "#46e483"), (7, "Çalılık", "#f3a60d"), (8, "Bağ", "#660082"), (9, "Otsu alan", "#55ff00"),
        (10, "Tarım alanı", "#fff30d"), (11, "Sürülmüş toprak", "#e4df7c"), (12, "Yüzme havuzu", "#3de6eb"), (13, "Kar", "#ffffff"), (17, "Sera", "#8ab3a0")]

ALL = {e.id: e for e in (
    Entry("arazi", "Arazi örtüsü (FLAIR)", deep.PIXEL,
          "Hava fotoğrafından bina, yol, su, ağaç, tarım ve sera dahil 15 sınıflı arazi örtüsü haritası çıkarır. Kendi örneklerinle model eğitirken başlangıç modeli de olur.",
          "20 cm hücreli, renkli hava fotoğrafıyla ve Fransa'da eğitildi. Başka ülkelerde ve mevsimlerde orman ile otsu alan karışabilir.",
          "Etalab 2.0 (kaynak gösterilir)", "IGN Fransa, FLAIR-INC", "IGNF/FLAIR-INC_rgb_15cl_resnet34-unet", "d8a81bc5bc46357677ba0569e83c4c68d3f78b89",
          "FLAIR-INC_rgb_15cl_resnet34-unet_weights.pth", "d0033871116361360fa6d2024cc4425a01858afdff1bef2ed1d35514cd48a015", 97_932_755, ("model.onnx", "model.egitim")),
    Entry("bina", "Bina tabanı (DINOv3, HOT)", BUILDING, "Hava, drone ve yüksek çözünürlüklü uydu görüntüsünde binaları tek tek bulur; bitişik binaları ayırır, sınırları dik açılı çizer.",
          "30-50 cm hücreli görüntüde en iyi sonucu verir. Yan duran yüksek binalarda cephe de çatıya katılabilir; çok sık ve düzensiz mahallede bazı binalar bölünür ya da birleşir.",
          "CC BY 4.0; omurgası Meta DINOv3 lisanslı (askerî amaçla ve silah işinde kullanılamaz)", "Humanitarian OpenStreetMap Team; omurga: Meta AI, DINOv3", "hotosm/dinov3s-buildings",
          "f7254545dfbbf10a40594d5a5fb62136902000ae", "model.onnx", "9a28e28403accc06c70a3104aedb31eca50401ed23c8ba4314b26357c25e9043", 219_574_600,
          terms="https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md"),
    Entry("agac", "Ağaç tacı (DeepForest)", deep.OBJECT, "Hava ya da drone görüntüsünde ağaçları tek tek bulur; her ağaç için kutu, güven ve boyut verir. Kendi örneklerinle bölgendeki ağaçlara uyarlanabilir.",
          "10 cm hücreli renkli görüntüyle ve ABD ormanlarında eğitildi. Taçların iç içe geçtiği sık ormanda sayım eksik kalabilir.",
          "MIT", "Weecology, DeepForest", "weecology/deepforest-tree", "cc21436bc5d572dde8ff5f93c1e71a32f563cace", "model.safetensors",
          "d37a7af0b5ba2754282a80d41b4c7b66e8c7149234df5bf3f41bdaf57d329fc8", 129_049_980, ("model.onnx", "model.egitim")),
    Entry("arac", "Araç (Pafta)", deep.OBJECT, "Drone ve hava görüntüsünde otomobilleri ve kamyon, otobüs gibi ağır taşıtları tek tek bulur ve sayar. Kendi örneklerinle uyarlanabilir.",
          "10-15 cm hücreli, tepeden çekilmiş renkli görüntüyle ve Kıbrıs ile İspanya yollarında eğitildi. 30 cm ve daha kaba görüntüde kullanma; ağır taşıt az örnekle öğrenildi: otomobille ve çatı üstü cihazlarla karışabilir.",
          "CC BY 4.0 (kaynak gösterilir)", "Pafta. Veri: Makrigiorgis, Kolios, Kyrkou (Kıbrıs Üniversitesi, KIOS); Puertas, De-Las-Heras, Sánchez-Soriano (İspanya). Başlangıç ağırlıkları: IGN FLAIR",
          "ozmen68/arkcis_free", "fdc913e7fef38a2ae02912858663018c61905a24", "arac.pt", "fcee1266f4da934e0659f4a7bde3389141c5287653a57956732446e69fdb4e85", 48_967_291, ("model.onnx", "model.egitim"), hub=OWN),
    Entry("tarla", "Tarla sınırı (Fields of The World)", FIELD, "Bir yılın dört mevsimlik Sentinel-2 görüntüsünden tarlaları tek tek çizer. Görüntüleri kendisi arayıp indirir; senden yalnızca alan ve yıl ister.",
          "Uydu hücresi 10 m olduğu için birkaç dekardan küçük ve şerit gibi dar parseller birleşebilir. Yapanların denemesinde tarlaların yaklaşık yarısı tek tek doğru ayrıldı; sonuç kadastro sınırı değildir.",
          "CC BY 4.0 (kaynak gösterilir)", "Fields of The World, FTW-Q", "fieldsoftheworld/ftw-q", "fc182b29879d5bcf20dc4e28cb758731817fbf3f", "ftw-q-unet-efb3.onnx",
          "d14285f91870a79833aac3529650f385afec605ed415acdf2227a02a0a88d036", 51_037_786),
    Entry("sozcuk", "Yazıyla arama (Git-RSCLIP)", WORD, "“Yüzme havuzu”, “tekne”, “tenis kortu” gibi bir sözle anlattığın nesneleri görüntüde arar; örnek çizmek ya da eğitim gerekmez.",
          "Bulduklarını gözden geçir: küçük ve seyrek görülen nesnelerde kaçırabilir ya da benzerini gösterebilir. En iyi sonuç 10-50 cm hücreli renkli görüntüde alınır.",
          "Apache 2.0", "Chenyang Liu ve ark., Git-RSCLIP; temeli Google SigLIP", "lcybuaa/Git-RSCLIP-base", "7870d619c5260add0f02eeee5d64ad61222339fc", "model.safetensors",
          "f412d26aab23cf124c83216cbbeee848aac7e6a7afa0e2966101373cf30dc1ca", 406_360_284, ("gorsel.onnx", "islemci.onnx", "metin.onnx", "sozluk.json"),
          more=(("tokenizer.json", "c6e405cb7c670d56636a9402c81023a55bc6c3c53d89cf02b92f5c5005bfe920", 2_399_357),)),
    Entry("bulut", "Nokta bulutu sınıflama (FRACTAL)", CLOUD, "LiDAR nokta bulutunu zemin, bitki, bina, su ve köprü olarak sınıflar.",
          "Uçaktan alınmış, metrekarede 10-40 noktalı ve Fransa'dan bulutlarla eğitildi. Renk ve kızılötesi olmadan da çalışır, ama doğruluğu düşer.",
          "Etalab 2.0 (kaynak gösterilir)", "IGN Fransa, FRACTAL", "IGNF/FRACTAL-LidarHD_7cl_randlanet", "6ef0c46e11ab7fa9d20f3d9e39986c46dbd3814e",
          "FRACTAL-LidarHD_7cl_randlanet.ckpt", "58baca3fbc00af2fa4af2a26cea345c08decbbba0215d21d6640c412a42e8cd1", 13_631_452),
    Entry("sinir", "Tıklayarak sınır (SAM 2.1)", OUTLINE, "Tıkladığın bina, tarla, otopark ya da ağacın sınırını kendiliğinden çizer. Kutu ve nokta katmanlarını gerçek sınıra da çevirir.",
          "Nesnenin ne olduğunu söylemez, yalnızca sınırını çizer.", "Apache 2.0", "Meta AI, SAM 2.1; ONNX: vietanhdev", "vietanhdev/segment-anything-2.1-onnx-models",
          "6a3ac868340a3196a349050a6efae22a5acc0330", "sam2.1_hiera_tiny_20260221.zip", "c602cb3f6fd297312a415f885f0df3f0eef9fbb334b069c9d30e828f2ae7c69a", 116_507_723,
          ("encoder.onnx", "decoder.onnx")),
)}


def home():
    return Path(os.environ.get("PAFTA_MODELS") or CACHE.parent / "modeller")


def folder(key):
    return home() / key


def ready(key):
    e = ALL[key]
    try:
        made = json.loads((folder(key) / "bilgi.json").read_text("utf-8"))
    except (OSError, ValueError):
        return False
    return made.get("sha256") == e.sha256 and all((folder(key) / f).is_file() for f in e.files)


def path(key):
    if not ready(key):
        raise PaftaError(f"“{ALL[key].title}” modeli indirilmemiş. Görüntü > Hazır model kütüphanesi'nden indir.")
    return folder(key) / ALL[key].files[0]


def remove(key):
    shutil.rmtree(folder(key), ignore_errors=True)


def download(e, target, report=lambda t: None, part=None):
    """Dosyayı indirir ve özetini denetler; özet tutmazsa dosya kullanılmaz."""
    file, sha256, size = part or (e.file, e.sha256, e.size)
    url = e.url if part is None else e.url[:-len(e.file)] + file
    digest, done = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=60) as r, open(target, "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
                digest.update(block)
                done += len(block)
                if done > size + (1 << 20):
                    raise PaftaError("İndirilen dosya beklenenden büyük; kullanılmadı.")
                report(f"{e.title} indiriliyor: {done / 1e6:.0f} / {size / 1e6:.0f} MB")
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise PaftaError(f"Model indirilemedi. İnternet bağlantını ve kurum ağının {e.url.split('/')[2]} adresine izin verdiğini denetle.\n{exc}") from exc
    if digest.hexdigest() != sha256:
        raise PaftaError("İndirilen dosya bozuk ya da değiştirilmiş; kullanılmadı. Yeniden dene.")


def install(key, report=lambda t: None, source=None):
    """Modeli indirir (ya da `source` dosyasını alır), çevirir ve kütüphaneye koyar."""
    e = ALL[key]
    if key in ("arazi", "agac", "arac", "sozcuk", "bulut"):
        nets.torch_()     # çeviri için gerekir; büyük dosyayı boşuna indirmeyelim
    try:
        home().mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(home()).free < e.size * 4:
            raise PaftaError(f"Model için diskte en az {e.size * 4 / 1e9:.1f} GB boş yer gerekiyor.")
        work = Path(tempfile.mkdtemp(prefix=f".{key}_", dir=home()))
    except OSError as exc:
        raise PaftaError(f"Model klasörü yazılamıyor: {home()}\n{exc}") from exc
    try:
        raw = work / "indirilen"
        if source is None:
            download(e, raw, report)
        else:
            shutil.copyfile(source, raw)
            if hashlib.sha256(raw.read_bytes()).hexdigest() != e.sha256:
                raise PaftaError("Bu dosya beklenen model dosyası değil.")
        for part in e.more:
            if source is None:
                download(e, work / part[0], report, part)
            else:
                shutil.copyfile(Path(source).with_name(part[0]), work / part[0])
                if hashlib.sha256((work / part[0]).read_bytes()).hexdigest() != part[1]:
                    raise PaftaError(f"{part[0]} beklenen dosya değil.")
        report(f"{e.title} hazırlanıyor")
        {"arazi": _land, "agac": _tree, "arac": _car, "sinir": _outline, "bina": _copy, "tarla": _copy, "sozcuk": _word, "bulut": _cloud}[key](raw, work, e)
        raw.unlink()
        (work / "bilgi.json").write_text(json.dumps({"sha256": e.sha256, "ad": e.title, "lisans": e.licence, "kaynak": e.page, "yapan": e.credit}, ensure_ascii=False, indent=1), "utf-8")
        remove(key)
        os.replace(work, folder(key))
    except OSError as exc:
        raise PaftaError(f"Model kaydedilemedi: {exc}") from exc
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return path(key)


def _base(e, **more):
    return {"task": e.task, "bands": [1, 2, 3], "byte": True, "source": f"{e.credit} - {e.licence} - {e.page}", **more}


def _land(raw, work, e):
    torch = nets.torch_()
    state = torch.load(raw, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    mean, std = [105.08, 110.87, 101.82], [52.17, 45.38, 44.0]
    net, head, use = nets.unet34(len(LAND), mean, std), "model.seg_model.", [i for i, _, _ in LAND]
    got = {k[len(head):]: v for k, v in state.items() if k.startswith(head)}
    for k in ("segmentation_head.0.weight", "segmentation_head.0.bias"):   # eğitimde kullanılmayan sınıflar atılır
        got[k] = got[k][use].clone()
    _load(net, got)
    info = _base(e, classes=[n for _, n, _ in LAND], colors=[c for _, _, c in LAND], cell=.2, size=None, arch="unet34", threshold=.5)
    deep._save(torch, net.eval(), work / "model.onnx", info, mean, std)


def _tree(raw, work, e):
    torch = nets.torch_()
    net = nets.retinanet(1, 400)
    _load(net, {k.removeprefix("model."): torch.from_numpy(v) for k, v in _safetensors(raw).items()})
    info = _base(e, classes=["Ağaç"], cell=.1, form="kutu", tile=400, pad=50, threshold=.3, overlap=.15, size=None, arch=tune.ARCH)
    tune.save(torch, net, work / "model.onnx", info)


def _car(raw, work, e):
    torch = nets.torch_()
    got = torch.load(raw, map_location="cpu", weights_only=True)
    names = ["Otomobil", "Ağır taşıt"]
    net = nets.unet34(len(names) + 5, got["mean"], got["std"], True)
    _load(net, {k: v.float() if v.is_floating_point() else v for k, v in got["net"].items()})
    info = _base(e, classes=names, cell=.125, size=64, arch="unet34", threshold=got["threshold"])
    deep._save(torch, net.eval(), work / "model.onnx", info, got["mean"], got["std"])


def _cloud(raw, work, e):
    from . import cloudnet
    cloudnet.convert(nets.torch_(), cloudnet.checkpoint(raw)["state_dict"], work, _base(e, classes=cloudnet.NAMES))


def _word(raw, work, e):
    from . import wordfind
    words = work / "tokenizer.json"
    (work / "sozluk.json").write_text(json.dumps(json.loads(words.read_text("utf-8"))["model"]["vocab"], ensure_ascii=False), "utf-8")
    words.unlink()
    wordfind.convert(nets.torch_(), _safetensors(raw), work, _base(e, classes=[]))


def _load(net, state):
    missing, extra = net.load_state_dict(state, strict=False)
    lost = [k for k in missing if k not in ("mean", "std", "mid", "wh")]
    if lost or extra:
        raise PaftaError(f"Model dosyası beklenen yapıda değil ({len(lost)} eksik, {len(extra)} fazla katman).")


def _safetensors(file):
    data = Path(file).read_bytes()
    n = int.from_bytes(data[:8], "little")
    out = {}
    for k, v in json.loads(data[8:8 + n]).items():
        if k != "__metadata__":
            a, b = v["data_offsets"]
            out[k] = np.frombuffer(data[8 + n + a:8 + n + b], {"F16": "<f2", "F32": "<f4", "I64": "<i8"}[v["dtype"]]).reshape(v["shape"]).copy()
    return out


def _copy(raw, work, e):
    shutil.copyfile(raw, work / e.files[0])


def _outline(raw, work, e):
    with zipfile.ZipFile(raw) as z:
        for part in ("encoder", "decoder"):
            name = next(n for n in z.namelist() if n.endswith(f"{part}.onnx"))
            with z.open(name) as src, open(work / f"{part}.onnx", "wb") as dst:
                shutil.copyfileobj(src, dst)
