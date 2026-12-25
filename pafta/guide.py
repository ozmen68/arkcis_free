"""Kullanım kılavuzu: konular, araç sayfaları ve internetsiz "nasıl yapılır" araması.

Arama dil modeli kullanmaz. Yazılan sözler köke indirilir, konuların başlığı, örnek soruları ve metniyle karşılaştırılır."""
import html
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from urllib.parse import quote

from . import __version__, guidetext, tools
from .core import fold

LINK = re.compile(r"`([^`]+)`|\[([^\[\]]+? > [^\[\]]+)\]|\{([^{}]+)\}|\*\*(.+?)\*\*")
TITLE, ASK, TAG, BODY = 3.0, 2.4, 1.2, .6         # sözün geçtiği yerin ağırlığı
CHAPTER_TOOLS = "Araçlar (tek tek)"

STOP = set(fold("""nasıl nasil yapılır yapılıyor yaparım yapabilirim yapacağım yapmak yapma yapmam yap istiyorum istiyom isterim lazım gerekiyor
gerek bir bu şu o ve ile ya da de için bana ben benim biz var mı mi mu mü ne neden niye hangi nerede nereden nereye olan olarak gibi kadar
eder ederim etmek edilir etme edebilirim program programda pafta paftada acaba lütfen çok daha en her şey bunu şunu onu göster yardım
kullanılır kullanırım kullanımı kullanma olur oluyor bul bulurum bulmak bulma nedir ki ama hem istedim istediğim olduğunu olduğu öğrenmek öğren görmek vermek nasıldı bilmiyorum""").split())
# "bul", "göster" gibi genel sözler tek başına anlamlı olabilir; yalnızca başka söz varsa atılır.

# Hemen her konuda geçen sözler; aranır ama sonucu tek başına belirlemez.
WEAK = {"harita", "katman", "veri", "dosya", "cikar", "cikart", "ac", "al", "ekle", "olustur", "iste", "yaz", "hazirla", "ayar", "degis", "degistir", "yeni"}

SAME = [s.split() for s in fold("""
resim fotoğraf foto|görüntü raster imaj|sütun kolon field|tablo excel|silmek kaldırmak temizlemek|renk boya renklendir
ayır böl parçala|birleştir kaynaştır tek|mesafe uzaklık uzunluk|metrekare dönüm hektar alan|ekle yükle aç getir|kaydet sakla
aktar dışa export kaydet|yazdır bastır çıktı pdf|adres konum|altlık arkaplan basemap|uydu sentinel landsat|drone iha dron
rota yol güzergah navigasyon|çiz sayısallaştır|yükseklik kot rakım dem|dere akarsu nehir çay|sel taşkın baskın|ev yapı bina konut
araba araç otomobil|bitki ağaç orman|parsel arsa tarla|projeksiyon koordinat datum|hızlı yavaş kasma donma|seç sorgula|yakın yakında çevre
etiket isim yazı ad|sembol simge stil görünüm|internet online çevrimiçi web|telefon mobil cep|hacim hafriyat kübaj|eğim yamaç slope
deprem yıkım hasar|yağmur yağış|autocad otokad dxf dwg|bozul bozuk hatalı|kırp kes clip|çatı bina|sayı adet kaç|paylaş gönder yayınla|geri iptal vazgeç|hata sorun bozuk
""".replace("\n", "|")).split("|") if s.strip()]

ENDINGS = sorted(set(fold("""larından lerinden larında lerinde larının lerinin larını lerini larına lerine larımı lerimi larım lerim larını lerini
ların lerin ları leri lar ler ından inden undan ünden ında inde unda ünde ının inin unun ünün ımı imi umu ümü sını sini sunu sünü sına sine
sından sinden sında sinde ndan nden dan den tan ten nda nde da de ta te nın nin nun nün ın in un ün ını ini unu ünü ına ine una üne
yı yi yu yü ı i u ü a e ya ye sı si su sü ım im um üm la le yla yle
mak mek ma me mam mem maya meye mayı meyi ması mesi masını mesini manın menin ıyor iyor uyor üyor ıyorum iyorum uyorum üyorum
acağım eceğim acak ecek arım erim ar er ır ir ur ür ırım irim urum ürüm dım dim dum düm tım tim tum tüm dı di du dü tı ti tu tü
abilirim ebilirim abilir ebilir yabilirim yebilirim ıp ip up üp an en yan yen lı li lu lü sız siz suz süz ca ce ça çe
yor yorum ken ınca ince unca ünce ılır ilir ulur ülür ıl il ul ül""").split()), key=len, reverse=True)


def stem(word):
    """Çekim eklerini atar; en az üç, uzun sözlerde dört harf bırakır. Sondaki yumuşamayı (renk, rengi) eşitler."""
    for _ in range(3):
        for e in ENDINGS:
            if word.endswith(e) and len(word) - len(e) >= (4 if len(e) < 3 else 3):
                word = word[:-len(e)]
                break
        else:
            break
    if len(word) > 3 and word[-1] in "bgd":
        word = word[:-1] + {"b": "p", "g": "k", "d": "t"}[word[-1]]
    return word


def words(text):
    return re.findall(r"[a-z0-9]+", fold(text).replace("'", " ").replace("’", " "))


def stems(text):
    return [w if any(c.isdigit() for c in w) else stem(w) for w in words(text)]


@dataclass
class Page:
    id: str
    title: str
    chapter: str
    body: list = field(default_factory=list)      # metin satırları
    asks: list = field(default_factory=list)
    near: list = field(default_factory=list)      # ilgili konuların başlıkları
    tool: object = None


def plain(line):
    """Bağlantı ve biçim işaretlerini atar."""
    return LINK.sub(lambda m: next(g for g in m.groups() if g), line)


def topics():
    out, chapter = [], ""
    for line in guidetext.TEXT.strip().splitlines():
        line = line.strip()
        if line.startswith("## "):
            out.append(Page(f"konu-{len(out)}", line[3:], chapter))
        elif line.startswith("# "):
            chapter = line[2:]
        elif line.startswith("? "):
            out[-1].asks += [a.strip() for a in line[2:].split(";") if a.strip()]
        elif line.startswith("> "):
            out[-1].near += [a.strip() for a in line[2:].split(";") if a.strip()]
        elif line:
            out[-1].body.append(line)
    return out


def menu_path(tool):
    """Aracın menüdeki yeri; menüde yoksa None."""
    family, _, sub = tool.group.partition(": ")
    if tool.group in ("Vektör analizi", "Veri"):
        return f"Analiz > {tool.title}"
    return f"{family} > {sub} > {tool.title}" if sub and tool.origin == "Pafta" else None


def _explain(param):
    """Araç alanının tek cümlelik açıklaması."""
    _, label, kind, arg = param
    base = kind.split(":")[0]
    if base in tools.LAYERS:
        text = {"raster": "Haritadaki bir görüntü, yükseklik verisi ya da başka raster", "vector": "Haritadaki bir nokta, çizgi ya da alan katmanı",
                "points": "Haritadaki bir nokta katmanı", "roads": "Haritadaki bir çizgi katmanı", "polygons": "Haritadaki bir alan katmanı",
                "table": "Haritadaki bir katman ya da tablo", "cloud": "Haritadaki bir nokta bulutu"}[base]
        return text + (f". İsteğe bağlı; boş bırakılınca: {arg}." if arg else ".")
    if base == "rasters":
        return "En az iki raster. İşaretle ve gerekiyorsa sıralarını değiştir."
    if base.startswith("fields"):
        return "Katmanın bir ya da daha çok sütunu."
    if base in ("field", "number_field"):
        text = "Katmanın sayı içeren bir sütunu" if base == "number_field" else "Katmanın bir sütunu"
        return text + (f". İsteğe bağlı; seçilmezse: {arg}." if arg else ".")
    if base == "choice":
        names = [t for t, _ in arg]
        return "Seçenekler: " + ", ".join(names[:12]) + (" ve diğerleri." if len(names) > 12 else ".")
    if base in ("cell", "cell_m"):
        return "Hücrenin kenar uzunluğu. Küçük değer daha ayrıntılı ama daha yavaştır. Program veriye uygun bir değer önerir."
    if base == "number":
        return f"Sayı. Hazır gelen değer: {f'{arg:g}'.replace('.', ',')}."
    if base == "check":
        return "Açık ya da kapalı. Hazırda " + ("açıktır." if arg else "kapalıdır.")
    if base == "file":
        return "Sonucun yazılacağı dosya."
    if base == "open":
        return f"Bilgisayarındaki dosya: {arg.split('(')[0].strip()}." if arg else "Bilgisayarındaki dosya."
    if base == "formula":
        return "Rasterlerin adları köşeli ayraç içinde yazılır: `[eğim] * 0.6 + [bakı] * 0.4`"
    sample = " / ".join(str(arg or "").splitlines()[:2])
    return f"Yazı. Örnek: `{sample}`" if sample else "Yazı. Boş bırakılabilir."


def tool_page(tool, near=()):
    path = menu_path(tool)
    body = [tool.note] if tool.note else []
    body.append(f"1. [{path}] aracını aç." if path else f"1. [Analiz > Araç kutusu] penceresinde “{tool.title}” aracını bul ve çift tıkla.")
    body.append("2. Aşağıdaki kutuları doldur.")
    body.append("3. “Çalıştır” düğmesine bas. Sonuç yeni bir katman olarak eklenir; kendi verin değişmez."
                if tool.id != "export" else "3. “Çalıştır” düğmesine bas.")
    body.append("**Kutular**")
    body += [f"- **{p[1]}:** {_explain(p)}" for p in tool.params]
    if tool.suffix:
        body.append("- **Çıktı dosyası:** Sonucun yazılacağı GeoTIFF dosyası.")
    if any(p[2] != "raster" for p in tool.layer_params()):
        body.append("! Katmanda seçim varsa yalnızca seçili nesneler kullanılır.")
    body.append(f'Python penceresinde bu aracın adı: `pafta.calistir("{tool.id}", …)`')
    return Page(f"arac-{tool.id}", tool.title, CHAPTER_TOOLS, body, near=list(near), tool=tool)


class Guide:
    """Bütün sayfalar ve arama dizini."""

    def __init__(self):
        self.topics = topics()
        by_path = defaultdict(list)
        for p in self.topics:
            for m in LINK.finditer("\n".join(p.body)):
                if m[2]:
                    by_path[m[2]].append(p.title)
        self.tools = [tool_page(t, dict.fromkeys(by_path.get(menu_path(t), ()))) for t in tools.ALL.values()]
        self.pages = {p.id: p for p in self.topics + self.tools}
        self.by_title = {p.title: p for p in self.topics}
        self._index()

    def _index(self):
        self.terms, self.seen, self.raw = {}, Counter(), {}
        self.phrases = {}
        for p in self.pages.values():
            w = defaultdict(float)
            for weight, texts in ((TITLE, [p.title]), (ASK, p.asks), (TAG, [p.chapter if not p.tool else p.tool.group]),
                                  (BODY, [plain(x) for x in p.body if not (p.tool and x.startswith(("1.", "2.", "3.", "**", "- **Çıktı", "! ", "Python")))])):
                for t in texts:
                    for raw, s in zip(words(t), stems(t)):
                        w[s] = max(w[s], weight)
                        self.raw[raw] = s
            self.terms[p.id] = dict(w)
            self.seen.update(w.keys())
            self.phrases[p.id] = [frozenset(self._useful(t)) for t in [p.title, *p.asks]]
        self.first = defaultdict(list)
        for t in self.seen:
            self.first[t[:1]].append(t)

    @staticmethod
    def _useful(text):
        """Aramada işe yarayan sözler, {kök: söz}; bütün sözler genelse hepsi."""
        found = words(text)
        kept = [w for w in found if w not in STOP] or found
        return {w if any(c.isdigit() for c in w) else stem(w): w for w in kept}

    def _alike(self, term, word):
        """Dizindeki karşılıklar: {kök: benzerlik}. Eş anlamlı, başlangıcı aynı ve tek harfi yanlış sözler daha az sayılır."""
        out = {}
        for t in self.first.get(term[:1], ()):
            if t == term:
                out[t] = 1.0
            elif len(term) >= 3 and len(t) >= 3 and (t.startswith(term) or term.startswith(t)) and min(len(t), len(term)) / max(len(t), len(term)) >= .5:
                out[t] = .5 + .4 * min(len(t), len(term)) / max(len(t), len(term))
        for group in SAME:
            roots = {stem(g) for g in group}
            if term in roots:
                for r in roots - {term}:
                    if r in self.seen:
                        out[r] = max(out.get(r, 0), .45)
        if term not in out and word not in self.raw and len(word) >= 5 and word.isalpha():
            for raw, t in self.raw.items():
                if len(raw) >= 5 and abs(len(raw) - len(word)) <= 1 and _close(raw, word):
                    out[t] = .85
        return out

    def search(self, text, most=12):
        """(sayfa, puan) listesi; en uygunu başta."""
        query = self._useful(text)
        if not query:
            return []
        n, score, hit, weights = len(self.pages), Counter(), defaultdict(set), {}
        for q, word in query.items():
            alike = self._alike(q, word)
            if not alike:
                continue
            rare = math.log(1 + n / (1 + min(self.seen[t] for t in alike if alike[t] == max(alike.values()))))
            rare *= .35 if q in WEAK and len(query) > 1 else 1
            weights[q] = rare
            for pid, terms in self.terms.items():
                best = max((terms[t] * a for t, a in alike.items() if t in terms), default=0)
                if best:
                    score[pid] += best * rare
                    hit[pid].add(q)
        full = set(query)
        for pid in score:
            score[pid] *= sum(weights[q] for q in hit[pid]) / sum(weights.values())
            close = max((len(full & ph) / len(full | ph) for ph in self.phrases[pid] if ph), default=0)
            score[pid] *= 1 + close
            if self.pages[pid].tool:
                score[pid] *= .8           # aynı işi anlatan adım adım konu öne geçer
        top = score.most_common(most)
        return [(self.pages[pid], s) for pid, s in top if s >= .15 * top[0][1]]

    def html(self, page, live=True):
        """Sayfanın HTML metni. live=False iken komut bağlantıları düz yazıdır."""
        out, kind = [f"<h2>{html.escape(page.title)}</h2>"], None
        for line in page.body:
            m = re.match(r"(\d+\. |- |! )?(.*)", line)
            mark, text = (m[1] or "").strip(), inline(m[2], live)
            want = "ol" if mark[:1].isdigit() else "ul" if mark == "-" else None
            if want != kind:
                if kind:
                    out.append(f"</{kind}>")
                if want:
                    out.append(f'<ol start="{mark[:-1]}">' if want == "ol" else "<ul>")
                kind = want
            if want:
                out.append(f"<li>{text}</li>")
            elif mark == "!":
                out.append(f'<table width="100%" cellpadding="8" style="margin-top:8px" bgcolor="#fdf3dc"><tr><td><b>Dikkat:</b> {text}</td></tr></table>')
            else:
                out.append(f"<p>{text}</p>")
        if kind:
            out.append(f"</{kind}>")
        near = [self.by_title[t] for t in page.near if t in self.by_title]
        if near:
            out.append("<h4>İlgili konular</h4><ul>" + "".join(f'<li>{_a("konu:" + p.id, p.title)}</li>' for p in near) + "</ul>")
        return "\n".join(out)

    def book(self):
        """Bütün konular tek belge olarak (PDF için)."""
        out, chapter = ["<h1>Pafta Kullanım Kılavuzu</h1>", f"<p>Sürüm {__version__}. Aradığını programın içinde kendi sözlerinle de sorabilirsin: F1.</p>"], None
        for name in dict.fromkeys(p.chapter for p in self.topics):
            out.append(f"<p><b>{html.escape(name)}:</b> " + html.escape(" · ".join(p.title for p in self.topics if p.chapter == name)) + "</p>")
        for p in self.topics:
            if p.chapter != chapter:
                chapter = p.chapter
                out.append(f'<h1 style="page-break-before:always">{html.escape(chapter)}</h1>')
            out.append(re.sub(r"<a [^>]*>(.*?)</a>", r"<b>\1</b>", self.html(p, live=False)))
        return "\n".join(out)


def _close(a, b):
    """İki söz arasında en çok bir harf farkı (eksik, fazla, yanlış ya da yer değiştirmiş) varsa doğru."""
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    x, y = a[i:], b[i:]
    return x[1:] == y or x == y[1:] or x[1:] == y[1:] or (len(x) > 1 and len(y) > 1 and x[0] == y[1] and x[1] == y[0] and x[2:] == y[2:])


def _a(href, text):
    return f'<a href="{href}" style="color:#14566b">{html.escape(text)}</a>'


def inline(text, live=True):
    out, at = [], 0
    for m in LINK.finditer(text):
        out.append(html.escape(text[at:m.start()], quote=False))
        code, menu, button, bold = m.groups()
        if code:
            out.append(f'<code style="background:#eef2f5">{html.escape(code)}</code>')
        elif menu:
            out.append(_a("menu:" + quote(menu), menu) if live else f"<b>{html.escape(menu)}</b>")
        elif button:
            out.append(_a("dugme:" + quote(button), button) if live else f"<b>{html.escape(button)}</b>")
        else:
            out.append(f"<b>{html.escape(bold)}</b>")
        at = m.end()
    out.append(html.escape(text[at:], quote=False))
    return "".join(out)
