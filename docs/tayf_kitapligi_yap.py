"""pafta/tayf.npz dosyasını üretir (geliştirici betiği).

Kaynak: Clark ve ark. 2007, USGS Digital Spectral Library splib06a, U.S. Geological Survey Data Series 231 (ABD kamu malı).
Kullanım: python docs/tayf_kitapligi_yap.py <ds231/ASCII klasörü>
"""
import re
import sys
from pathlib import Path

import numpy as np

GRID = np.arange(350, 2501, 3.0)             # nm
GROUPS = {"M": "mineral", "S": "karışım ve toprak", "C": "kaplama", "V": "bitki", "A": "yapay", "L": "su ve kar"}
TR = dict(p.split("=") for p in """acmite=Akmit actinolite=Aktinolit adularia=Adularya albite=Albit allanite=Allanit almandine=Almandin alunite=Alünit ammoniumillsmec=Amonyumlu_illit-smektit
ammoniumsmectite=Amonyumlu_smektit amojarosite=Amonyumlu_jarosit amphibole=Amfibol analcime=Analsim andalusite=Andaluzit andesine=Andezin andradite=Andradit anhydrite=Anhidrit annite=Annit anorthite=Anortit
anthophyllite=Antofillit antigorite=Antigorit arsenopyrite=Arsenopirit augite=Ojit axinite=Aksinit azurite=Azurit barite=Barit bassanite=Bassanit beryl=Beril biotite=Biyotit bloedite=Blödit bronzite=Bronzit
brookite=Brokit brucite=Brusit buddingtonite=Buddingtonit butlerite=Butlerit bytownite=Bitovnit calcite=Kalsit carbon=Karbon carnallite=Karnalit cassiterite=Kasiterit celestite=Sölestin celsian=Selsiyan
chalcedony=Kalsedon chalcopyrite=Kalkopirit chert=Çört chlorapatite=Klorapatit chlorite=Klorit chromite=Kromit chrysocolla=Krizokol chrysotile=Krizotil cinnabar=Zinober clinochlore=Klinoklor
clinoptilolite=Klinoptilolit clinozoisite=Klinozoisit clintonite=Klintonit colemanite=Kolemanit cookeite=Kukeyit copiapite=Kopiyapit coquimbite=Kokimbit cordierite=Kordiyerit corrensite=Korensit corundum=Korund
covellite=Kovelin cronstedite=Kronstedtit cummingtonite=Kumingtonit cuprite=Kuprit datolite=Datolit diaspore=Diyaspor dickite=Dikit diopside=Diyopsit dipyre=Dipir dolomite=Dolomit dumotierite=Dümortiyerit
elbaite=Elbait endellite=Endellit enstatite=Enstatit epidote=Epidot epsomite=Epsomit eugsterite=Eugsterit fassaite=Fassait ferrihydrite=Ferrihidrit fluorapatite=Florapatit galena=Galen gaylussite=Gaylusit
gibbsite=Gibsit glauconite=Glokonit glaucophane=Glokofan goethite=Götit grossular=Grossular gypsum=Jips halite=Halit halloysite=Halloysit hectorite=Hektorit hedenbergite=Hedenbergit hematite=Hematit
heulandite=Höylandit holmquistite=Holmkistit hornblende=Hornblend howlite=Havlit hydrogrossular=Hidrogrossular hydroxylapatite=Hidroksilapatit hypersthene=Hipersten illite=İllit ilmenite=İlmenit jadeite=Jadeyit
jarosite=Jarosit kainite=Kainit kaolinite=Kaolinit kieserite=Kiserit knebelite=Knebelit labradorite=Labradorit laumontite=Lömontit lazurite=Lazurit lepidochros=Lepidokrosit lepidolite=Lepidolit limonite=Limonit
lizard=Lizardit maghemite=Maghemit magnetite=Manyetit malachite=Malakit margarite=Margarit marialite=Mariyalit mascagnite=Maskagnit meionite=Meyonit microcline=Mikroklin mirabilite=Mirabilit mizzonite=Mizzonit
monazite=Monazit monticellite=Montiselit montmorillonite=Montmorillonit mordenite=Mordenit muscovite=Muskovit nacrite=Nakrit nanohematite=Nanohematit natrolite=Natrolit nepheline=Nefelin nephrite=Nefrit
nickeline=Nikelin niter=Güherçile nontronite=Nontronit oligoclase=Oligoklaz olivine=Olivin opal=Opal orthoclase=Ortoklaz palygorskite=Paligorskit paragonite=Paragonit pectolite=Pektolit perthite=Pertit
phlogopite=Flogopit pigeonite=Pijonit pinnoite=Pinnoit polyhalite=Polihalit portlandite=Portlandit prehnite=Prehnit prochlorite=Proklorit psilomelane=Psilomelan pyrite=Pirit pyrolusite=Piroluzit
pyrophyllite=Pirofillit pyroxene=Piroksen pyrrhotite=Pirotin quartz=Kuvars rectorite=Rektorit rhodochrosite=Rodokrozit rhodonite=Rodonit richterite=Rihterit riebeckite=Ribekit rivadavite=Rivadavit
roscoelite=Roskolit rutile=Rutil sanidine=Sanidin saponite=Saponit sauconite=Sokonit schwertmannite=Şvertmanit scolecite=Skolesit sepiolite=Sepiyolit serpentine=Serpantin siderite=Siderit siderophyllite=Siderofillit
sillimanite=Sillimanit smaragdite=Smaragdit sodiumbicarbonate=Nahkolit spessartine=Spesartin sphalerite=Sfalerit sphene=Titanit spodumene=Spodümen staurolite=Stavrolit stilbite=Stilbit strontianite=Stronsiyanit
sulfur=Kükürt syngenite=Sinjenit talc=Talk thenardite=Tenardit thuringite=Türinjit tincalconite=Tinkalkonit topaz=Topaz tourmaline=Turmalin tremolite=Tremolit trona=Trona ulexite=Üleksit uralite=Uralit
uvarovite=Uvarovit vermiculite=Vermikülit vesuvianite=Vezüvyanit witherite=Viterit wollastonite=Vollastonit zircon=Zirkon zoisite=Zoisit zunyite=Zunit gross=Grossular magnesite=Manyezit erionite=Eriyonit
chabazite=Şabazit mesolite=Mezolit beidellite=Baydellit teepleite=Teepleit zincite=Zinkit limestone=Kireçtaşı basalt=Bazalt aspen=Titrek_kavak aspena=Titrek_kavak blackbrush=Karaçalı bluespruce=Mavi_ladin
cactus=Kaktüs cattail=Saz_(hasırotu) cheatgrass=Püsküllü_çayır conifer=İbreli_karışık douglas=Duglas_göknarı dry=Kuru_uzun_ot engelmann-spruce=Engelmann_ladini espruce-sfir=Ladin-göknar firtree=Göknar flower=Çiçek
golden=Kuru_ot_(altın) grass-fescue-wheatg=Yumak_ve_ayrık_otu grass-fescueneedleg=Yumak_otu grass-smoothbrome=Kılçıksız_brom grass=Ot juniper=Ardıç lawn=Çim leafyspurge=Sütleğen lichen=Liken
lodgepole-pine=Çam_(contorta) maple=Akçaağaç oak=Meşe pinon=Fıstık_çamı rabbitbrush=Tavşan_çalısı rangeland=Mera russianolive=İğde sagebrush=Yavşan saltbrush=Tuz_çalısı sedge=Ayak_otu tumbleweed=Deve_dikeni
walnut=Ceviz wetland=Sulak_alan_bitkisi whitebark-pine=Akkabuk_çamı willow-sedge-mix=Söğüt-ayak_otu willow=Söğüt asphalt=Asfalt black=Siyah_plastik_ya_da_katran board=Tahta brick=Tuğla cardboard=Karton cedar=Sedir_kaplama
cinderblock=Briket concrete=Beton fabric=Kumaş fiberglass=Cam_elyafı insulation=Yalıtım nylon=Naylon paint=Boya paper=Kâğıt particleboard=Sunta pipe=PVC_boru plastic=Plastik plywood=Kontrplak polyester=Polyester
roofing=Çatı_keçesi sheetmetal=Sac tarp=Branda tarpaper=Katranlı_kâğıt tin=Teneke vinyl=Vinil woodbeam=Ahşap_kiriş melting=Eriyen_kar seawater=Deniz_suyu water=Killi_su des=Çöl_cilası""".split())
MIXED = {"S": ("magnesite", "erionite", "chabazite", "mesolite", "beidellite", "teepleite", "zincite", "limestone", "basalt")}        # karışımlardan yalnızca adı tek malzeme olanlar


def read(path):
    lines = path.read_text("latin1").splitlines()
    at = next(i for i, l in enumerate(lines) if l.startswith("-----"))
    rows = np.array([[float(v) for v in l.split()] for l in lines[at + 3:] if len(l.split()) == 3])
    return lines[at + 1].strip(), rows[(rows[:, 1] > 0) & (rows[:, 1] < 2), :2]


def main(home):
    names, groups, titles, data = [], [], [], []
    for g, group in GROUPS.items():
        for f in sorted((Path(home) / g).glob("*.asc")):
            key = re.split(r"[ _.]", f.name)[0]
            if key not in TR or (g in MIXED and key not in MIXED[g]):
                continue
            title, r = read(f)
            w = r[:, 0] * 1000
            order = np.argsort(w, kind="stable")
            w, v = w[order], r[order, 1]
            inside = (w > 450) & (w < 2390)
            if w[0] > 460 or w[-1] < 2390 or np.diff(w[inside]).max() > 60:          # eksik ölçüm
                continue
            names.append(TR[key].replace("_", " "))
            groups.append(group)
            titles.append(re.sub(r"\s+", " ", re.sub(r"\s*W1R1.*", "", title)))
            data.append(np.interp(GRID, w, v))
    out = Path(__file__).parent.parent / "pafta" / "tayf.npz"
    np.savez_compressed(out, dalga=GRID.astype("float32"), ad=np.array(names), grup=np.array(groups), kaynak=np.array(titles), yansima=np.round(np.array(data) * 20000).astype("uint16"))
    print(len(names), "tayf,", len(set(names)), "malzeme,", out.stat().st_size // 1000, "kB", {g: groups.count(g) for g in set(groups)})


if __name__ == "__main__":
    main(sys.argv[1])
