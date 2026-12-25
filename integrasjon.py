"""
Integrasjon – et interaktivt program til matematikk R2, kapittel 4.

Start programmet fra denne mappen med

    manimgl integrasjon.py

Hvert tema forklares steg for steg, og figuren viser det steget handler om. Underveis kan
du dra i de gule punktene og gliderne for å utforske selv.

    → ←            neste / forrige steg    mellomrom    spill av / stopp
    1–9, ↑ ↓       velg tema               r            tilbake til figuren i steget
    esc            avslutt

Vil du utforske andre funksjoner? Legg dem til i listen FUNKSJONER lenger ned.

All tekst tegnes med matplotlib, så du trenger ikke å installere LaTeX.
"""
from __future__ import annotations

import re
import time
from fractions import Fraction
from functools import lru_cache

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from scipy.integrate import trapezoid
from scipy.special import erf

from manimlib import *


# Farger

BAKGRUNN = "#14181F"
FLATE = "#1E2530"
FLATE_AKTIV = "#2F3B4D"
LYS = "#F2F4F7"
DEMPET = "#9AA7B8"
RUTENETT = "#2A3340"
BLAA = "#58C4DD"
GRONN = "#83C167"
ROD = "#FC6255"
GUL = "#FFD84D"
ROSA = "#E58FC0"

# Hvor de ulike delene av vinduet ligger: venstre, bunn, høyre, topp

MENY = (-7.11, -4.0, -4.0, 4.0)
FIGUR = (-3.45, -2.05, 3.05, 2.35)
PANEL = (3.4, -4.0, 7.11, 4.0)


# Tekst og formler

def tall(verdi: float, desimaler: int = 3) -> str:
    """Et tall skrevet på norsk, med desimalkomma og ordentlig minustegn"""
    tekststreng = f"{verdi:.{desimaler}f}"
    if float(tekststreng) == 0:
        tekststreng = tekststreng.lstrip("-")
    return tekststreng.replace(".", ",").replace("-", "−")


def mtall(verdi: float, desimaler: int = 2) -> str:
    """Som tall, men til bruk inne i en formel"""
    return tall(verdi, desimaler).replace(",", "{,}").replace("−", "-")


def grense(verdi: float) -> str:
    """En integrasjonsgrense, uten unødvendige nuller etter kommaet"""
    return mtall(round(verdi, 2), 0 if float(verdi).is_integer() else 2)


@lru_cache(maxsize=4000)
def tekst_til_punkter(streng: str, font: str, fet: bool) -> tuple[np.ndarray, float]:
    """
    Omrissene av en tekst med skriftstørrelse 1 og grunnlinje i y = 0, som de kvadratiske
    bezierkurvene manim bruker, sammen med hvor bred teksten er.
    """
    if not streng:
        return np.zeros((0, 3)), 0.0
    # Matplotlib setter integraltegnet helt inntil det som følger, og brøker i lite format
    streng = re.sub(r"\\int(?!_)", r"\\int\\,", streng).replace(r"\frac", r"\dfrac")
    egenskaper = FontProperties(
        family=font, weight="bold" if fet else "normal", math_fontfamily="cm",
    )
    sti = TextPath((0, 0), streng, size=100, prop=egenskaper)
    punkter: list[np.ndarray] = []
    start = np.zeros(2)

    def linje_til(p):
        if np.abs(p - punkter[-1]).max() > 1e-6:
            punkter.extend([(punkter[-1] + p) / 2, p])

    for data, kode in sti.iter_segments(simplify=False):
        p = data.reshape(-1, 2) / 100
        if kode == MplPath.MOVETO:
            if punkter:
                # Et håndtak rett oppå forrige punkt er slik manim skiller delkurver
                punkter.append(punkter[-1])
            start = p[0]
            punkter.append(start)
        elif kode == MplPath.LINETO:
            linje_til(p[0])
        elif kode == MplPath.CURVE3:
            punkter.extend([p[0], p[1]])
        elif kode == MplPath.CURVE4:
            h1 = (3 * p[0] + punkter[-1]) / 4
            h2 = (3 * p[1] + p[2]) / 4
            punkter.extend([h1, (h1 + h2) / 2, h2, p[2]])
        elif kode == MplPath.CLOSEPOLY:
            linje_til(start)
    if not punkter:
        return np.zeros((0, 3)), 0.0
    xy = np.array(punkter)
    return np.hstack([xy, np.zeros((len(xy), 1))]), float(xy[:, 0].max())


def tekst(
    streng: str,
    punkt: tuple[float, float] = (0, 0),
    storrelse: float = 0.21,
    farge: str = LYS,
    anker: float = 0,
    fet: bool = False,
    font: str = "DejaVu Sans",
) -> VMobject:
    """
    Tekst med grunnlinjen i punkt. Det som står mellom dollartegn settes som matematikk.
    anker sier hvor i teksten punktet er: 0 er venstre ende, 0.5 midten og 1 høyre ende.
    """
    x, y = map(float, punkt[:2])
    return lagret_tekst(streng, x, y, storrelse, farge, anker, fet, font)


# Det meste av teksten er den samme fra bilde til bilde. Ingen endrer på et mobject etter at
# det er laget her, så de kan brukes om igjen, og det er det som holder programmet raskt.

@lru_cache(maxsize=2000)
def lagret_tekst(streng, x, y, storrelse, farge, anker, fet, font) -> VMobject:
    punkter, bredde = tekst_til_punkter(streng, font, fet)
    mob = VMobject(stroke_width=0, fill_color=farge, fill_opacity=1)
    if len(punkter):
        forskyvning = np.array([x - anker * bredde * storrelse, y, 0])
        mob.set_points(punkter * storrelse + forskyvning)
    return mob


def tekstbredde(streng: str, storrelse: float) -> float:
    return tekst_til_punkter(streng, "DejaVu Sans", False)[1] * storrelse


@lru_cache(maxsize=200)
def del_i_linjer(streng: str, bredde: float, storrelse: float) -> tuple[str, ...]:
    """Bryter en tekst over flere linjer, men aldri midt i en formel"""
    linjer = [""]
    for ord_ in re.findall(r"(?:\$[^$]*\$|[^\s$])+", streng):
        forsok = f"{linjer[-1]} {ord_}".strip()
        if linjer[-1] and tekstbredde(forsok, storrelse) > bredde:
            linjer.append(ord_)
        else:
            linjer[-1] = forsok
    return tuple(linjer)


# Figurer

def flate(punkter, farge: str, dekning: float = 0.5, kant: float = 0) -> VMobject:
    mob = VMobject(
        fill_color=farge, fill_opacity=dekning,
        stroke_color=farge, stroke_width=kant,
    )
    return mob.set_points_as_corners([*punkter, punkter[0]])


@lru_cache(maxsize=2000)
def rektangel(v, b, h, t, farge, dekning=1.0, kant=0.0) -> VMobject:
    return flate([(v, b, 0), (h, b, 0), (h, t, 0), (v, t, 0)], farge, dekning, kant)


def rektangler(akser: Axes, bokser, farge: str, dekning: float) -> VMobject:
    """Mange rektangler fra x-aksen og opp eller ned til en høyde, samlet i ett mobject"""
    mob = VMobject(
        fill_color=farge, fill_opacity=dekning, stroke_color=farge, stroke_width=1.5,
    )
    for x0, x1, y in bokser:
        hjorner = akser.c2p(np.array([x0, x0, x1, x1, x0]), np.array([0, y, y, 0, 0]))
        mob.add_subpath(np.array([
            hjorner[0], *(p for a, b in zip(hjorner, hjorner[1:]) for p in ((a + b) / 2, b)),
        ]))
    return mob


def strek(p, q, farge=DEMPET, bredde=2.0, stiplet=False) -> VMobject:
    if stiplet and get_norm(np.subtract(p, q)) > 0.1:
        return DashedLine(p, q, stroke_color=farge, stroke_width=bredde, dash_length=0.08)
    return Line(p, q, stroke_color=farge, stroke_width=bredde)


def kurve(akser: Axes, f, a: float, b: float, farge=BLAA, bredde=4.0, n=160) -> VGroup:
    """Grafen til f på [a, b], uten det som faller utenfor aksene"""
    y_min, y_maks = akser.y_range[:2]
    xs = np.linspace(a, b, n)
    with np.errstate(all="ignore"):
        ys = np.asarray(f(xs), dtype=float) * np.ones(n)
    synlig = np.isfinite(ys) & (ys >= y_min) & (ys <= y_maks)
    deler = VGroup()
    grenser = np.flatnonzero(np.diff(synlig.astype(int))) + 1
    for indekser in np.split(np.arange(n), grenser):
        if synlig[indekser[0]] and len(indekser) > 1:
            del_ = VMobject(stroke_color=farge, stroke_width=bredde, fill_opacity=0)
            del_.set_points_as_corners(akser.c2p(xs[indekser], ys[indekser]))
            deler.add(del_)
    return deler


def omraade(akser: Axes, nedre, ovre, a, b, farge, dekning=0.5, n=160) -> VMobject:
    """Området mellom to grafer, der den øverste ligger over den nederste"""
    xs = np.linspace(a, b, n)
    bunn = np.asarray(nedre(xs)) * np.ones(n)
    topp = np.maximum(np.asarray(ovre(xs)) * np.ones(n), bunn)
    return flate([*akser.c2p(xs, topp), *akser.c2p(xs, bunn)[::-1]], farge, dekning)


def null(x):
    return 0 * x


# Funksjonene du kan velge mellom i flere av temaene. Hver av dem trenger
#   navn       slik den skrives i en formel
#   f          selve funksjonen, skrevet med np.sin, np.exp og så videre
#   F          en antiderivert, som brukes til å regne ut den eksakte verdien
#   y          minste og største verdi på y-aksen
# x-aksen går alltid fra -1 til 6.

FUNKSJONER = [
    dict(
        navn=r"\frac{1}{4}x^2+1", y=(-1, 10),
        f=lambda x: x**2 / 4 + 1,
        F=lambda x: x**3 / 12 + x,
    ),
    dict(
        navn=r"\sin x+2", y=(-1, 4),
        f=lambda x: np.sin(x) + 2,
        F=lambda x: 2 * x - np.cos(x),
    ),
    dict(
        navn=r"\frac{1}{4}x(x-2)(x-5)", y=(-5, 6),
        f=lambda x: x * (x - 2) * (x - 5) / 4,
        F=lambda x: (x**4 / 4 - 7 * x**3 / 3 + 5 * x**2) / 4,
    ),
    dict(
        navn=r"3e^{-x^2/4}", y=(-1, 4),
        f=lambda x: 3 * np.exp(-x**2 / 4),
        F=lambda x: 3 * np.sqrt(PI) * erf(x / 2),
    ),
]


def integrand(navn: str) -> str:
    """Et uttrykk med flere ledd trenger parentes når det står foran dx"""
    return rf"\left({navn}\right)" if "+" in navn else navn


def trappesum(f, a: float, b: float, n: int, metode: str) -> float:
    dx = (b - a) / n
    x = a + dx * np.arange(n + 1)
    if metode == "trapes":
        return float(dx * np.sum(f(x[:-1]) + f(x[1:])) / 2)
    return float(dx * np.sum(f(x[:-1] + VENSTREFORSKYVNING[metode] * dx)))


# Hvor i hvert delintervall høyden på rektangelet leses av
VENSTREFORSKYVNING = {"venstre": 0.0, "midt": 0.5, "høyre": 1.0}


# Temaene. Hvert tema tegner seg selv på nytt hver gang noe endrer seg: tegn legger figuren
# til i programmet og returnerer tallene som skal stå i panelet til høyre.

class Tema:
    tittel = ""
    start: dict = {}
    # (nøkkel, tekst, minste, største, steg)
    glidere: list[tuple] = []
    # Hva som skjer når man trykker spill av: (nøkkel, fra, til, sekunder)
    avspilling: tuple | None = None
    # Forklaringen, ett steg om gangen: (overskrift, avsnitt, hva figuren skal vise)
    # Avsnitt som begynner med KODE settes som programkode
    steg: list[tuple[str, list[str], dict]] = []

    def tegn(self, p: Integrasjon, s: dict) -> list[tuple[str, str, str]]:
        raise NotImplementedError


class MedFunksjon(Tema):
    """Et tema der man velger mellom FUNKSJONER og drar i grensene a og b"""

    def funksjon(self, p: Integrasjon, s: dict) -> dict:
        valg = FUNKSJONER[s["funk"] % len(FUNKSJONER)]

        def bytt():
            s["funk"] = (s["funk"] + 1) % len(FUNKSJONER)

        p.knapp("Bytt funksjon", bytt)
        return valg

    def akser_og_graf(self, p: Integrasjon, valg: dict) -> Axes:
        akser = p.akser((-1, 6), valg["y"], FIGUR)
        p.tegn(kurve(akser, valg["f"], -1, 6))
        return akser

    def grenser(self, p: Integrasjon, akser: Axes, s: dict, mellomrom=0.25) -> None:
        p.punkt_paa_x_aksen(akser, s, "a", -1, s["b"] - mellomrom)
        p.punkt_paa_x_aksen(akser, s, "b", s["a"] + mellomrom, 6)


class Trappesum(MedFunksjon):
    tittel = "Trappesum"
    start = dict(funk=0, a=0.0, b=4.0, n=6, metode="venstre")
    glidere = [("n", "Antall trapper n", 1, 80, 1)]
    avspilling = ("n", 1, 80, 9)
    steg = [
        ("Et areal vi ikke har formel for", [
            r"Vi vil finne arealet under grafen fra $a$ til $b$. Kanten er krum, så vi kan "
            r"ikke bruke formelen for et rektangel direkte.",
            "Men vi kan dekke området med rektangler, og dem kan vi regne på.",
        ], dict(n=1, metode="venstre")),
        ("Del opp i trapper", [
            r"Vi deler $[a,\,b]$ i $n$ like brede deler: $\Delta x=\frac{b-a}{n}$",
            r"Her er $n=4$, så $\Delta x=\frac{4-0}{4}=1$.",
            r"Hvert rektangel er $\Delta x$ bredt. Høyden leser vi av på grafen, her i "
            r"venstre kant av hver del.",
        ], dict(a=0.0, b=4.0, n=4, metode="venstre")),
        ("Legg sammen", [
            r"Ett rektangel har arealet $f(x_i)\cdot\Delta x$. Summen av alle kalles en "
            r"trappesum:",
            r"$S_n=\sum_{i=1}^{n} f(x_i)\cdot\Delta x$",
            "Når grafen stiger, blir venstre trappesum for liten. Hullene "
            "mellom trappene og grafen mangler.",
        ], dict(n=6, metode="venstre")),
        ("Høyre side gir for mye", [
            "Leser vi av høyden i høyre kant, stikker rektanglene over grafen i stedet.",
            "Det riktige arealet er altså klemt mellom de to summene når grafen stiger "
            "hele veien.",
        ], dict(n=6, metode="høyre")),
        ("Tynnere og tynnere", [
            "Med mange trapper blir hullene bittesmå, og avviket går mot null.",
            r"Grenseverdien kaller vi det bestemte integralet:",
            r"$\int_a^b f(x)\,\mathrm{d}x=\lim_{n\to\infty} S_n$",
            r"Tegnet $\int$ er en strukket S for sum, og $\mathrm{d}x$ er bredden "
            r"$\Delta x$ når den er blitt uendelig liten.",
        ], dict(n=80, metode="venstre")),
    ]

    def tegn(self, p, s):
        for metode in VENSTREFORSKYVNING:
            p.knapp(
                metode.capitalize(), lambda m=metode: s.update(metode=m),
                aktiv=s["metode"] == metode,
            )
        valg = self.funksjon(p, s)
        f, a, b, n = valg["f"], s["a"], s["b"], int(s["n"])
        akser = p.akser((-1, 6), valg["y"], FIGUR)
        dx = (b - a) / n
        x = a + dx * np.arange(n)
        bokser = list(zip(x, x + dx, f(x + VENSTREFORSKYVNING[s["metode"]] * dx)))
        p.tegn(rektangler(akser, [b for b in bokser if b[2] > 0], BLAA, 0.45))
        p.tegn(rektangler(akser, [b for b in bokser if b[2] < 0], ROD, 0.45))
        p.tegn(kurve(akser, f, -1, 6, farge=LYS))
        self.grenser(p, akser, s)

        summen = trappesum(f, a, b, n, s["metode"])
        eksakt = valg["F"](b) - valg["F"](a)
        p.formel(
            rf"$f(x)={valg['navn']}\qquad\sum_{{i=1}}^{{{n}}}f(x_i)\cdot\Delta x"
            rf"\approx {mtall(summen, 3)}$"
        )
        return [
            ("Δx", tall(dx), LYS),
            ("Trappesum", tall(summen), BLAA),
            ("Integralet", tall(eksakt), GUL),
            ("Avvik", tall(summen - eksakt), ROD),
        ]


class NumeriskIntegrasjon(MedFunksjon):
    tittel = "Numerisk integrasjon"
    start = dict(funk=3, a=0.0, b=4.0, n=3, metode="trapes")
    glidere = [("n", "Antall deler n", 1, 40, 1)]
    avspilling = ("n", 1, 40, 9)
    steg = [
        ("Når vi må regne tilnærmet", [
            r"Noen funksjoner har ingen antiderivert vi kan skrive opp med vanlige "
            r"funksjoner. $e^{-x^2/4}$ er en av dem.",
            "Arealet finnes likevel. Da lar vi en datamaskin legge sammen mange små biter.",
        ], dict(funk=3, a=0.0, b=4.0, n=4, metode="venstre")),
        ("Midtpunkt", [
            "Leser vi av høyden midt i hver del, blir det litt for mye på den ene siden og "
            "litt for lite på den andre.",
            "De to feilene opphever nesten hverandre. Se hvor mye mindre avviket er enn "
            "for venstre side.",
        ], dict(n=4, metode="midt")),
        ("Trapesmetoden", [
            "Vi kan også trekke rette linjer mellom punktene på grafen. Da blir hver bit "
            "et trapes.",
            r"Arealet er gjennomsnittet av de to høydene ganger bredden:",
            r"$\frac{f(x_i)+f(x_{i+1})}{2}\cdot\Delta x$",
        ], dict(n=3, metode="trapes")),
        ("Dobbelt så mange deler", [
            r"Her er $f(x)=\frac{1}{4}x^2+1$ med $n=4$ og trapesmetoden.",
            "Grafen krummer oppover, så linjene ligger over den, og svaret blir litt for "
            "stort.",
            r"Dra $n$ til 8: Avviket blir omtrent en firedel. For venstre side blir det "
            "bare omtrent halvert.",
        ], dict(funk=0, a=0.0, b=4.0, n=4, metode="trapes")),
        ("Slik gjør datamaskinen det", [
            "De to ytterste høydene hører til ett trapes hver, og teller derfor halvt. "
            "Alle de andre teller helt.",
            "KODE def trapes(f, a, b, n):",
            "KODE     dx = (b - a) / n",
            "KODE     s = (f(a) + f(b)) / 2",
            "KODE     for i in range(1, n):",
            "KODE         s += f(a + i * dx)",
            "KODE     return s * dx",
        ], dict(funk=3, n=12, metode="trapes")),
    ]

    def tegn(self, p, s):
        for metode in ("venstre", "midt", "trapes"):
            p.knapp(
                metode.capitalize(), lambda m=metode: s.update(metode=m),
                aktiv=s["metode"] == metode,
            )
        valg = self.funksjon(p, s)
        f, a, b, n = valg["f"], s["a"], s["b"], int(s["n"])
        akser = p.akser((-1, 6), valg["y"], FIGUR)
        xs = np.linspace(a, b, n + 1)
        for x0, x1 in zip(xs, xs[1:]):
            if s["metode"] == "trapes":
                y0, y1 = f(x0), f(x1)
            else:
                y0 = y1 = f(x0 + VENSTREFORSKYVNING[s["metode"]] * (x1 - x0))
            # Bytter linjen fortegn, må den deles der den krysser x-aksen
            if y0 * y1 < 0:
                xm = x0 + (x1 - x0) * y0 / (y0 - y1)
                biter = [[(x0, 0), (x0, y0), (xm, 0)], [(xm, 0), (x1, y1), (x1, 0)]]
            else:
                biter = [[(x0, 0), (x0, y0), (x1, y1), (x1, 0)]]
            for bit in biter:
                farge = GRONN if sum(y for _, y in bit) >= 0 else ROD
                p.tegn(flate([akser.c2p(*xy) for xy in bit], farge, 0.45, kant=1.5))
        p.tegn(kurve(akser, f, -1, 6, farge=LYS))
        if s["metode"] == "trapes" and n <= 20:
            for x in xs:
                p.tegn(Dot(akser.c2p(x, f(x)), radius=0.05, fill_color=GRONN))
        self.grenser(p, akser, s)

        eksakt = valg["F"](b) - valg["F"](a)
        summer = {
            m: trappesum(f, a, b, n, m) for m in ("venstre", "midt", "trapes")
        }
        p.formel(
            rf"$\int_{{{grense(a)}}}^{{{grense(b)}}}{integrand(valg['navn'])}\,\mathrm{{d}}x"
            rf"\approx {mtall(summer[s['metode']], 4)}$"
        )
        return [
            ("Integralet", tall(eksakt, 5), GUL),
            *(
                (f"Avvik {m}", tall(sum_ - eksakt, 5), GRONN if m == s["metode"] else DEMPET)
                for m, sum_ in summer.items()
            ),
        ]


OVRE_FIGUR = (-3.45, 0.4, 3.05, 2.35)
NEDRE_FIGUR = (-3.45, -2.05, 3.05, -0.1)


class Fundamentalteoremet(MedFunksjon):
    tittel = "Analysens fundamentalteorem"
    kort = "Fundamentalteoremet"
    start = dict(funk=2, a=0.0, x=3.0)
    avspilling = ("x", -1, 6, 8)
    steg = [
        ("Arealet blir en funksjon", [
            r"La venstre grense $a$ stå stille, og la høyre grense $x$ flytte seg.",
            r"Arealet så langt kaller vi $G(x)$. Den nederste grafen viser hvor stort det er "
            r"for hver $x$.",
        ], dict(funk=2, a=0.0, x=1.0)),
        ("Hvor fort vokser arealet?", [
            r"Flytter vi $x$ et lite stykke $\Delta x$, får vi en ny tynn stripe. Den er "
            r"omtrent $f(x)$ høy og $\Delta x$ bred.",
            r"$\Delta G\approx f(x)\cdot\Delta x$",
            r"Deler vi på $\Delta x$, får vi $\frac{\Delta G}{\Delta x}\approx f(x)$. "
            r"I grensen blir det:",
            r"$G^{\prime}(x)=f(x)$",
        ], dict(funk=2, a=0.0, x=1.5)),
        ("Se på toppunktet", [
            r"I $x=2$ er $f(x)=0$. Da kommer det ikke til noe areal, så tangenten til $G$ er "
            r"vannrett.",
            r"Så lenge $f$ er positiv, stiger $G$. Når $f$ blir negativ, synker $G$.",
        ], dict(funk=2, a=0.0, x=2.0)),
        ("Startpunktet betyr lite", [
            r"Flytter vi $a$, får $G$ akkurat samme form. Den blir bare løftet eller senket.",
            r"Stigningen er den samme, og derfor er $G^{\prime}=f$ uansett hvor vi starter.",
        ], dict(funk=2, a=1.0, x=4.0)),
        ("Derfor virker metoden", [
            r"Finner vi en $F$ med $F^{\prime}=f$, har den samme form som $G$. Arealet er da "
            r"hvor mye $F$ har endret seg:",
            r"$\int_a^b f(x)\,\mathrm{d}x=F(b)-F(a)$",
            "Vi slipper altså å legge sammen uendelig mange striper. Vi kan derivere "
            "baklengs i stedet.",
        ], dict(funk=2, a=0.0, x=5.0)),
    ]

    def tegn(self, p, s):
        valg = self.funksjon(p, s)
        f, a, x = valg["f"], s["a"], s["x"]

        def G(t):
            return valg["F"](t) - valg["F"](a)

        ovre = p.akser((-1, 6), valg["y"], OVRE_FIGUR)
        verdier = G(np.linspace(-1, 6, 100))
        y_min = min(-1, int(np.floor(verdier.min())))
        y_maks = max(1, int(np.ceil(verdier.max())))
        nedre = p.akser((-1, 6), (y_min, y_maks), NEDRE_FIGUR)

        v, h = min(a, x), max(a, x)
        if h - v > 0.01:
            # Går vi mot venstre, bytter arealet fortegn
            pluss, minus = (BLAA, ROD) if x > a else (ROD, BLAA)
            p.tegn(omraade(ovre, null, f, v, h, pluss))
            p.tegn(omraade(ovre, f, null, v, h, minus))
        p.tegn(kurve(ovre, f, -1, 6, farge=LYS))
        p.tegn(kurve(nedre, G, -1, 6, farge="#4A586B"))
        if h - v > 0.01:
            p.tegn(kurve(nedre, G, v, h, farge=GRONN))

        stigning = f(x)
        retning = nedre.c2p(1, stigning) - nedre.c2p(0, 0)
        retning = 0.8 * retning / get_norm(retning)
        punkt = nedre.c2p(x, G(x))
        p.tegn(strek(ovre.c2p(x, f(x)), punkt, DEMPET, 1.5, stiplet=True))
        p.tegn(strek(punkt - retning, punkt + retning, ROSA, 4))
        p.tegn(Dot(punkt, radius=0.07, fill_color=ROSA))
        p.tegn(Dot(ovre.c2p(x, f(x)), radius=0.07, fill_color=ROSA))
        p.tegn(tekst("$f$", (FIGUR[2] + 0.08, 2.15), 0.26, LYS))
        p.tegn(tekst("$G$", (FIGUR[2] + 0.08, -0.3), 0.26, GRONN))
        p.punkt_paa_x_aksen(ovre, s, "a", -1, 6)
        p.punkt_paa_x_aksen(ovre, s, "x", -1, 6)
        p.formel(
            rf"$f(x)={valg['navn']}\qquad G(x)=\int_{{{grense(a)}}}^x f(t)\,\mathrm{{d}}t$"
        )
        return [
            ("x", tall(x, 2), LYS),
            ("Areal så langt, G(x)", tall(G(x)), GRONN),
            ("Høyden f(x)", tall(f(x)), ROSA),
            ("Stigningen G'(x)", tall(stigning), ROSA),
        ]


class UbestemtIntegral(Tema):
    tittel = "Ubestemt integral"
    start = dict(C=1.0, x=1.0)
    glidere = [("C", "Konstanten C", -3, 3, 0.1)]
    avspilling = ("C", -3, 3, 6)
    steg = [
        ("Derivere baklengs", [
            r"Vi kjenner $f$ og leter etter en $F$ som har $f$ som derivert.",
            r"Høyden på $f$ øverst forteller hvor bratt $F$ skal være nederst. $F$ kalles en "
            r"antiderivert til $f$.",
        ], dict(C=0.0, x=2.0)),
        ("Regelen for potenser", [
            "Når vi deriverer, ganger vi med eksponenten og trekker fra 1. Baklengs legger vi "
            "til 1 og deler på den nye eksponenten:",
            r"$\int x^n\,\mathrm{d}x=\frac{x^{n+1}}{n+1}+C,\;\; n\neq -1$",
            r"Her: $\frac{1}{2}x^2$ blir $\frac{1}{2}\cdot\frac{x^3}{3}=\frac{1}{6}x^3$, og "
            r"$-1$ blir $-x$.",
        ], dict(C=0.0, x=1.0)),
        ("Hvorfor + C?", [
            r"En konstant forsvinner når vi deriverer. $F(x)+2$ har derfor samme "
            r"derivert som $F(x)$.",
            "Grafen er bare flyttet opp. For samme x er alle tangentene parallelle.",
        ], dict(C=2.0, x=1.0)),
        ("En hel familie av svar", [
            r"Det ubestemte integralet er alle disse kurvene på en gang. Det skriver vi som "
            r"$F(x)+C$.",
            r"Vet vi ett punkt på kurven, er $C$ bestemt. Skal den gå gjennom $(0,\,-1)$, må "
            r"$C=-1$.",
        ], dict(C=-1.0, x=0.0)),
    ]

    def tegn(self, p, s):
        def f(x):
            return x**2 / 2 - 1

        def F(x):
            return x**3 / 6 - x

        C, x = s["C"], s["x"]
        ovre = p.akser((-3, 3), (-2, 4), OVRE_FIGUR)
        nedre = p.akser((-3, 3), (-5, 5), NEDRE_FIGUR)
        p.tegn(kurve(ovre, f, -3, 3, farge=LYS))
        retning = nedre.c2p(1, f(x)) - nedre.c2p(0, 0)
        retning = retning / get_norm(retning)
        for c in range(-3, 4):
            p.tegn(kurve(nedre, lambda t: F(t) + c, -3, 3, farge="#3F5A50", bredde=2, n=60))
            midt = nedre.c2p(x, F(x) + c)
            p.tegn(strek(midt - 0.25 * retning, midt + 0.25 * retning, "#8A5F78", 2))
        p.tegn(kurve(nedre, lambda t: F(t) + C, -3, 3, farge=GRONN))
        midt = nedre.c2p(x, F(x) + C)
        p.tegn(strek(ovre.c2p(x, f(x)), midt, DEMPET, 1.5, stiplet=True))
        p.tegn(strek(midt - 0.7 * retning, midt + 0.7 * retning, ROSA, 4))
        p.tegn(Dot(midt, radius=0.07, fill_color=ROSA))
        p.tegn(Dot(ovre.c2p(x, f(x)), radius=0.07, fill_color=ROSA))
        p.tegn(tekst("$f$", (FIGUR[2] + 0.08, 2.15), 0.26, LYS))
        p.tegn(tekst("$F$", (FIGUR[2] + 0.08, -0.3), 0.26, GRONN))
        p.punkt_paa_x_aksen(ovre, s, "x", -3, 3)
        p.formel(
            r"$\int\left(\frac{1}{2}x^2-1\right)\mathrm{d}x"
            rf"=\frac{{1}}{{6}}x^3-x+C,\quad C={mtall(C, 1)}$"
        )
        return [
            ("x", tall(x, 2), LYS),
            ("F(x)", tall(F(x) + C), GRONN),
            ("Stigningen F'(x)", tall(f(x)), ROSA),
            ("f(x)", tall(f(x)), ROSA),
        ]


class Arealberegninger(MedFunksjon):
    tittel = "Arealberegninger"
    start = dict(funk=2, a=0.0, b=5.0)
    avspilling = ("b", 0.25, 6, 7)
    steg = [
        ("Over x-aksen", [
            r"Når $f(x)\geq 0$, er integralet lik arealet under grafen.",
            r"Her går grensene fra 0 til 2, og alt er blått.",
        ], dict(funk=2, a=0.0, b=2.0)),
        ("Under x-aksen", [
            r"Mellom 2 og 5 er $f(x)$ negativ. Da blir også $f(x)\cdot\Delta x$ negativ for "
            r"hver stripe.",
            "Integralet blir et negativt tall, men et areal kan ikke være negativt. Derfor "
            "snur vi fortegnet når vi vil ha arealet.",
        ], dict(funk=2, a=2.0, b=5.0)),
        ("Litt av hvert", [
            "Går vi over et nullpunkt, trekker integralet det røde fra det blå:",
            "integralet = blått − rødt",
            "arealet = blått + rødt",
            r"Skal vi ha arealet, deler vi opp i nullpunktet, her $x=2$, og regner ut hver "
            r"del for seg.",
        ], dict(funk=2, a=0.0, b=5.0)),
        ("Null betyr ikke tomt", [
            r"Med $b\approx 3{,}33$ er det like mye blått som rødt. Integralet er omtrent 0, "
            r"men arealet er det ikke.",
            r"Med absoluttverdi teller alt positivt:",
            r"Areal $=\int_a^b |f(x)|\,\mathrm{d}x$",
        ], dict(funk=2, a=0.0, b=10 / 3)),
    ]

    def tegn(self, p, s):
        valg = self.funksjon(p, s)
        f, a, b = valg["f"], s["a"], s["b"]
        akser = p.akser((-1, 6), valg["y"], FIGUR)
        p.tegn(omraade(akser, null, f, a, b, BLAA))
        p.tegn(omraade(akser, f, null, a, b, ROD))
        p.tegn(kurve(akser, f, -1, 6, farge=LYS))
        self.grenser(p, akser, s)

        integral = valg["F"](b) - valg["F"](a)
        x = np.linspace(a, b, 4001)
        over = float(trapezoid(np.maximum(f(x), 0), x))
        under = over - integral
        p.formel(
            rf"$\int_{{{grense(a)}}}^{{{grense(b)}}}{integrand(valg['navn'])}\,\mathrm{{d}}x"
            rf"={mtall(integral, 3)}$"
        )
        return [
            ("Over x-aksen", tall(over), BLAA),
            ("Under x-aksen", tall(under), ROD),
            ("Integralet", tall(integral), GUL),
            ("Arealet", tall(over + under), GRONN),
        ]


class ArealMellomGrafer(Tema):
    tittel = "Areal mellom grafer"
    start = dict(eks=0, a=0.0, b=3.0)
    avspilling = ("b", 0.25, 6, 7)
    steg = [
        ("Striper mellom to grafer", [
            r"Tenk på området som mange tynne, loddrette striper.",
            r"Hver stripe går fra $g$ opp til $f$, så høyden er $f(x)-g(x)$. Det er øverst "
            r"minus nederst.",
        ], dict(eks=0, a=1.0, b=2.0)),
        ("Legg sammen stripene", [
            r"Summen av alle stripene blir et integral:",
            r"$\int_a^b\left(f(x)-g(x)\right)\,\mathrm{d}x$",
            "Det spiller ingen rolle om grafene ligger over eller under x-aksen. Bare "
            "avstanden mellom dem teller.",
        ], dict(eks=0, a=0.5, b=2.5)),
        ("Finn grensene", [
            r"Et avgrenset område begynner og slutter der grafene møtes, altså der "
            r"$f(x)=g(x)$.",
            r"$4x-x^2=x$",
            r"$x(3-x)=0$",
            r"Det gir $x=0$ og $x=3$.",
        ], dict(eks=0, a=0.0, b=3.0)),
        ("Regn ut", [
            r"$\int_0^3(3x-x^2)\,\mathrm{d}x$",
            r"$=\left[\frac{3}{2}x^2-\frac{1}{3}x^3\right]_0^3$",
            r"$=\frac{27}{2}-9=\frac{9}{2}$",
        ], dict(eks=0, a=0.0, b=3.0)),
        ("Når grafene bytter plass", [
            r"Etter skjæringspunktet ligger $g$ øverst, og $f(x)-g(x)$ blir negativ. Det er "
            r"det røde området.",
            "Da må vi dele opp i skjæringspunktet og bytte rekkefølge i den siste delen.",
        ], dict(eks=0, a=0.0, b=4.0)),
    ]

    eksempler = [
        dict(
            f=lambda x: 4 * x - x**2, g=lambda x: x, fn="4x-x^2", gn="x",
            D=lambda x: 1.5 * x**2 - x**3 / 3, y=(-5, 7), skjaering=(0, 3),
        ),
        dict(
            f=np.sin, g=np.cos, fn=r"\sin x", gn=r"\cos x",
            D=lambda x: -np.cos(x) - np.sin(x), y=(-2, 2),
            skjaering=(PI / 4, 5 * PI / 4),
        ),
    ]

    def tegn(self, p, s):
        e = self.eksempler[s["eks"]]
        f, g, a, b = e["f"], e["g"], s["a"], s["b"]

        def bytt():
            s["eks"] = 1 - s["eks"]
            s["a"], s["b"] = map(float, self.eksempler[s["eks"]]["skjaering"])

        p.knapp("Bytt funksjoner", bytt)
        akser = p.akser((-1, 6), e["y"], FIGUR)
        p.tegn(omraade(akser, g, f, a, b, BLAA))
        p.tegn(omraade(akser, f, g, a, b, ROD))
        p.tegn(kurve(akser, f, -1, 6, farge=LYS))
        p.tegn(kurve(akser, g, -1, 6, farge=GUL))
        for x in e["skjaering"]:
            p.tegn(Dot(akser.c2p(x, f(x)), radius=0.07, fill_color=LYS))
        for x, farge in ((a, GUL), (b, GUL)):
            p.tegn(strek(akser.c2p(x, f(x)), akser.c2p(x, g(x)), farge, 2))
        p.punkt_paa_x_aksen(akser, s, "a", -1, b - 0.25, e["skjaering"])
        p.punkt_paa_x_aksen(akser, s, "b", a + 0.25, 6, e["skjaering"])

        integral = e["D"](b) - e["D"](a)
        x = np.linspace(a, b, 4001)
        areal = float(trapezoid(np.abs(f(x) - g(x)), x))
        p.formel(
            rf"$\int_{{{grense(a)}}}^{{{grense(b)}}}\left({e['fn']}-{e['gn']}\right)"
            rf"\mathrm{{d}}x={mtall(integral, 3)}$"
        )
        return [
            ("f øverst (hvit)", tall((areal + integral) / 2), BLAA),
            ("g øverst (gul)", tall((areal - integral) / 2), ROD),
            ("Integralet av f − g", tall(integral), GUL),
            ("Arealet", tall(areal), GRONN),
        ]


class DelvisIntegrasjon(Tema):
    tittel = "Delvis integrasjon"
    start = dict(eks=0, t=0.75)
    avspilling = ("t", 0.05, 1, 5)
    steg = [
        ("Produktregelen baklengs", [
            r"Produktregelen sier at $(u\cdot v)^{\prime}=u^{\prime}v+u\,v^{\prime}$.",
            r"Integrerer vi begge sider og flytter ett ledd over, får vi:",
            r"$\int u\,v^{\prime}\,\mathrm{d}x=u\,v-\int u^{\prime}\,v\,\mathrm{d}x$",
            "Vi bytter altså et vanskelig integral mot et som forhåpentlig er lettere.",
        ], dict(eks=0, t=0.5)),
        ("Formelen som et bilde", [
            r"Kurven er punktene $(u,\,v)$ når $x$ øker. Rektangelet ut til punktet har "
            r"areal $u\cdot v$.",
            r"Kurven deler rektangelet i to. Det grønne er $\int u\,v^{\prime}\,\mathrm{d}x$, "
            r"og det blå er $\int u^{\prime}\,v\,\mathrm{d}x$.",
            "Derfor er grønt = hele rektangelet − blått.",
        ], dict(eks=0, t=0.9)),
        ("Et eksempel", [
            r"Vi vil finne $\int x\,e^x\,\mathrm{d}x$. Vi velger",
            r"$u=x$ og $v^{\prime}=e^x$, som gir",
            r"$u^{\prime}=1$ og $v=e^x$.",
            r"$\int x\,e^x\,\mathrm{d}x=x\,e^x-\int 1\cdot e^x\,\mathrm{d}x$",
            r"$=x\,e^x-e^x+C$",
        ], dict(eks=0, t=0.75)),
        ("Hva skal være u?", [
            r"Velg $u$ slik at den blir enklere når du deriverer den.",
            r"I $\int x\cos x\,\mathrm{d}x$ velger vi $u=x$, for da er $u^{\prime}=1$ og "
            r"$x$ er borte.",
            r"Hadde vi valgt $u=\cos x$, ville vi fått $x^2$ i det nye integralet, og det er "
            r"verre.",
        ], dict(eks=1, t=0.8)),
        ("Et lurt triks", [
            r"$\ln x$ ser ikke ut som et produkt, men vi kan skrive $\ln x\cdot 1$.",
            r"Med $u=\ln x$ og $v^{\prime}=1$ blir $u^{\prime}=\frac{1}{x}$ og $v=x$:",
            r"$\int\ln x\,\mathrm{d}x=x\ln x-\int\frac{1}{x}\cdot x\,\mathrm{d}x$",
            r"$=x\ln x-x+C$",
        ], dict(eks=2, t=0.8)),
    ]

    # x går fra start til slutt, og H er integralet av u' v fra start til x
    eksempler = [
        dict(
            integrand=r"x\cdot e^x", un="x", vn="e^x", start=0, slutt=1.5,
            u=lambda x: x, v=np.exp, invers=lambda u: u, H=lambda x: np.exp(x) - 1,
            svar=r"x\,e^x-e^x+C", x=(0, 2), y=(0, 5),
        ),
        dict(
            integrand=r"x\cdot\cos x", un="x", vn=r"\sin x", start=0, slutt=1.5,
            u=lambda x: x, v=np.sin, invers=lambda u: u, H=lambda x: 1 - np.cos(x),
            svar=r"x\,\sin x+\cos x+C", x=(0, 2), y=(0, 2),
        ),
        dict(
            integrand=r"\ln x\cdot 1", un=r"\ln x", vn="x", start=1, slutt=4.5,
            u=np.log, v=lambda x: x, invers=np.exp, H=lambda x: x - 1,
            svar=r"x\,\ln x-x+C", x=(0, 2), y=(0, 5),
        ),
    ]

    def tegn(self, p, s):
        e = self.eksempler[s["eks"]]
        p.knapp(
            "Bytt integral",
            lambda: s.update(eks=(s["eks"] + 1) % len(self.eksempler)),
        )
        x0, x1 = e["start"], e["slutt"]
        b = x0 + s["t"] * (x1 - x0)
        u, v = e["u"], e["v"]
        akser = p.akser(e["x"], e["y"], FIGUR, navn=("$u$", "$v$"))
        kurvepunkter = [akser.c2p(u(x), v(x)) for x in np.linspace(x0, b, 80)]
        hjorne = akser.c2p(u(b), v(b))
        # Under kurven ligger integralet av v du, til venstre for den integralet av u dv
        p.tegn(flate([*kurvepunkter, akser.c2p(u(b), 0), akser.c2p(0, 0)], BLAA, 0.45))
        p.tegn(flate([*kurvepunkter, akser.c2p(0, v(b))], GRONN, 0.55))
        hele = [akser.c2p(u(x), v(x)) for x in np.linspace(x0, x1, 100)]
        p.tegn(VMobject(
            stroke_color=LYS, stroke_width=4, fill_opacity=0,
        ).set_points_as_corners(hele))
        p.tegn(strek(akser.c2p(0, v(b)), hjorne, GUL, 3))
        p.tegn(strek(akser.c2p(u(b), 0), hjorne, GUL, 3))

        def flytt(punkt):
            x = e["invers"](akser.p2c(punkt)[0])
            s["t"] = float(np.clip((x - x0) / (x1 - x0), 0.05, 1))

        p.drapunkt(hjorne, flytt, f"$x={mtall(b)}$", (0.2, -0.3))
        uv, blaatt = u(b) * v(b), e["H"](b)
        p.formel(
            rf"$\int {e['integrand']}\,\mathrm{{d}}x={e['svar']}"
            rf"\qquad u={e['un']},\;\; v={e['vn']}$"
        )
        return [
            ("Rektangelet, uv", tall(uv), GUL),
            ("Blått, ∫ u'v dx", tall(blaatt), BLAA),
            ("Grønt, ∫ uv' dx", tall(uv - blaatt), GRONN),
            ("Grenser", f"{x0} til {tall(b, 2)}", DEMPET),
        ]


class Variabelskifte(Tema):
    tittel = "Integrasjon ved variabelskifte"
    kort = "Variabelskifte"
    start = dict(eks=0, n=8, k=5, t=1.0)
    glidere = [
        ("n", "Antall striper n", 2, 40, 1),
        ("k", "Uthevet stripe", 1, 40, 1),
    ]
    avspilling = ("k", 1, 40, 8)
    steg = [
        ("Kjerneregelen baklengs", [
            r"Når vi deriverer $\sin(x^2)$, gir kjerneregelen $\cos(x^2)\cdot 2x$.",
            r"Ser vi en kjerne $u$ ganget med sin egen derivert $u^{\prime}$, kan vi gå den "
            r"veien tilbake:",
            r"$\int f(u)\cdot u^{\prime}\,\mathrm{d}x=\int f(u)\,\mathrm{d}u$",
        ], dict(eks=0, n=8, k=2, t=1.0)),
        ("Stripene har en makker", [
            r"Den gule stripen til venstre og den til høyre har samme areal.",
            r"Går vi fra $x$ til $u$, blir bredden ganget med $u^{\prime}(x)$. Høyden blir delt "
            r"på det samme tallet, så arealet er uendret.",
            r"Se på $\Delta x\to\Delta u$ i tallene over.",
        ], dict(eks=0, n=8, k=6, t=1.0)),
        (r"Hva betyr $\mathrm{d}u$?", [
            r"$\mathrm{d}u=u^{\prime}(x)\,\mathrm{d}x$ sier hvor mye en tynn stripe strekkes.",
            r"Her er $u=x^2$, så $\mathrm{d}u=2x\,\mathrm{d}x$. Hele $2x\,\mathrm{d}x$ kan "
            r"byttes med $\mathrm{d}u$:",
            r"$\int 2x\cos(x^2)\,\mathrm{d}x=\int\cos u\,\mathrm{d}u$",
            r"$=\sin u+C=\sin(x^2)+C$",
        ], dict(eks=0, n=20, k=12, t=1.0)),
        ("Husk nye grenser", [
            r"Grensene hører til $x$. Når vi bytter variabel, må de regnes om til $u$.",
            r"Her er $u=x^2+1$. Når $x$ starter i 0, starter $u$ i 1. Derfor begynner ikke "
            r"området til høyre i origo.",
        ], dict(eks=1, n=12, k=6, t=1.0)),
    ]

    eksempler = [
        dict(
            venstre=r"2x\cdot\cos(x^2)", hoyre=r"\cos u", un="x^2", maks=1.25,
            u=lambda x: x**2, f=np.cos, F=np.sin,
        ),
        dict(
            venstre=r"\frac{2x}{x^2+1}", hoyre=r"\frac{1}{u}", un="x^2+1", maks=1.25,
            u=lambda x: x**2 + 1, f=lambda u: 1 / np.maximum(u, 1e-9), F=np.log,
        ),
        dict(
            venstre=r"2x\cdot e^{-x^2}", hoyre=r"e^{-u}", un="x^2", maks=1.6,
            u=lambda x: x**2, f=lambda u: np.exp(-u), F=lambda u: -np.exp(-u),
        ),
    ]

    def tegn(self, p, s):
        e = self.eksempler[s["eks"]]
        p.knapp(
            "Bytt integral",
            lambda: s.update(eks=(s["eks"] + 1) % len(self.eksempler)),
        )
        f, u = e["f"], e["u"]
        b, n = s["t"] * e["maks"], int(s["n"])
        s["k"] = k = min(int(s["k"]), n)
        # Like store akser på begge sider, så det går an å sammenligne areal med øyemål
        v, bunn, h, topp = FIGUR
        a1 = p.akser((0, 2.7), (0, 1.5), (v, bunn, -0.45, topp - 0.55), navn=("$x$", ""), dy=0.5)
        a2 = p.akser((0, 2.7), (0, 1.5), (0.05, bunn, h, topp - 0.55), navn=("$u$", ""), dy=0.5)

        def integrand(x):
            return f(u(x)) * 2 * x

        xs = np.linspace(0, b, n + 1)
        farger = [color.hex_l for color in color_gradient([BLAA, GRONN], n)]
        for i, (x0, x1) in enumerate(zip(xs, xs[1:])):
            midt = (x0 + x1) / 2
            uthevet = i == k - 1
            for akser, l, r, hoyde in (
                (a1, x0, x1, integrand(midt)), (a2, u(x0), u(x1), f(u(midt))),
            ):
                p.tegn(rektangel(
                    *akser.c2p(l, 0)[:2], *akser.c2p(r, hoyde)[:2],
                    GUL if uthevet else farger[i], 0.9 if uthevet else 0.4, kant=1,
                ))
        p.tegn(kurve(a1, integrand, 0, e["maks"], farge=LYS))
        p.tegn(kurve(a2, f, 0, 2.7, farge=LYS))
        p.tegn(tekst(f"${e['venstre']}$", (-1.95, topp - 0.2), 0.23, LYS, 0.5))
        p.tegn(tekst(f"${e['hoyre']}$", (1.55, topp - 0.2), 0.23, LYS, 0.5))

        def flytt(punkt):
            s["t"] = float(np.clip(a1.p2c(punkt)[0] / e["maks"], 0.15, 1))

        p.drapunkt(a1.c2p(b, 0), flytt, "$b$")
        p.tegn(Dot(a2.c2p(u(b), 0), radius=0.07, fill_color=LYS))
        p.formel(
            rf"$\int_0^{{{grense(b)}}}{e['venstre']}\,\mathrm{{d}}x="
            rf"\int_{{{u(0)}}}^{{{grense(u(b))}}}{e['hoyre']}\,\mathrm{{d}}u"
            rf"={mtall(e['F'](u(b)) - e['F'](u(0)), 3)}\qquad u={e['un']}$"
        )
        x0, x1 = xs[k - 1], xs[k]
        midt = (x0 + x1) / 2
        return [
            ("Δx → Δu", f"{tall(x1 - x0)} → {tall(u(x1) - u(x0))}", LYS),
            ("u'(x) midt i stripen", tall(2 * midt), ROSA),
            ("Stripe til venstre", tall(integrand(midt) * (x1 - x0), 4), GUL),
            ("Stripe til høyre", tall(f(u(midt)) * (u(x1) - u(x0)), 4), GUL),
        ]


class Delbrokoppspalting(Tema):
    tittel = "Integrasjon ved delbrøkoppspalting"
    kort = "Delbrøkoppspalting"
    start = dict(p=1, q=4, r=2, s=-1, x=0.5)
    glidere = [("p", "p", -5, 5, 1), ("q", "q", -5, 5, 1)]
    avspilling = ("x", -5, 5, 8)
    steg = [
        ("En brøk vi ikke kan integrere", [
            r"Den hvite grafen er $\frac{x+4}{(x-2)(x+1)}$. Vi har ingen regel som gir oss "
            r"svaret direkte.",
            r"Men hver av de enkle brøkene kan vi:",
            r"$\int\frac{A}{x-r}\,\mathrm{d}x=A\ln|x-r|+C$",
        ], dict(p=1, q=4, r=2, s=-1, x=0.5)),
        ("Del den i to", [
            "Den hvite grafen er summen av den blå og den grønne:",
            r"$\frac{x+4}{(x-2)(x+1)}=\frac{A}{x-2}+\frac{B}{x+1}$",
            "Hver av de to tar seg av én asymptote. Punktene viser at blå + grønn = hvit "
            "for alle x.",
        ], dict(p=1, q=4, r=2, s=-1, x=3.5)),
        ("Finn A og B", [
            r"Gang med fellesnevneren:",
            r"$x+4=A(x+1)+B(x-2)$",
            r"Sett inn tall som gjør et ledd lik null:",
            r"$x=2$ gir $6=3A$, så $A=2$.",
            r"$x=-1$ gir $3=-3B$, så $B=-1$.",
        ], dict(p=1, q=4, r=2, s=-1, x=0.5)),
        ("Integrer hver for seg", [
            r"$\int\left(\frac{2}{x-2}-\frac{1}{x+1}\right)\,\mathrm{d}x$",
            r"$=2\ln|x-2|-\ln|x+1|+C$",
            r"Vi bruker absoluttverdi fordi uttrykkene kan være negative, og logaritmen "
            r"bare finnes for positive tall.",
            "Dra i r og s, eller endre p og q, og se hvordan A og B følger med.",
        ], dict(p=1, q=4, r=2, s=-1, x=-2.5)),
    ]

    def tegn(self, p, s):
        a, b, r1, r2 = int(s["p"]), int(s["q"]), int(s["r"]), int(s["s"])
        A = Fraction(a * r1 + b, r1 - r2)
        B = Fraction(a * r2 + b, r2 - r1)
        akser = p.akser((-5, 5), (-5, 5), FIGUR)

        def f1(x):
            return float(A) / (x - r1)

        def f2(x):
            return float(B) / (x - r2)

        for g, farge, bredde in (
            (f1, BLAA, 3), (f2, GRONN, 3), (lambda x: f1(x) + f2(x), LYS, 4.5),
        ):
            # Asymptotene deler x-aksen i tre
            deler = [-5, *sorted((r1, r2)), 5]
            for v, h in zip(deler, deler[1:]):
                if h > v:
                    p.tegn(kurve(akser, g, v + 1e-6, h - 1e-6, farge, bredde, n=300))

        def flytter(nokkel, annen):
            def flytt(punkt):
                ny = int(np.clip(round(akser.p2c(punkt)[0]), -4, 4))
                if ny != s[annen]:
                    s[nokkel] = ny
            return flytt

        for nokkel, annen, farge, navn in (("r", "s", BLAA, "r"), ("s", "r", GRONN, "s")):
            x = s[nokkel]
            p.tegn(strek(akser.c2p(x, -5), akser.c2p(x, 5), farge, 2, stiplet=True))
            p.drapunkt(akser.c2p(x, 0), flytter(nokkel, annen), f"${navn}$")

        x = s["x"]
        with np.errstate(all="ignore"):
            y1, y2 = np.divide(float(A), x - r1), np.divide(float(B), x - r2)
        utenfor = min(abs(x - r1), abs(x - r2)) < 1e-9
        for y, farge in ((y1, BLAA), (y2, GRONN), (y1 + y2, LYS)):
            if not utenfor and abs(y) <= 5:
                p.tegn(Dot(akser.c2p(x, y), radius=0.07, fill_color=farge))
        p.punkt_paa_x_aksen(akser, s, "x", -5, 5)

        teller = ledd_sum((a, "x"), (b, ""))
        n1, n2 = faktor(r1), faktor(r2)
        p.formel(
            rf"$\int\frac{{{teller}}}{{{i_parentes(n1)}{i_parentes(n2)}}}\,\mathrm{{d}}x="
            + ledd_sum((A, rf"\,\ln|{n1}|"), (B, rf"\,\ln|{n2}|"), (None, "C")) + "$",
        )
        udefinert = "ikke definert"
        return [
            ("A (blå)", broktekst(A), BLAA),
            ("B (grønn)", broktekst(B), GRONN),
            ("Blå + grønn i x", udefinert if utenfor else tall(y1 + y2), LYS),
            (
                "(px + q)/((x−r)(x−s))",
                udefinert if utenfor else tall((a * x + b) / ((x - r1) * (x - r2))), LYS,
            ),
        ]


def faktor(r: int) -> str:
    return "x" if r == 0 else f"x{-r:+d}"


def i_parentes(uttrykk: str) -> str:
    return uttrykk if uttrykk == "x" else f"({uttrykk})"


def broktekst(q: Fraction) -> str:
    return str(q).replace("-", "−")


def ledd_sum(*ledd: tuple[Fraction | int | None, str]) -> str:
    """Skriver en sum slik man ville gjort for hånd, uten ledd som er null eller 1 foran x"""
    resultat = ""
    for koeffisient, navn in ledd:
        k = 1 if koeffisient is None else Fraction(koeffisient)
        if k == 0:
            continue
        resultat += "-" if k < 0 else "+" if resultat else ""
        k = abs(k)
        if k != 1 or not navn:
            resultat += (
                str(k) if k == int(k) else rf"\frac{{{k.numerator}}}{{{k.denominator}}}"
            )
        resultat += navn
    return resultat or "0"


TEMAER: list[type[Tema]] = [
    Trappesum,
    NumeriskIntegrasjon,
    Fundamentalteoremet,
    UbestemtIntegral,
    Arealberegninger,
    ArealMellomGrafer,
    DelvisIntegrasjon,
    Variabelskifte,
    Delbrokoppspalting,
]


# Selve programmet

class Integrasjon(Scene):
    drag_to_pan = False
    default_camera_config = dict(background_color=BAKGRUNN)

    def setup(self):
        self.temaer = [T() for T in TEMAER]
        self.tilstander = [T.start | T.steg[0][2] for T in TEMAER]
        self.valgt = 0
        self.steg = 0
        self.overgang = None
        self.spiller = False
        self.dratt = None
        self.aksebuffer: dict[tuple, tuple[Axes, VGroup]] = {}
        self.tilpass_vindu()
        self.bygg()

    def tilpass_vindu(self) -> None:
        """Manim åpner vinduet i halve skjermens bredde, som blir smått med så mye tekst"""
        if self.window is None:
            return
        import glfw
        skjerm = self.window.get_monitor(0)
        v, t, b, h = self.window.get_monitor_area(skjerm)
        bredde = int(min(0.92 * b, 0.86 * h * ASPECT_RATIO))
        hoyde = int(bredde / ASPECT_RATIO)
        self.window.canvas.set_logical_size(bredde, hoyde)
        glfw.set_window_pos(
            self.window.glfw_window, v + (b - bredde) // 2, t + (h - hoyde) // 2,
        )

    # Det temaene bruker for å tegne seg selv

    def tegn(self, mob: Mobject) -> None:
        self.lag.append(mob)

    def formel(self, streng: str, storrelse: float = 0.25) -> None:
        bredde = tekstbredde(streng, storrelse)
        storrelse *= min(1, (FIGUR[2] - FIGUR[0] + 0.2) / max(bredde, 1e-6))
        self.tegn(tekst(streng, (-0.2, 2.92), storrelse, LYS, 0.5))

    def akser(self, x, y, boks, navn=("$x$", "$y$"), dy=None) -> Axes:
        """Akser som fyller en boks. De endrer seg sjelden, så de tas vare på."""
        nokkel = (x, y, boks, navn)
        if nokkel not in self.aksebuffer:
            v, b, h, t = boks
            if dy is None:
                dy = next(
                    d for d in (1, 2, 5, 10, 20, 50, 100, 1000)
                    if (y[1] - y[0]) / d <= 3.2 * (t - b)
                )
            y = (dy * np.floor(y[0] / dy + 1e-9), dy * np.ceil(y[1] / dy - 1e-9))
            akser = Axes(
                (*x, 1), (*y, dy), width=h - v, height=t - b,
                axis_config=dict(stroke_color=DEMPET, stroke_width=2, tick_size=0.04),
            )
            akser.shift(np.array([v, b, 0]) - akser.c2p(x[0], y[0]))
            pynt = VGroup()
            for xt in np.arange(x[0], x[1] + 1e-6, 1):
                pynt.add(strek(akser.c2p(xt, y[0]), akser.c2p(xt, y[1]), RUTENETT, 1))
                if xt != 0:
                    pynt.add(tekst(
                        tall(xt, 0), akser.c2p(xt, 0)[:2] + [0, -0.22], 0.14, DEMPET, 0.5,
                    ))
            for yt in np.arange(y[0], y[1] + 1e-6, dy):
                pynt.add(strek(akser.c2p(x[0], yt), akser.c2p(x[1], yt), RUTENETT, 1))
                if abs(yt) > 1e-9:
                    pynt.add(tekst(
                        tall(yt, 0 if dy >= 1 else 1),
                        akser.c2p(0, yt)[:2] + [-0.1, -0.05], 0.14, DEMPET, 1,
                    ))
            pynt.add(akser)
            pynt.add(tekst(navn[0], akser.c2p(x[1], 0)[:2] + [0.1, -0.05], 0.22, DEMPET))
            pynt.add(tekst(navn[1], akser.c2p(0, y[1])[:2] + [0.1, -0.1], 0.22, DEMPET))
            self.aksebuffer[nokkel] = (akser, pynt)
        akser, pynt = self.aksebuffer[nokkel]
        self.tegn(pynt)
        return akser

    def drapunkt(self, punkt, flytt, navn: str, plass=(0.12, 0.17)) -> None:
        self.tegn(Dot(punkt, radius=0.11, fill_color=GUL, stroke_color=BAKGRUNN, stroke_width=2))
        self.tegn(tekst(navn, np.array(punkt)[:2] + plass, 0.25, GUL))
        self.drapunkter.append((np.array(punkt), flytt))

    def punkt_paa_x_aksen(self, akser, s, nokkel, minst, storst, fest=()) -> None:
        def flytt(punkt):
            x = round(20 * akser.p2c(punkt)[0]) / 20
            x = next((float(f) for f in fest if abs(f - x) < 0.13), x)
            s[nokkel] = float(np.clip(x, minst, storst))

        self.drapunkt(akser.c2p(s[nokkel], 0), flytt, f"${nokkel}$")

    def knapp(self, navn: str, trykk, aktiv: bool = False) -> None:
        """En knapp på raden under figuren, fylt opp fra venstre"""
        bredde = tekstbredde(navn, 0.18) + 0.36
        x = self.neste_knapp
        self.klikkflate((x, -2.98, x + bredde, -2.6), trykk, aktiv)
        self.tegn(tekst(navn, (x + bredde / 2, -2.85), 0.18, LYS, 0.5))
        self.neste_knapp = x + bredde + 0.12

    def klikkflate(self, boks, trykk, aktiv=False, farge=FLATE) -> None:
        self.tegn(rektangel(*boks, FLATE_AKTIV if aktiv else farge))
        if aktiv:
            v, b, _, t = boks
            self.tegn(rektangel(v, b, v + 0.05, t, GUL))
        self.knapper.append((boks, trykk))

    # Oppbyggingen av hele bildet

    def bygg(self) -> None:
        self.lag: list[Mobject] = []
        self.drapunkter = []
        self.knapper = []
        self.gliderflater = []
        self.neste_knapp = FIGUR[0]
        tema, s = self.temaer[self.valgt], self.tilstander[self.valgt]

        self.bygg_meny()
        self.tegn(tekst(tema.tittel, (FIGUR[0], 3.55), 0.3, LYS, fet=True))
        if tema.avspilling:
            self.knapp("Stopp" if self.spiller else "Spill av", self.spill_av, self.spiller)
        verdier = tema.tegn(self, s)
        self.bygg_glidere(tema, s)
        self.bygg_panel(tema, verdier)

        self.mobjects = [self.camera.frame, Group(*self.lag)]
        self.endret = False

    def bygg_meny(self) -> None:
        v, b, h, t = MENY
        self.tegn(rektangel(v, b, h, t, FLATE))
        self.tegn(tekst("Integrasjon", (v + 0.3, 3.45), 0.3, LYS, fet=True))
        self.tegn(tekst("Matematikk R2, kapittel 4", (v + 0.3, 3.12), 0.16, DEMPET))
        for i, tema in enumerate(self.temaer):
            topp = 2.8 - 0.58 * i
            self.klikkflate(
                (v, topp - 0.54, h, topp), lambda i=i: self.velg(i), i == self.valgt,
            )
            navn = getattr(tema, "kort", tema.tittel)
            storrelse = 0.17
            self.tegn(tekst(
                f"{i + 1}", (v + 0.3, topp - 0.33), storrelse, GUL if i == self.valgt else DEMPET,
            ))
            self.tegn(tekst(navn, (v + 0.58, topp - 0.33), storrelse, LYS))
        for i, linje in enumerate([
            "Piltaster: neste / forrige steg",
            "1–9: velg tema",
            "Mellomrom: spill av",
            "R: tilbake   Esc: avslutt",
        ]):
            self.tegn(tekst(linje, (v + 0.3, -2.95 - 0.24 * i), 0.135, DEMPET))

    def bygg_glidere(self, tema: Tema, s: dict) -> None:
        for i, (nokkel, navn, minst, storst, steg) in enumerate(tema.glidere):
            y = -3.33 - 0.4 * i
            v, h = -1.1, 2.2
            if nokkel == "k":
                storst = max(int(s["n"]), 2)
            andel = (s[nokkel] - minst) / (storst - minst)
            x = v + andel * (h - v)
            self.tegn(tekst(navn, (FIGUR[0], y - 0.06), 0.18, LYS))
            self.tegn(strek((v, y, 0), (h, y, 0), FLATE_AKTIV, 8))
            if x - v > 0.02:
                self.tegn(strek((v, y, 0), (x, y, 0), GUL, 8))
            self.tegn(Dot((x, y, 0), radius=0.11, fill_color=GUL))
            self.tegn(tekst(
                tall(s[nokkel], 0 if steg >= 1 else 1), (h + 0.3, y - 0.06), 0.2, GUL,
            ))

            def flytt(punkt, nokkel=nokkel, minst=minst, storst=storst, steg=steg):
                verdi = minst + (punkt[0] - v) / (h - v) * (storst - minst)
                verdi = minst + round((verdi - minst) / steg) * steg
                s[nokkel] = type(steg)(np.clip(verdi, minst, storst))

            self.gliderflater.append(((v - 0.2, y - 0.19, h + 0.2, y + 0.19), flytt))

    def bygg_panel(self, tema: Tema, verdier) -> None:
        v, b, h, t = PANEL
        self.tegn(rektangel(v, b, h, t, FLATE))
        v, h = v + 0.25, h - 0.25
        y = 3.5
        for navn, verdi, farge in verdier:
            self.tegn(tekst(navn, (v, y), 0.165, DEMPET))
            self.tegn(tekst(verdi, (h, y), 0.2, farge, 1, fet=True))
            y -= 0.36
        overskrift, avsnitt, _ = tema.steg[self.steg]
        y -= 0.05
        self.tegn(strek((v, y + 0.1, 0), (h, y + 0.1, 0), FLATE_AKTIV, 2))
        y -= 0.25
        self.tegn(tekst(f"Steg {self.steg + 1} av {len(tema.steg)}", (v, y), 0.15, DEMPET))
        y -= 0.33
        for linje in del_i_linjer(overskrift, h - v, 0.21):
            self.tegn(tekst(linje, (v, y), 0.21, GUL))
            y -= 0.31
        y -= 0.06
        for tekstbit in avsnitt:
            if tekstbit.startswith("KODE "):
                self.tegn(tekst(tekstbit[5:], (v, y), 0.145, GRONN, font="DejaVu Sans Mono"))
                y -= 0.22
                continue
            storrelse = 0.175
            for linje in del_i_linjer(tekstbit, h - v, storrelse):
                # Brøker og integraltegn trenger mer plass over og under seg enn vanlig tekst
                punkter = tekst_til_punkter(linje, "DejaVu Sans", False)[0] * storrelse
                krymp = min(1, (h - v) / max(punkter[:, 0].max(), 1e-6))
                y -= max(0.0, krymp * punkter[:, 1].max() - 0.15)
                self.tegn(tekst(linje, (v, y), storrelse * krymp, LYS))
                y -= 0.29 + max(0.0, -krymp * punkter[:, 1].min() - 0.05)
            y -= 0.13
        self.panelbunn = y

        siste = self.steg == len(tema.steg) - 1
        midten = (v + h) / 2
        for x0, x1, navn, retning in (
            (v, midten - 0.05, "Forrige", -1),
            (midten + 0.05, h, "Neste tema" if siste else "Neste", 1),
        ):
            if retning < 0 and self.steg == self.valgt == 0:
                continue
            self.klikkflate(
                (x0, -3.75, x1, -3.3), lambda d=retning: self.bla(d),
                farge=FLATE_AKTIV if retning > 0 else BAKGRUNN,
            )
            self.tegn(tekst(navn, ((x0 + x1) / 2, -3.59), 0.18, LYS, 0.5))

    # Hendelser

    def update_frame(self, dt: float = 0, force_draw: bool = False) -> None:
        if self.overgang:
            fra, til, start = self.overgang
            andel = min((time.time() - start) / 1.2, 1)
            for nokkel in til:
                verdi = interpolate(fra[nokkel], til[nokkel], smooth(andel))
                self.tilstander[self.valgt][nokkel] = (
                    round(verdi) if nokkel in "nk" else float(verdi)
                )
            if andel == 1:
                self.overgang = None
            self.endret = True
        if self.spiller:
            nokkel, fra, til, sekunder = self.temaer[self.valgt].avspilling
            s = self.tilstander[self.valgt]
            if nokkel == "k":
                til = s["n"]
            spilletid = min((time.time() - self.spillestart) / sekunder, 1)
            verdi = fra + spilletid * (til - fra)
            if nokkel == "b":
                verdi = max(verdi, s["a"] + 0.25)
            s[nokkel] = round(verdi) if nokkel in "nk" else verdi
            self.spiller = spilletid < 1
            self.endret = True
        # Musen kan flytte seg mange ganger mellom to bilder, men figuren tegnes bare én gang
        if self.endret:
            self.bygg()
        super().update_frame(dt, force_draw)

    def spill_av(self) -> None:
        self.avbryt_overgang()
        self.spiller = not self.spiller and self.temaer[self.valgt].avspilling is not None
        self.spillestart = time.time()

    def avbryt_overgang(self) -> None:
        self.overgang = None

    def velg(self, i: int) -> None:
        self.valgt = i % len(self.temaer)
        self.vis_steg(0)

    def bla(self, retning: int) -> None:
        """Ett steg fram eller tilbake, og videre til neste eller forrige tema i endene"""
        nytt = self.steg + retning
        if nytt < 0:
            if self.valgt > 0:
                self.valgt -= 1
                self.vis_steg(len(self.temaer[self.valgt].steg) - 1)
        elif nytt >= len(self.temaer[self.valgt].steg):
            self.velg(self.valgt + 1)
        else:
            self.vis_steg(nytt)

    def vis_steg(self, i: int) -> None:
        """Bytter forklaring, og lar figuren gli over til det den handler om"""
        self.steg = i
        self.spiller = False
        self.dratt = None
        tema, s = self.temaer[self.valgt], self.tilstander[self.valgt]
        maal = tema.steg[i][2]
        # Bare størrelser som kan endres jevnt, glir. Resten, som valg av funksjon, byttes.
        glir = {k: v for k, v in maal.items() if k in ("a", "b", "x", "n", "k", "C", "t")}
        s.update({k: v for k, v in maal.items() if k not in glir})
        self.overgang = ({k: s[k] for k in glir}, glir, time.time())

    def on_mouse_press(self, point, button, mods) -> None:
        self.endret = True
        self.avbryt_overgang()
        avstander = [get_norm(point - sted) for sted, _ in self.drapunkter]
        if avstander and min(avstander) < 0.3:
            self.dratt = self.drapunkter[int(np.argmin(avstander))][1]
            self.spiller = False
            return
        for flater, er_glider in ((self.gliderflater, True), (self.knapper, False)):
            for (v, b, h, t), handling in flater:
                if v <= point[0] <= h and b <= point[1] <= t:
                    if er_glider:
                        self.dratt = handling
                        self.spiller = False
                        handling(point)
                    else:
                        handling()
                    return

    def on_mouse_drag(self, point, d_point, buttons, modifiers) -> None:
        if self.dratt:
            self.dratt(point)
            self.endret = True

    def on_mouse_release(self, point, button, mods) -> None:
        self.dratt = None

    def on_mouse_motion(self, point, d_point) -> None:
        pass

    def on_mouse_scroll(self, point, offset, x_pixel_offset, y_pixel_offset) -> None:
        pass

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        self.endret = True
        if symbol == Keys.ESCAPE or (symbol == ord("q") and modifiers & Mods.CTRL_OR_CMD):
            self.quit_interaction = True
        elif symbol == Keys.SPACE:
            self.spill_av()
        elif symbol in (Keys.LEFT, Keys.RIGHT):
            self.bla(1 if symbol == Keys.RIGHT else -1)
        elif symbol in (Keys.UP, Keys.DOWN):
            self.velg(self.valgt + (1 if symbol == Keys.DOWN else -1))
        elif ord("1") <= symbol <= ord("9"):
            self.velg(symbol - ord("1"))
        elif symbol == ord("r"):
            self.vis_steg(self.steg)
