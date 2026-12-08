"""
Vergelijkende analyse van r/LocalLLaMA en r/ChatGPT.

Wat het script doet:
  1. Laadt beide parquet-bestanden
  2. Print per subreddit een net overzicht in de terminal
  3. Print een vergelijkingstabel naast elkaar
  4. Maakt een dashboard met grafieken (reddit_dashboard.png) en opent het

Benodigd: pip install pandas pyarrow matplotlib
"""

import re
from collections import Counter

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import pandas as pd

# ---------------------------------------------------------------------------
# Instellingen
# ---------------------------------------------------------------------------
from pathlib import Path
MAP = Path(__file__).parent

BESTANDEN = {
    "r/LocalLLaMA": MAP / "localllama.parquet",
    "r/ChatGPT": MAP / "chatgpt.parquet",
}
KLEUREN = {"r/LocalLLaMA": "#257de0", "r/ChatGPT": "#f47230"}  # blauw / oranje
TEKST_DONKER, TEKST_GRIJS, RASTER = "#191919", "#666666", "#e6e6e6"
UITVOER_PNG = "reddit_dashboard.png"

STOPWOORDEN = {
    "the", "to", "and", "of", "a", "in", "is", "for", "it", "that", "on", "with",
    "this", "as", "are", "be", "or", "i", "you", "my", "not", "have", "from", "but",
    "at", "by", "an", "if", "can", "so", "we", "they", "was", "what", "about", "more",
    "just", "like", "has", "how", "do", "out", "up", "use", "using", "all", "any",
    "https", "com", "www", "http", "there", "will", "would", "your", "get", "one",
    "some", "when", "than", "them", "their", "which", "been", "also", "its", "only",
    "other", "into", "does", "don", "here", "very", "could", "even", "really", "then",
    "were", "had", "these", "want", "know", "make", "think", "see", "now", "way",
    "much", "who", "why", "our", "i'm", "it's", "amp", "png", "jpg", "preview",
    "redd", "reddit", "width", "format", "auto", "webp", "imgur",
}
WOORD_REGEX = re.compile(r"\b[a-z]{3,}\b")


# ---------------------------------------------------------------------------
# Analyse
# ---------------------------------------------------------------------------
def naar_datum(kolom: pd.Series) -> pd.Series:
    """Werkt voor unix-timestamps (getallen) én voor al bestaande datums/strings."""
    if pd.api.types.is_numeric_dtype(kolom):
        return pd.to_datetime(kolom, unit="s", errors="coerce")
    return pd.to_datetime(kolom, errors="coerce", utc=True).dt.tz_localize(None)


def bereken_statistieken(df: pd.DataFrame, naam: str) -> dict:
    tekst_kolommen = [k for k in ["title", "selftext", "body"] if k in df.columns]

    # Tekst samenvoegen en Reddit-placeholders weghalen
    alle_tekst = pd.Series("", index=df.index)
    for k in tekst_kolommen:
        schoon = df[k].fillna("").astype(str).replace({"[removed]": "", "[deleted]": ""})
        alle_tekst = alle_tekst + " " + schoon

    woord_aantallen = alle_tekst.str.split().str.len()

    # Woorden tellen per post (geheugenzuinig, ook voor grote datasets)
    teller = Counter()
    for tekst in alle_tekst.str.lower():
        teller.update(w for w in WOORD_REGEX.findall(tekst) if w not in STOPWOORDEN)

    s = {
        "naam": naam,
        "posts": len(df),
        "kolommen": len(df.columns),
        "tekst_kolommen": tekst_kolommen,
        "woord_aantallen": woord_aantallen,
        "top_woorden": teller.most_common(15),
        "datums": None, "score": None, "comments": None, "flairs": None, "top_post": None,
    }

    if "created_utc" in df.columns:
        s["datums"] = naar_datum(df["created_utc"]).dropna()
    if "score" in df.columns:
        s["score"] = pd.to_numeric(df["score"], errors="coerce").dropna()
    if "num_comments" in df.columns:
        s["comments"] = pd.to_numeric(df["num_comments"], errors="coerce").dropna()
    if "link_flair_text" in df.columns:
        s["flairs"] = df["link_flair_text"].dropna().value_counts().head(8)
    if s["score"] is not None and len(s["score"]) and "title" in df.columns:
        rij = df.loc[s["score"].idxmax()]
        s["top_post"] = (int(rij["score"]), str(rij["title"]))
    return s


# ---------------------------------------------------------------------------
# Terminal-uitvoer
# ---------------------------------------------------------------------------
def print_overzicht(s: dict) -> None:
    breedte = 64
    print("\n" + "═" * breedte)
    print(f"  {s['naam']}".ljust(breedte))
    print("═" * breedte)
    print(f"  Aantal posts        {s['posts']:>12,}")
    print(f"  Aantal kolommen     {s['kolommen']:>12}")
    print(f"  Tekstkolommen       {', '.join(s['tekst_kolommen']) or '-':>12}")
    if s["datums"] is not None and len(s["datums"]):
        print(f"  Periode             {s['datums'].min():%d-%m-%Y} t/m {s['datums'].max():%d-%m-%Y}")
    if s["score"] is not None:
        print(f"  Score gemiddeld     {s['score'].mean():>12.1f}   (mediaan {s['score'].median():.0f})")
    if s["comments"] is not None:
        print(f"  Reacties gemiddeld  {s['comments'].mean():>12.1f}   (mediaan {s['comments'].median():.0f})")
    wa = s["woord_aantallen"]
    print(f"  Lengte gemiddeld    {wa.mean():>12.1f} woorden (max {wa.max():,})")

    if s["flairs"] is not None and len(s["flairs"]):
        print("\n  Top flairs")
        for flair, n in s["flairs"].head(5).items():
            print(f"    {str(flair)[:30]:<30} {n:>8,}")

    print("\n  Top 15 woorden")
    max_n = s["top_woorden"][0][1] if s["top_woorden"] else 1
    for woord, n in s["top_woorden"]:
        balk = "█" * max(1, round(20 * n / max_n))
        print(f"    {woord:<14} {balk:<20} {n:>8,}")

    if s["top_post"]:
        score, titel = s["top_post"]
        print(f"\n  Populairste post ({score:,} punten):\n    \"{titel[:90]}\"")


def print_vergelijking(stats: list) -> None:
    def rij(label, waarden):
        print(f"  {label:<24}" + "".join(f"{w:>18}" for w in waarden))

    print("\n" + "═" * 64)
    print("  VERGELIJKING")
    print("═" * 64)
    rij("", [s["naam"] for s in stats])
    print("  " + "─" * 60)
    rij("Aantal posts", [f"{s['posts']:,}" for s in stats])
    rij("Gem. lengte (woorden)", [f"{s['woord_aantallen'].mean():.1f}" for s in stats])
    rij("Mediaan lengte", [f"{s['woord_aantallen'].median():.0f}" for s in stats])
    if all(s["score"] is not None for s in stats):
        rij("Gem. score", [f"{s['score'].mean():.1f}" for s in stats])
        rij("Mediaan score", [f"{s['score'].median():.0f}" for s in stats])
    if all(s["comments"] is not None for s in stats):
        rij("Gem. reacties", [f"{s['comments'].mean():.1f}" for s in stats])

    # Woorden die in beide top-15's staan
    sets = [set(w for w, _ in s["top_woorden"]) for s in stats]
    gedeeld = sorted(set.intersection(*sets))
    print(f"\n  Gedeelde topwoorden: {', '.join(gedeeld) if gedeeld else '(geen)'}")
    print()


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
def stijl_as(ax, titel):
    ax.set_title(titel, loc="left", fontsize=12, fontweight="bold", color=TEKST_DONKER, pad=10)
    for kant in ["top", "right", "left"]:
        ax.spines[kant].set_visible(False)
    ax.spines["bottom"].set_color(RASTER)
    ax.tick_params(colors=TEKST_GRIJS, labelsize=9, length=0)
    ax.grid(axis="y", color=RASTER, linewidth=0.8)
    ax.set_axisbelow(True)


def legenda(ax):
    ax.legend(frameon=False, fontsize=9, labelcolor=TEKST_DONKER, loc="upper left")


def maak_dashboard(stats: list) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(16, 11), facecolor="white")
    gs = fig.add_gridspec(3, 2, height_ratios=[0.42, 1, 1.3], hspace=0.5, wspace=0.28)

    fig.suptitle("r/LocalLLaMA vs r/ChatGPT", x=0.125, y=0.95, ha="left",
                 fontsize=20, fontweight="bold", color=TEKST_DONKER)

    # --- Rij 1: kerncijfers als tegels ---
    ax_tegels = fig.add_subplot(gs[0, :])
    ax_tegels.axis("off")
    tegels = [("Posts", lambda s: f"{s['posts']:,}".replace(",", "."))]
    if all(s["score"] is not None for s in stats):
        tegels.append(("Mediaan score", lambda s: f"{s['score'].median():.0f}"))
    if all(s["comments"] is not None for s in stats):
        tegels.append(("Gem. reacties", lambda s: f"{s['comments'].mean():.1f}"))
    tegels.append(("Gem. lengte (woorden)", lambda s: f"{s['woord_aantallen'].mean():.0f}"))

    breedte = 1 / len(tegels)
    for i, (label, functie) in enumerate(tegels):
        x = i * breedte + 0.01
        ax_tegels.text(x, 0.95, label.upper(), fontsize=9, color=TEKST_GRIJS,
                       transform=ax_tegels.transAxes, va="top")
        for j, s in enumerate(stats):
            y = 0.6 - j * 0.45
            ax_tegels.add_patch(plt.Rectangle((x, y - 0.12), 0.006, 0.3,
                                              color=KLEUREN[s["naam"]], transform=ax_tegels.transAxes))
            ax_tegels.text(x + 0.015, y + 0.03, functie(s), fontsize=17, fontweight="bold",
                           color=TEKST_DONKER, transform=ax_tegels.transAxes, va="center")
            ax_tegels.text(x + 0.015, y - 0.15, s["naam"], fontsize=8, color=TEKST_GRIJS,
                           transform=ax_tegels.transAxes, va="center")

    # --- Rij 2 links: posts per maand ---
    ax_tijd = fig.add_subplot(gs[1, 0])
    stijl_as(ax_tijd, "Posts per maand")
    heeft_tijd = False
    for s in stats:
        if s["datums"] is not None and len(s["datums"]):
            per_maand = s["datums"].dt.to_period("M").value_counts().sort_index()
            ax_tijd.plot(per_maand.index.to_timestamp(), per_maand.values, linewidth=2,
                         color=KLEUREN[s["naam"]], label=s["naam"])
            heeft_tijd = True
    if heeft_tijd:
        ax_tijd.legend(frameon=False, fontsize=9, labelcolor=TEKST_DONKER, ncol=2,
                       loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=1.2)
        ax_tijd.set_title("")
        ax_tijd.set_title("Posts per maand", loc="left", fontsize=12, fontweight="bold",
                          color=TEKST_DONKER, pad=28)
        loc = mdates.AutoDateLocator(maxticks=8)
        ax_tijd.xaxis.set_major_locator(loc)
        ax_tijd.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax_tijd.set_ylim(bottom=0)
        ax_tijd.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    else:
        ax_tijd.text(0.5, 0.5, "Geen 'created_utc'-kolom", ha="center", color=TEKST_GRIJS,
                     transform=ax_tijd.transAxes)

    # --- Rij 2 rechts: verdeling postlengte ---
    ax_len = fig.add_subplot(gs[1, 1])
    stijl_as(ax_len, "Verdeling postlengte (aandeel posts)")
    grenzen = [0, 10, 25, 50, 100, 250, 500, float("inf")]
    labels = ["<10", "10–25", "25–50", "50–100", "100–250", "250–500", "500+"]
    balk_b = 0.38
    for j, s in enumerate(stats):
        bakken = pd.cut(s["woord_aantallen"], bins=grenzen, labels=labels, right=False)
        aandeel = bakken.value_counts(normalize=True).reindex(labels).fillna(0) * 100
        posities = [i + (j - 0.5) * (balk_b + 0.02) for i in range(len(labels))]
        ax_len.bar(posities, aandeel.values, width=balk_b, color=KLEUREN[s["naam"]],
                   label=s["naam"])
    ax_len.set_xticks(range(len(labels)), labels)
    ax_len.set_xlabel("woorden per post", color=TEKST_GRIJS, fontsize=9)
    ax_len.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_len.legend(frameon=False, fontsize=9, labelcolor=TEKST_DONKER, ncol=2,
                  loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=1.2)
    ax_len.set_title("Verdeling postlengte (aandeel posts)", loc="left", fontsize=12,
                     fontweight="bold", color=TEKST_DONKER, pad=28)

    # --- Rij 3: top woorden per subreddit ---
    for j, s in enumerate(stats):
        ax = fig.add_subplot(gs[2, j])
        stijl_as(ax, f"Top 15 woorden — {s['naam']}")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=RASTER, linewidth=0.8)
        woorden = [w for w, _ in s["top_woorden"]][::-1]
        aantallen = [n for _, n in s["top_woorden"]][::-1]
        ax.barh(woorden, aantallen, color=KLEUREN[s["naam"]], height=0.65)
        ax.tick_params(axis="y", labelcolor=TEKST_DONKER, labelsize=10)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        if aantallen:
            ax.text(aantallen[-1], len(woorden) - 1, f"  {aantallen[-1]:,}", va="center",
                    fontsize=9, color=TEKST_GRIJS)

    fig.savefig(UITVOER_PNG, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Dashboard opgeslagen als {UITVOER_PNG}")
    plt.show()


# ---------------------------------------------------------------------------
# Start
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    alle_stats = []
    for naam, pad in BESTANDEN.items():
        print(f"\n⏳ Bezig met {naam} ...", flush=True)
        df = pd.read_parquet(pad)
        print(f"   {len(df):,} posts geladen, woorden tellen ...", flush=True)
        stats = bereken_statistieken(df, naam)
        print_overzicht(stats)
        alle_stats.append(stats)

    print_vergelijking(alle_stats)
    maak_dashboard(alle_stats)