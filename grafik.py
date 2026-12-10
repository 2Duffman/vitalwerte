import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def zeichnen(pro_aufnahme, ziel):
    fig, achsen = plt.subplots(1, 2, figsize=(9, 4.8))
    fig.patch.set_facecolor("#f8f6f0")
    for ax, kuerzel, titel, einheit in zip(achsen, ["hr", "rr"],
            ["Herzfrequenz", "Atemfrequenz"], ["Schläge/min", "Atemzüge/min"]):
        teil = pro_aufnahme.xs(kuerzel, level="ziel").unstack("modell")
        x, y = teil["Fortschreibung"], teil["Gemeinsames Netz"]
        maximum = max(x.max(), y.max()) * 1.12
        ax.set_facecolor("#f8f6f0")
        ax.fill_between([0, maximum], [0, maximum], [0, 0], color="#e1ece7")
        ax.plot([0, maximum], [0, maximum], color="#81918b", ls="--", lw=1)
        ax.scatter(x, y, s=46, color="#1c655f", edgecolors="white", linewidths=.6)
        ax.set(xlim=(0, maximum), ylim=(0, maximum), aspect="equal",
               xlabel="Fortschreibung", ylabel="Gemeinsames Netz")
        ax.set_title(f"{titel} · {einheit}", loc="left", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("30 Sekunden voraus", x=.09, ha="left", fontfamily="DejaVu Serif", fontsize=22)
    fig.text(.09, .865, "Mittlerer absoluter Fehler je Testaufnahme. Unter der Diagonalen liegt das Netz näher am Messwert.",
             fontsize=10)
    fig.text(.09, .025, "Monitorwerte: Pimentel et al. / PhysioNet, BIDMC v1.0.0", fontsize=9)
    fig.subplots_adjust(left=.085, right=.97, top=.77, bottom=.17, wspace=.34)
    fig.savefig(ziel, dpi=155)
    plt.close(fig)
