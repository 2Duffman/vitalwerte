from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import torch
from torch import nn

from grafik import zeichnen


ROOT = Path(__file__).resolve().parent
SEED = 1316
ZIELE = ["hr", "rr"]


def fenster_bauen(daten):
    fenster, ziele, schluessel = [], [], []
    for nr, block in daten.groupby("aufnahme"):
        if not block.sekunde.diff().dropna().eq(1).all():
            raise ValueError(f"Zeitlücke in Aufnahme {nr}")
        werte = block[ZIELE].to_numpy(dtype=float)
        for t in range(59, len(werte) - 30, 10):
            vergangen = werte[t - 59:t + 1]
            zukunft = werte[t + 26:t + 31]
            # nur vollständige fenster, echte nullen bleiben drin
            if np.isfinite(vergangen).all() and np.isfinite(zukunft).all():
                fenster.append(np.median(vergangen.reshape(12, 5, 2), axis=1))
                ziele.append(np.median(zukunft, axis=0))
                schluessel.append((nr, block.sekunde.iloc[t]))
    return np.array(fenster), np.array(ziele), pd.DataFrame(schluessel, columns=["aufnahme", "t"])


def aufteilen(ids):
    nummern = np.random.default_rng(SEED).permutation(sorted(ids.unique()))
    train, valid, test = np.split(nummern, [33, 41])
    return [ids.isin(gruppe).to_numpy() for gruppe in [train, valid, test]]


def relaxation(x, y, train):
    # dx/dt = k * (m - x), m aus den letzten 60 sekunden
    start = x[:, -1]
    richtung = x.mean(axis=1) - start
    raten = []
    for i in range(y.shape[1]):
        def verlust(k):
            schaetzung = start[train, i] + (1 - np.exp(-30 * k)) * richtung[train, i]
            return np.mean((y[train, i] - schaetzung) ** 2)
        raten.append(minimize_scalar(verlust, bounds=(0, 1), method="bounded").x)
    return start + (1 - np.exp(-30 * np.array(raten))) * richtung, raten


def lerne_korrektur(x, rest, train, valid, ids):
    torch.manual_seed(SEED)
    eingabe = torch.tensor(x, dtype=torch.float32)
    ziel = torch.tensor(rest, dtype=torch.float32)
    netz = nn.Sequential(nn.Linear(x.shape[1], 24), nn.Tanh(), nn.Linear(24, rest.shape[1]))
    opt = torch.optim.Adam(netz.parameters(), lr=.005)
    # jede aufnahme hat im validierungsfehler dasselbe gewicht
    valid_ids = ids[valid]
    gewichte = torch.tensor(1 / valid_ids.map(valid_ids.value_counts()).to_numpy(),
                            dtype=torch.float32)
    bester_fehler, beste_epoche, beste_gewichte = np.inf, 0, None
    for epoche in range(1, 201):
        opt.zero_grad()
        fehler = (netz(eingabe[train]) - ziel[train]).square().mean()
        fehler.backward()
        opt.step()
        with torch.no_grad():
            abstand = (netz(eingabe[valid]) - ziel[valid]).abs().mean(dim=1)
            val = float((abstand * gewichte).sum() / gewichte.sum())
        if val < bester_fehler:
            bester_fehler, beste_epoche = val, epoche
            beste_gewichte = {k: v.detach().clone() for k, v in netz.state_dict().items()}
        if epoche - beste_epoche >= 20:
            break
    netz.load_state_dict(beste_gewichte)
    with torch.no_grad():
        return netz(eingabe).numpy(), beste_epoche


def main():
    torch.set_num_threads(1)
    daten = pd.read_csv(ROOT / "daten/monitor.csv")
    x, y, index = fenster_bauen(daten)
    train, valid, test = aufteilen(index.aufnahme)
    mittel, streuung = x[train].mean(axis=(0, 1)), x[train].std(axis=(0, 1))
    eingabe = ((x - mittel) / streuung).reshape(len(x), -1)
    basis, raten = relaxation(x, y, train)
    rest = (y - basis) / streuung
    korrektur, epoche = lerne_korrektur(eingabe, rest, train, valid, index.aufnahme)
    einzeln = []
    for i in range(2):
        teil, _ = lerne_korrektur(eingabe, rest[:, i:i+1], train, valid, index.aufnahme)
        einzeln.append(teil[:, 0])

    modelle = {"Fortschreibung": x[:, -1], "Relaxation": basis,
               "Zwei Einzelnetze": basis + np.column_stack(einzeln) * streuung,
               "Gemeinsames Netz": basis + korrektur * streuung}
    zeilen = []
    for name, vorhersage in modelle.items():
        for i, ziel in enumerate(ZIELE):
            zeilen.append(index[test].assign(modell=name, ziel=ziel, messwert=y[test, i],
                                            prognose=vorhersage[test, i]))
    prognosen = pd.concat(zeilen, ignore_index=True)
    prognosen["abs_fehler"] = (prognosen.prognose - prognosen.messwert).abs()
    pro_aufnahme = prognosen.groupby(["modell", "ziel", "aufnahme"]).abs_fehler.mean()
    mae = pro_aufnahme.groupby(["modell", "ziel"]).mean().unstack()
    out = ROOT / "ergebnisse"
    out.mkdir(exist_ok=True)
    split = index.groupby("aufnahme").size().rename("fenster").to_frame()
    for name, maske in zip(["training", "validierung", "test"], [train, valid, test]):
        split.loc[index.loc[maske, "aufnahme"].unique(), "gruppe"] = name
    split.to_csv(out / "aufteilung.csv")
    prognosen.to_csv(out / "vorhersagen.csv", index=False, float_format="%.6f")
    mae.to_csv(out / "mae.csv", float_format="%.5f")
    zeichnen(pro_aufnahme, out / "vergleich.png")
    print(split.groupby("gruppe").agg({"fenster": ["count", "sum"]}))
    print("Relaxationsraten pro Sekunde:", raten, "| beste gemeinsame Epoche:", epoche)
    print(mae.round(3))


if __name__ == "__main__":
    main()
