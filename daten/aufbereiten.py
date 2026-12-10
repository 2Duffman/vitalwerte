"""Aufruf: python aufbereiten.py PFAD_ZUM_ORDNER_bidmc_csv"""
from pathlib import Path
import sys
import pandas as pd


tabellen = []
for nr in range(1, 54):
    datei = Path(sys.argv[1]) / f"bidmc_{nr:02d}_Numerics.csv"
    daten = pd.read_csv(datei, skipinitialspace=True, usecols=["Time [s]", "HR", "RESP"])
    daten = daten.rename(columns={"Time [s]": "sekunde", "HR": "hr", "RESP": "rr"})
    daten.insert(0, "aufnahme", nr)
    tabellen.append(daten)
pd.concat(tabellen).to_csv(Path(__file__).with_name("monitor.csv"), index=False, float_format="%.0f")
