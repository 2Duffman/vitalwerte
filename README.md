# Herz- und Atemfrequenz, 30 Sekunden voraus

Kann ein kleines Netz zwei Monitorwerte gemeinsam vorhersagen? Als Vergleich dienen der zuletzt gemessene Wert und ein Modell mit einer einfachen Rückstellbewegung zum lokalen Mittelwert.

![Vergleich auf elf zurückgehaltenen Monitoraufnahmen. Jeder Punkt steht für eine Aufnahme, die Diagonale für Gleichstand.](ergebnisse/vergleich.png)

## Ergebnis

| Modell | Herzfrequenz · Schläge/min | Atemfrequenz · Atemzüge/min |
| --- | ---: | ---: |
| Letzten Wert fortschreiben | 1,53 | 1,36 |
| Relaxation zum lokalen Mittelwert | **1,44** | **1,22** |
| Relaxation + zwei getrennte Netze | 1,59 | 1,26 |
| Relaxation + gemeinsames Netz | 1,58 | 1,24 |

Angegeben ist der mittlere absolute Fehler (MAE). Zuerst wird innerhalb jeder Aufnahme gemittelt, dann über die elf Testaufnahmen. Das gemeinsame Netz verbessert die Atemfrequenz gegenüber der Fortschreibung in sieben der elf Aufnahmen. Bei der Herzfrequenz gelingt das in fünf. Über beide Zielgrößen schneidet die einfache Relaxation im Mittel am besten ab. Bei diesen kurzen, häufig stabilen Verläufen würde ich sie als Ausgangspunkt für weitere Versuche behalten.

## Was wird geschätzt?

- **Eingabe:** die letzten 60 Sekunden Herz- und Atemfrequenz. Je fünf Sekunden werden mit dem Median zusammengefasst. Ein neues Fenster beginnt alle zehn Sekunden.
- **Ziel:** der Median der fünf Messungen von Sekunde +26 bis +30. Das Eingabefenster endet bei Sekunde 0. Beide Zielgrößen stammen vom Monitor.
- **Relaxation:** Für jeden Kanal bewegt sich der letzte Fünf-Sekunden-Median in Richtung des Mittels der zwölf vergangenen Blöcke. Der Ansatz $dx/dt=k(m-x)$ liefert nach 30 Sekunden $m+(x_0-m)e^{-30k}$. SciPy passt je Kanal eine Rate an die Trainingsaufnahmen an. Die Gleichung ist eine Annahme über den Signalverlauf. Sie beschreibt keine individuelle Physiologie.
- **Hybridmodell:** Ein kleines PyTorch-Netz (24 Eingaben, 24 verdeckte Einheiten, zwei Ausgaben) lernt die verbleibenden Fehler der Relaxation. Die getrennten Netze bekommen dieselben Eingaben. Jedes lernt nur einen Zielfehler. Die zwei Einzelnetze haben zusammen entsprechend mehr Parameter.
- **Aufteilung:** Ganze Aufnahmen werden mit festem Seed getrennt. Das Training umfasst 33 Aufnahmen, die Auswahl der Epoche acht, der Test elf. Aufnahme 13 liefert wegen fehlender Atemfrequenzwerte kein einziges vollständiges Fenster. Die Standardisierung nutzt nur Trainingsdaten. Fehlende Werte werden übersprungen, im Datensatz gespeicherte Nullen bleiben erhalten.

Die 425 Testfenster überlappen sich. Elf Aufnahmen sind eine kleine Vergleichsgruppe, und die Referenzwerte stammen aus kurzen Monitoraufzeichnungen. Ob derselbe Vergleich bei längeren Verläufen, in einer anderen Klinik oder mit externen Referenzmessungen ähnlich ausfiele, bleibt offen.

## Ausführen

Getestet mit Python 3.12 und PyTorch auf der CPU. Im Projektordner, am besten in einer virtuellen Umgebung:

```bash
python -m pip install -r requirements.txt
python auswertung.py
```

Die [Aufteilung](ergebnisse/aufteilung.csv) enthält die Aufnahmenummern und die Anzahl nutzbarer Fenster. Die [Einzelvorhersagen](ergebnisse/vorhersagen.csv) enthalten für jedes Modell den Ursprung der Prognose (`t` in Sekunden), Messwert und Prognose in der ursprünglichen Einheit.

## Daten

Pimentel, Johnson, Charlton und Clifton, **BIDMC PPG and Respiration Dataset v1.0.0**, PhysioNet. 53 jeweils rund acht Minuten lange Aufnahmen aus der Intensivversorgung. Für dieses Projekt sind die Spalten `Time [s]`, `HR` und `RESP` der Numerics-Dateien zusammengeführt und umbenannt worden. Wer das selbst nachvollziehen möchte, kann `python daten/aufbereiten.py PFAD_ZUM_ORDNER_bidmc_csv` ausführen. [Datensatz](https://doi.org/10.13026/C2208R) · [Originalarbeit](https://doi.org/10.1109/TBME.2016.2613124) · [PhysioNet](https://doi.org/10.1038/s44360-026-00096-z)

Die enthaltenen Monitordaten stehen unter der [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). Die Herkunftshinweise der Quelle stehen in [PHYSIONET-LICENSE.txt](daten/PHYSIONET-LICENSE.txt).
