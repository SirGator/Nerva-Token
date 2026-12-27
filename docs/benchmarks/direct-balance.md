# Stärkere Eingabesensitivität durch angepasste Rückkopplung

Die drei [Anpassungen der Startgewichte](direct-balance-protocol.md)
vermeiden bei allen untersuchten Netzgrößen die zuvor beobachtete
Sättigung der Ausgabe. Das beste Ergebnis in der Validierung erzielt
ein Graph mit 526 Zellen und 32.000 Synapsen. In diesem Graphen
bleiben die Amplituden auf dem Weg vom Eingang über den Kern zur
Ausgabe unverändert. Wir reduzieren nur Kern-zu-Kern-Kontakte auf
den Faktor 256/1.460 und Rückkopplungen von der Ausgabe auf den
Faktor 256/2.920. Alle trainierbaren Verbindungen bleiben erhalten.

## Auswahl auf pg12

Mittlere NLL in Nats je Token über drei Initialisierungen je
Konfiguration nach 4.096 Updates. Jede sieht 360.448 Zielübergänge
auf pg11. Die Auswertung nutzt 256 Blöcke von pg12. Die letzte
Spalte zeigt die anfängliche Sättigung bei ursprünglicher
Initialisierung. Jede angepasste Konfiguration hat zu Beginn und
nach den Updates 1.024 und 4.096 jeweils **0 %** gesättigte
Ausgabebeobachtungen im Reizvergleich.

| Zellen | Synapsen | Ursprünglich | Gleichmäßig | Nach Zielregion | Nur rekurrent | Sättigung ursprünglich |
|---:|---:|---:|---:|---:|---:|---:|
| 526 | 16.000 | 4,62864 | 3,46067 | 3,34517 | 3,34160 | 99,21 % |
| 1.000 | 32.000 | 4,58928 | 3,27649 | 3,27649 | 3,21444 | 100 % |
| 526 | 32.000 | 4,62334 | 3,54437 | 3,31076 | **3,16466** | 100 % |
| 1.000 | 16.000 | 3,41345 | — | — | — | 0 % |

Bei 1.000 Zellen und 32.000 Synapsen ergeben die gleichmäßige
Anpassung und die Skalierung je Zielregion denselben Faktor 0,5
für alle Projektionen. Die vollständigen Lernkurven und
Aktivitätsmessungen stimmen für alle drei Starts exakt überein.

Für das gewählte Netz steigt beim [Wechsel eines einzelnen Tokens](direct-response.md)
der zentrierte RMS der Logitdifferenzen am Start von 0,000000115
auf 1,19193. Nach dem Training beträgt er 0,18331 und 2,32560.
Die Zahl korrekter Vorhersagen steigt bei unveränderten Endpunkten
von 373 auf 3.756 der 16.896 Ziele. Die Referenz mit 1.000 Zellen
und 16.000 Kanten erzielt 3.361 Treffer. Der mittlere Verlust sinkt
gegenüber der Referenz um 0,24879 Nats. Die bessere Startdynamik
erklärt noch nicht alle Leistungsunterschiede. Insbesondere liegen
die drei angepassten Varianten bei gleicher Sättigungsrate auseinander.

Das [Lean-Modell der Rückkopplung](https://github.com/SirGator/NERVA_Math/blob/77b75aa/src/NERVA/Dynamics/Feedback.lean)
beschreibt die Bedingungen an obere Schranken der Signalverstärkung.
Die Skalierung hier verwendet dagegen mittlere Kontaktzahlen.
Sie liefert keinen Kontraktionsnachweis für das trainierte Netz.

Die 39 CPU-Prozesse liefen parallel insgesamt 24.947,30
Prozesslaufsekunden bei maximal 47.280 KiB RSS pro Prozess.
Die [vollständigen Messungen](direct-balance-validation.tsv)
bestimmen die Auswahl für die [Mehrbuchstudie](direct-library-protocol.md).

~~~bash
python3 -B docs/benchmarks/tools/direct_balance.py --report docs/benchmarks/direct-balance-validation.tsv
~~~

## Bestätigung auf neuen Passagen aus pg55

**3,46193 Nats pro Token** mit dem durch die Validierung gewählten Graphen. Alle drei neuen Initialisierungen unterschreiten die Verluste beider neuralen Referenzen und des geglätteten Bigramms. Auch der festgelegte mittlere Mindestgewinn von 0,02 Nats ist für jeden Vergleich erreicht. Dies gilt für 512 neue Blöcke 2.368 bis einschließlich 2.879 mit 11.264 Vorhersagen. Die Präfixe sind vorgegeben, jeder Block beginnt mit einem frischen Zustand.

| Variante | NLL Start 14614 | 14615 | 14616 | Mittel | Top-1 | NLL ohne Schreiben |
|---|---:|---:|---:|---:|---:|---:|
| 1.000 Zellen, 16.000 Synapsen | 3,66531 | 3,66336 | 3,67636 | 3,66834 | 15,12 % | 3,66815 |
| 1.730 Zellen, 32.000 Synapsen | 3,59223 | 3,61617 | 3,58292 | 3,59711 | 14,66 % | 3,59574 |
| 526 Zellen, 32.000 Synapsen, Rückkopplung angepasst | 3,45881 | 3,47710 | 3,44987 | **3,46193** | **16,68 %** | 3,46200 |
| Bigramm, eine deterministische Schätzung | — | — | — | 3,58948 | 12,64 % | — |

Die neun Graphen lernen jeweils acht Durchläufe über 45.056 Zielübergänge. Das Bigramm zählt diese Daten einmal. Die drei Trainingsstarts nutzen dieselben Teststellen. 5.637 richtige Entscheidungen unter 33.792 Vorhersagen des kleineren Graphen sind also Wiederholungen über dieselben 11.264 Stellen. Das Bigramm erzielt 1.424 Treffer.

Beim Abschalten neuer Spuren ändert sich die mittlere NLL des ausgewählten Graphen nur um etwa 0,00007. Der Vergleich liefert hier kaum Evidenz für einen Vorteil neuer Kurzzeitspuren. Die wiederkehrende Zellaktivität bleibt bei diesem Eingriff erhalten. Die drei Graphen unterscheiden sich auch in Größe und Kontaktzahl. Aus dem Bestätigungstest lässt sich kein isolierter Vorteil einer bestimmten Neuronenzahl ableiten.

| Zellen | Mittlere Trainingszeit auf einem CPU-Kern | Maximaler RSS pro Prozess |
|---:|---:|---:|
| 1.000 | 433,50 s | 23.852 KiB |
| 1.730 | 825,85 s | 35.336 KiB |
| 526 | 708,16 s | 34.240 KiB |

Die Läufe teilten sich die Maschine mit weiteren Messungen. Die neun eingefrorenen Graphen einschließlich BPE-Vokabular werden separat erzeugt. [Messwerte](direct-balance-test.tsv) · [Unigramm und Bigramm](direct-balance-frequencies.tsv) · [Auswahl und Prüfung](tools/direct_balance.py)

~~~bash
d=docs/benchmarks
python3 -B "$d/tools/direct_balance.py" --jobs 5 --confirm "$d/direct-balance-validation.tsv" --export-dir /tmp/new-balance
python3 -B "$d/tools/direct_balance.py" --report "$d/direct-balance-test.tsv" --confirm "$d/direct-balance-validation.tsv" --frequencies "$d/direct-balance-frequencies.tsv"
~~~
