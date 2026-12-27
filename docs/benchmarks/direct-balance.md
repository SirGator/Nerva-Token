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
