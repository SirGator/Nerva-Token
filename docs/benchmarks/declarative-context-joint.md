# Gemeinsam trainierte deklarative Kontextvarianten

Der Kopierbenchmark trainiert jede Architektur mit ihrem Kontext
und wertet sie anschließend über die deklarative CPU-Ausführung
aus. Er ergänzt die [Inferenzablation](declarative-context-ablation.md)
mit fest zugeschalteten Speichern. Pro Seed und Verzögerung starten
alle vier Varianten aus demselben Modellcheckpoint und sehen
dieselben 20 Batch-Updates sowie dieselben Zielpositionen.

```bash
cargo run --release --locked --example memory_copy -- --declarative-context-joint
```

Der Datensatz und das Kontextbudget stimmen mit der Inferenzablation
überein. Fünf Seeds, drei Verzögerungen und disjunkte Splits mit
54 Trainings-, 12 Validierungs- und 15 Testsequenzen ergeben 120
Ergebniszeilen. Jeder Zusatzspeicher belegt 32 FP32-Kontextwerte.
Die Anzahl gezählter Modellparameter beträgt 202 für Backbone und
Fenster-Attention, 203 für assoziatives Gedächtnis und 206 für
State-Space. Fenster-Attention benutzt feste Q/K/V-Projektionen
und keinen lernbaren Positionsbias. Die Retentionen der beiden
rekurrenten Kontextvarianten werden per SGD aktualisiert.

Ein Release-Lauf unter Linux auf einem Ryzen 9 7900X erfasst
Trainingszeit und die Inferenzzeit des vollständigen Testsplits
einschließlich Planaufbau. Je Split wird einmal aufgewärmt und
fünfmal gemessen. Die Wiederholung des gesamten Experiments
prüft die Reproduzierbarkeit der Qualitätsmetriken.

| Verzögerung | Kontext | Testverlust | Testtreffer | Training ms | Inferenz ms |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 0 | backbone | 1,128374 | 26,33 % | 102,257 | 0,531 |
| 0 | state-space | 1,132769 | 27,33 % | 105,480 | 0,555 |
| 0 | associative | 1,131796 | 26,00 % | 111,345 | 0,576 |
| 0 | attention | 1,126986 | 25,67 % | 102,779 | 0,581 |
| 16 | backbone | 1,129201 | 25,67 % | 313,185 | 1,579 |
| 16 | state-space | 1,128985 | 27,67 % | 316,026 | 1,652 |
| 16 | associative | 1,133017 | 26,00 % | 334,252 | 1,727 |
| 16 | attention | 1,128882 | 26,00 % | 310,775 | 1,730 |
| 64 | backbone | 1,129201 | 25,67 % | 947,276 | 4,744 |
| 64 | state-space | 1,129123 | 27,33 % | 956,512 | 4,951 |
| 64 | associative | 1,132876 | 26,00 % | 999,534 | 5,151 |
| 64 | attention | 1,128882 | 26,00 % | 1009,963 | 5,162 |

Die Tabelle zeigt Mittelwerte für Verlust und Trefferquote sowie
Mediane für Laufzeiten über fünf Seeds. Beide vollständigen Läufe
lieferten dieselben Qualitätswerte. Der Backbone allein reproduzierte
die Ergebnisse der vorherigen Ablation. State-Space erreichte in
allen drei Verzögerungsgruppen die höchste mittlere Trefferquote,
während dichte Fenster-Attention dort jeweils den kleinsten
mittleren Verlust hatte. Die absoluten Trefferquoten blieben
zwischen 25,67 und 27,67 Prozent. Der geringe Abstand bei
Testverlust und Trefferquote belegt keinen allgemeinen Vorteil
für eine der Architekturen.

[Rohdaten des zweiten Laufs](declarative-context-joint.csv)
