# Stärke des Zell-Gates, Größe des Kerns und Kontaktgrad

Diese explorative Suche verwendet weiterhin nur Startwerte
16465–16469 und die erste Paaraufteilung. Pro Bedingung fünf Netze,
je 2.040 Updates, 24.480 Ziele in 72.000 Eingaben und 288.000
neuronalen Schritten. Vierergruppen, alle neun eingeübten Paare in
beiden Richtungen. Ausgaben konkurrieren immer über alle acht Ports.
Die [getrennte Prüfung](dialog-roles-density-protocol.md) folgt nach
der Wahl der Einstellungen.

## Die ersten Werte des Zell-Gates

Die Kandidatenaktivität ersetzt einen Anteil der bisherigen
Zellaktivität. Der Anteil ist die logistische Funktion von
R mal vorheriger Aktivität plus I mal Eingangsstrom plus b.
Alle drei Koeffizienten lernen gemeinsam mit den übrigen Parametern.
Die [Ausgangseinstellung](dialog-roles-timing.md) hat M = 0,3 an
Kernzellen und Ports, vier Schritte, R = −1, I = 4 und b = −0,5.
Der beste gefundene Start (R = −4, I = 8, b = −0,5) liefert 18
von 30 vollständigen Paaren. Jeder Punkt steht für einen eigenen
Lauf ab Initialisierung. M ist bei den letzten drei Einstellungen
nur im Kern geändert.

| M | R | I | b | bekannt /180 | neu /120 | vier /30 | erste /60 | erhalten /60 | CPU s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,3 | -4 | 0 | -2 | 123 | 42 | 0 | 60 | 42 | 10,05 |
| 0,3 | -4 | 0 | -0,5 | 180 | 80 | 7 | 60 | 56 | 11,23 |
| 0,3 | -4 | 0 | 1 | 180 | 77 | 1 | 60 | 58 | 11,68 |
| 0,3 | -4 | 4 | -2 | 180 | 75 | 4 | 60 | 58 | 10,61 |
| 0,3 | -4 | 4 | -0,5 | 180 | 87 | 8 | 60 | 60 | 11,33 |
| 0,3 | -4 | 4 | 1 | 180 | 84 | 6 | 60 | 58 | 11,94 |
| 0,3 | -4 | 8 | -2 | 180 | 82 | 6 | 60 | 56 | 10,75 |
| 0,3 | -4 | 8 | -0,5 | 180 | 105 | 18 | 60 | 60 | 11,75 |
| 0,3 | -4 | 8 | 1 | 180 | 89 | 9 | 60 | 58 | 11,98 |
| 0,3 | -1 | 0 | -2 | 116 | 36 | 0 | 60 | 51 | 10,11 |
| 0,3 | -1 | 0 | -0,5 | 180 | 68 | 0 | 60 | 60 | 11,25 |
| 0,3 | -1 | 0 | 1 | 180 | 80 | 4 | 60 | 59 | 11,40 |
| 0,3 | -1 | 4 | -2 | 180 | 72 | 2 | 60 | 54 | 10,56 |
| 0,3 | -1 | 4 | -0,5 | 180 | 98 | 15 | 60 | 60 | 11,72 |
| 0,3 | -1 | 4 | 1 | 180 | 78 | 3 | 59 | 49 | 11,78 |
| 0,3 | -1 | 8 | -2 | 180 | 81 | 5 | 60 | 56 | 11,32 |
| 0,3 | -1 | 8 | -0,5 | 180 | 94 | 11 | 60 | 60 | 11,79 |
| 0,3 | -1 | 8 | 1 | 180 | 79 | 3 | 59 | 48 | 11,83 |
| 0,3 | 2 | 0 | -2 | 132 | 57 | 0 | 60 | 58 | 10,38 |
| 0,3 | 2 | 0 | -0,5 | 180 | 65 | 0 | 60 | 60 | 11,53 |
| 0,3 | 2 | 0 | 1 | 180 | 75 | 5 | 59 | 51 | 11,55 |
| 0,3 | 2 | 4 | -2 | 180 | 79 | 3 | 60 | 59 | 11,15 |
| 0,3 | 2 | 4 | -0,5 | 180 | 85 | 10 | 60 | 60 | 11,93 |
| 0,3 | 2 | 4 | 1 | 180 | 79 | 5 | 58 | 37 | 11,88 |
| 0,3 | 2 | 8 | -2 | 180 | 94 | 10 | 60 | 59 | 11,49 |
| 0,3 | 2 | 8 | -0,5 | 180 | 91 | 11 | 60 | 59 | 11,80 |
| 0,3 | 2 | 8 | 1 | 180 | 77 | 3 | 55 | 34 | 11,79 |
| 0 | -1 | 4 | -0,5 | 180 | 95 | 14 | 60 | 59 | 11,66 |
| 0,15 | -1 | 4 | -0,5 | 180 | 95 | 14 | 60 | 58 | 11,55 |
| 0,45 | -1 | 4 | -0,5 | 180 | 93 | 10 | 60 | 60 | 11,53 |

## Wo liegen die Kontakte?

Wir behalten den gewählten Start des Zell-Gates bei und variieren
Kernbreite n und Kontaktgrad k. Jede der acht Eingaben erreicht k
verschiedene Kernzellen. Der Budgetwert der Projektion zur Ausgabe
ist 8k. Hinzu kommen k/2 rekurrente Eingänge pro Kernzelle, aufgerundet,
und k/8 Rückkopplungen pro Ausgang, aufgerundet. Beim Wechsel der
Dichte ändern sich damit mehrere Projektionen und die anfängliche
Gewichtsskala. Hier wird noch keine einzelne Ursache isoliert.

| Kern | k | Kanten | bekannt /180 | neu /120 | vier /30 | erste /60 | erhalten /60 | CPU s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4 | 104 | 165 | 64 | 0 | 47 | 43 | 5,32 |
| 16 | 8 | 200 | 180 | 105 | 18 | 57 | 58 | 6,65 |
| 16 | 12 | 304 | 180 | 120 | 30 | 60 | 60 | 8,10 |
| 16 | 16 | 400 | 180 | 120 | 30 | 60 | 60 | 9,48 |
| 32 | 4 | 136 | 136 | 52 | 0 | 54 | 34 | 7,39 |
| 32 | 8 | 264 | 180 | 83 | 8 | 59 | 50 | 9,61 |
| 32 | 12 | 400 | 180 | 105 | 18 | 60 | 60 | 11,66 |
| 32 | 16 | 528 | 180 | 104 | 18 | 60 | 60 | 13,54 |
| 32 | 24 | 792 | 180 | 118 | 28 | 60 | 60 | 17,21 |
| 32 | 32 | 1056 | 180 | 119 | 29 | 60 | 60 | 20,76 |
| 64 | 4 | 200 | 104 | 59 | 0 | 48 | 39 | 11,64 |
| 64 | 8 | 392 | 180 | 74 | 3 | 59 | 51 | 15,22 |
| 64 | 12 | 592 | 180 | 90 | 9 | 60 | 58 | 18,25 |
| 64 | 16 | 784 | 180 | 91 | 10 | 60 | 60 | 21,25 |
| 64 | 24 | 1176 | 180 | 98 | 13 | 60 | 60 | 27,31 |
| 64 | 32 | 1568 | 180 | 96 | 10 | 60 | 60 | 33,09 |
| 128 | 4 | 328 | 99 | 47 | 0 | 36 | 32 | 20,04 |
| 128 | 8 | 648 | 175 | 70 | 3 | 59 | 46 | 25,80 |
| 128 | 12 | 976 | 180 | 65 | 1 | 60 | 45 | 31,34 |
| 128 | 16 | 1296 | 180 | 78 | 4 | 60 | 56 | 36,45 |
| 128 | 24 | 1944 | 180 | 88 | 6 | 60 | 59 | 47,28 |
| 128 | 32 | 2592 | 180 | 86 | 8 | 60 | 60 | 57,83 |

Der kleinere Graph mit k = 12 löst alle 30 Paare bei 304
Synapsen. Der ebenfalls fehlerfreie Lauf mit k = 16 braucht
mehr Kanten. Bei 32 Kernzellen steigt die Zahl gelöster Paare
von 18 bei k = 12 auf 28 bei k = 24. Ein größeres Netz bei
festem k bietet hier keinen allgemeinen Vorteil. Für jeden k ist
der Einfluss von zufälliger Überlappung, Anfangsgewichten und
den vier Einzelprojektionen weiter zu untersuchen.

Die 150 Läufe des [ersten Vergleichs](dialog-roles/gate.json.gz)
benötigten 341,32 CPU-Sekunden zusammen und maximal 89.116 KiB RSS
je Prozess. 600 Nachprüfungen der Exporte brauchten 4,11 CPU-Sekunden
und maximal 91.036 KiB. Für die 110 Läufe des
[zweiten Vergleichs](dialog-roles/size.json.gz) waren es 455,23
CPU-Sekunden, 71.340 KiB und für die 440 Nachprüfungen 5,20
CPU-Sekunden, 74.028 KiB. Über beide Suchen 112.320 generierte
Antworten mit maximalem Logit. Die Archive enthalten alle strikten
Entscheidungen, Gleichstände, Einzelabstände für die zurückgehaltenen
Paare, Startwerte und Prüfsummen. Die überlappenden Einstellungen
reproduzieren die Exporte beider Vorgänger bytegenau.

~~~sh
cargo build --locked --release --example neural_dialog --features checkpoint
for study in gate size
do
  python3 -B docs/benchmarks/tools/dialog_role_sweeps.py "docs/benchmarks/dialog-roles/$study.json.gz"
  python3 -B docs/benchmarks/tools/dialog_role_sweeps.py "/tmp/$study.json.gz" --study "$study" \
    --train "/tmp/train-$study" --binary target/release/examples/neural_dialog
done
~~~
