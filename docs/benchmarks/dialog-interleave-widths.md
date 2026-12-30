# GPU-Training mit 8 bis 64 parallelen Verläufen

Auf der RTX 3060 blieben die Lernkurven und der fertige Graph in jeder
der vier Gruppengrößen gleich, als die GPU die Zustände der jeweils
gleichen Synapse benachbart ablegte. Am meisten Zeit sparte das bei
64 unabhängigen Fragen. Bei acht langen Dialogen waren die Vorteile
kleiner. Das ist eine Laufzeitmessung unter weiterer GPU-Last.

## Vom ersten Schritt bis zum Export

Der [Trainingsvergleich](tools/dialog_interleave.py) verwendet dieselben
512 deutschen Python-Übungen aus dem [Versuch mit 32 Fragen](dialog-interleave.md).
Ein Update verarbeitet 64 Fragen, vier Epochen ergeben 32 Updates in
Entwicklung, Stabilisierung und Feinanpassung. Innerhalb eines Updates
werden 1, 2, 4 oder 8 Fragen ohne Zustandsreset zu einem Verlauf
verbunden. Die Anzahl dieser Verläufe bestimmt die Breite der
Aufzeichnung. `--cuda-pad 1024` erlaubt das gemeinsame Verarbeiten bis
zu dieser Längendifferenz. Der längste Verlauf bestimmt den Platzbedarf.

Jede Zeile enthält zwei Aufrufe je Einstellung in der Reihenfolge
Referenz, gemeinsam, gemeinsam, Referenz. Die Zeiten sind die Mediane
der Prozessdauer in Sekunden. Der Speicherwert ist das höchste
beobachtete Stichprobenmaximum des jeweiligen GPU-Prozesses in MiB.

| Parallele Verläufe | Fragen je Verlauf | Referenz | Gemeinsam | Faktor | GPU Referenz / gemeinsam |
|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 31,86 | 9,29 | 3,43 | 810 / 810 |
| 32 | 2 | 14,56 | 9,54 | 1,53 | 714 / 650 |
| 16 | 4 | 18,84 | 16,32 | 1,15 | 586 / 618 |
| 8 | 8 | 23,84 | 20,84 | 1,14 | 458 / 490 |

Für jede Zeile stimmen alle 16 protokollierten Lernstände bis auf die
Zeitangabe und der SHA-256 des Exports in allen vier Aufrufen überein.
Die Zahl der Übergänge steigt von 81.084 auf 82.876 durch die Verbindungen
zwischen Fragen. Alle Läufe haben 12.932 Antwortziele, zuletzt 1.196
Neuronen und 47.074 Synapsen. Zwischen den Zeilen entstehen verschiedene
Modelle. Aus den Zeiten folgt keine Empfehlung zur Länge des Dialogs.

Der größte gemessene Prozess-RSS lag bei 401.216 KiB. Bei 64 Verläufen
brauchte die Referenz 38,63 und 25,09 Sekunden. Bei 16 Verläufen
brauchte sie 15,07 und 22,60 Sekunden. Auch ein zweites Training
nutzte die GPU. Die Stichprobe ist klein und die Faktoren sind
keine geräteunabhängigen Beschleunigungswerte.

## Welcher Teil der Berechnung profitiert?

Für die Einzelmessung dient der eingefrorene [Graph `mix`](dialog-identifier-compound.md)
mit 1.220 Neuronen und 47.620 Synapsen. Grundlage sind die mittleren
Beispiele nach stabiler Sortierung seiner Übungsdatei nach Länge. Alle
haben hier 42 Perioden zu zwei Schritten. Der [Profilmodus](../../examples/neural_dialog/profile.rs)
benutzt synthetische Ausgangsableitungen. Er prüft vor der Zeitmessung
die Beobachtungen, Zellzustände, Ursprünge der Freigaben, Endspuren,
Gradienten und bei Oja auch die lokal geänderten Gewichte. Die Hashes
in den Tabellen beziehen sich auf diese Vorprüfung. Sie stimmen auch
zwischen den vier Implementierungen bei gleichem Batch und gleicher
Lernregel überein.

Die ersten drei Messreihen mit je acht Durchgängen dienten der Auswahl
der Zahl kooperierender Threads pro Verlauf und Zeile. Bei acht Verläufen
brauchte ein einzelner Thread mit Oja 91,59 ms gegenüber 68,45 ms in
der Referenz. Vier Threads ergaben 61,27 ms, acht ergaben 58,30 ms.
Bei 32 Verläufen erhöhte ein zweiter Thread die Zeit von rund 146 auf
161 ms. Die [gewählte Variante](https://github.com/SirGator/NERVA/blob/966a514/docs/research/cuda-activity.md)
behält die Reihenfolge der Rechenschritte je Synapse bei. Die
[mathematische Eigenschaft](https://github.com/SirGator/NERVA_Math/blob/8c658f6/docs/interleaved.md)
setzt diese Reihenfolge voraus.

Erneute Messung mit zwölf Durchgängen pro Größe, rotierender Reihenfolge
und Median der Summe von Vorwärts- und Rückwärtsrechnung in Millisekunden.

| Breite | Threads je Verlauf und Zeile | Ohne Oja, Referenz | Ohne Oja, gemeinsam | Mit Oja, Referenz | Mit Oja, gemeinsam |
|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 57,75 | 49,77 | 69,21 | 59,77 |
| 16 | 4 | 101,84 | 72,22 | 118,50 | 95,76 |
| 32 | 1 | 193,01 | 111,25 | 226,02 | 144,80 |
| 64 | 1 | 737,43 | 174,17 | 800,84 | 240,53 |

## Nachprüfung

Die [Einzelmessungen](dialog-interleave/widths) heißen `widths` für
1/1/1/1, `rows` für 4/2/1/1, `double` für 8/4/2/1 und `selected`
für 8/4/1/1 Threads bei Breite 8/16/32/64. Das [Trainingsarchiv](dialog-interleave/dialogs.json.gz)
enthält Messwerte und Konfigurationen aller 16 Prozesse.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_profile.py dialog-interleave/widths/*.tsv
python3 -B tools/dialog_interleave.py dialog-interleave/dialogs.json.gz
python3 -B -m unittest discover -s tools -p test_dialog_interleave.py
~~~

Für eine eigene Messung im Repository-Stamm mit der aktuellen
Framework-Version und dem bestehenden `mix`-Verzeichnis in `$MIX` gelten
folgende Aufrufe. Die beiden Zielpfade für das Training müssen neu sein.

~~~sh
cargo build --release --locked --example neural_dialog --features checkpoint,cuda
exe=target/release/examples/neural_dialog
for b in 16 32 8 64; do
  "$exe" --device 0 profile "$MIX"/*.nvt "$MIX/train.tsv" 12 "$b" > "target/b$b.tsv"
done
python3 -B docs/benchmarks/tools/dialog_interleave.py target/dialogs.json.gz \
  --binary "$exe" --train target/dialogs --plan dialogs
~~~
