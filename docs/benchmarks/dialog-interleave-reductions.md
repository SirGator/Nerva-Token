# Welche Übertragungen lassen sich beim Lernen einsparen?

In 18 vollständigen kurzen Trainingsläufen stimmen alle 16 protokollierten
Messpunkte bis auf die Zeitangabe und die exportierten Modelle bitgenau
überein. Das gilt auch im Vergleich zum [früheren Graphen](dialog-interleave-widths.md).
Die neue Summe auf der GPU verringert den Datentransfer. Der gemessene
Zeitvorteil bleibt unter paralleler Last klein.

## Drei Implementierungen auf derselben RTX 3060

`host` ist das [Framework vor der Änderung](https://github.com/SirGator/NERVA/commit/966a514).
`device` verwendet [4f2a8de](https://github.com/SirGator/NERVA/commit/4f2a8de).
Bei `--cuda-interleave` summiert ein Thread die Gradienten einer Kante in
derselben Reihenfolge mit denselben Gruppengrenzen. Die Ergebnisse passen
in den gerade frei gewordenen Puffer für Ableitungen der Kurzzeitspuren.
Für `m` Synapsen und `B` parallele Folgen in `G` Gruppen sinkt die
Rückübertragung dieses Puffers von `4 m B` auf `4 m G` Bytes, dazu kommen
`4 G` Bytes für die Gruppengrenzen zur GPU. Bei 47.620 Synapsen und 64
gleich langen Beispielen sind es 190.480 anstelle von 12.190.720 Bytes
zur CPU. Der Faktor hängt von den Längen der einzelnen Fragen ab.

Der [Versuchscode](dialog-interleave/oja-panel.patch.gz) für `panel`
ergänzt `device`. Er berechnet die lokale Signalstärke einer sendenden
Zelle für ihren ganzen Zeitschritt einmal und legt die Zwischenwerte
für alle ausgehenden Kanten in derselben Reihenfolge bereit. Zwei
temporäre FP32-Felder zu je höchstens `B m` Einträgen passen in das
Speicherbudget für die späteren Ableitungen. Bei langen Aufzeichnungen
bleibt der ursprüngliche Durchlauf erhalten. Die Oja-Summe bleibt in
FP64 und folgt derselben zeitlichen Reihenfolge. Der zusätzliche Code
bleibt wegen des geringen gemessenen Nutzens außerhalb des Frameworks.

## Ergebnis

Alle sechs Reihenfolgen der drei Varianten einmal. Je Lauf 512 deutsche
Aufgaben über vier Epochen, 64 Fragen je Update, insgesamt 32 Updates,
81.084 Übergänge und 12.932 Zielereignisse. 1.196 Neuronen und 47.074
Synapsen nach Entwicklung, Stabilisierung und Feinanpassung. Die
Laufzeitspalten enthalten Mediane über sechs Aufrufe, der Speicher
jeweils das Maximum. Die GPU-Angabe basiert auf Prozessstichproben.
Weitere CPU- und GPU-Prozesse liefen parallel.

| Variante | Training intern in s | Gesamter Prozess in s | CPU-Sekunden zusammen | RAM in KiB | GPU in MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `host` | 14,023 | 14,277 | 75,89 | 398.524 | 842 |
| `device` | 13,715 | 14,274 | 75,34 | 400.156 | 842 |
| `panel` | 13,694 | 14,251 | 75,33 | 402.612 | 842 |

Während des Trainings spart `device` im Median rund 0,31 Sekunden
gegenüber `host`. Bei der gesamten Prozessdauer liegen die Mediane nur
0,003 Sekunden auseinander. Die Zeitmessung des umgebenden Programms
enthält auch die Abfrage der GPU-Ressourcen. Für `panel` gegenüber
`device` beträgt der Unterschied innerhalb des Trainings rund 0,02
Sekunden. Mit dieser Stichprobe ist kein verlässlicher Vorteil bei
der Gesamtlaufzeit belegt.

## Zusätzliche Kontrollen

Für die [32 Einzelmessreihen](dialog-interleave/reduction-profiles.json.gz)
verwendeten wir wie im [Vergleich der Breiten](dialog-interleave-widths.md)
den Graphen `mix` mit 1.220 Neuronen, 47.620 Synapsen, 42 Zeitabschnitten
und zwei Takten je Abschnitt. Für jeden Wechsel der Implementierung
galt die Reihenfolge A, B, B, A mit je acht Rotationen der vier
Kombinationen aus Anordnung und Oja-Lernen. Die Prüfsummen des Vorabtests
stimmen je Breite und Lernregel in allen Versionen überein. Die Dauer
schwankte auch bei identischem Referenzpfad stark. Bei Breite 64 und
Oja betrug der Median der beiden Laufmediane des unveränderten
Referenzpfads 646,65 bzw. 751,20 ms im ersten Vergleich. Aus diesen
Zeitwerten leiten wir keine Beschleunigung ab.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_interleave_reductions.py" "$d/dialog-interleave/reductions.json.gz"
python3 -B "$d/tools/dialog_interleave_reductions.py" "$d/dialog-interleave/reduction-profiles.json.gz" --profiles
# Für jede Framework-Fassung ein eigenes ausführbares Beispiel sichern.
# Für den dritten Lauf den Patch im Framework auf 4f2a8de anwenden.
gzip -dc "$d/dialog-interleave/oja-panel.patch.gz" | git -C ../NERVA apply --check
python3 -B "$d/tools/dialog_interleave_reductions.py" work/new.json.gz \
  --binary "$HOST_EXE" "$DEVICE_EXE" "$PANEL_EXE" --train work/reductions
~~~

Verwendeter Token-Code für die drei Ausführungen wie im Vergleich
`0bf01a0`. Der Prüfcode kontrolliert unterschiedliche Build-Prüfsummen,
den Ablauf jeder Variante und die Identität des fertigen Graphen.

[Messdaten](dialog-interleave/reductions.json.gz) · [Auswertung](tools/dialog_interleave_reductions.py) · [Tests](tools/test_dialog_interleave_reductions.py)
