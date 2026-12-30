# Wann wirkt sich das erste Zeichen auf das zweite aus?

Sechs Netze lernten mit unterschiedlichen Ausgabezeiten an denselben
deutschen Python-Aufgaben. **Keines** löste am Ende eines der 256 neuen
Paare in beiden Reihenfolgen. Selbst unter den 1 344 Trainingspaaren
gelang kein vollständiges Paar. Bei zwei zusätzlichen Takten zwischen
Antwortzeichen stieg die Zahl korrekter Einzelausdrücke von 35 auf
42 von 512. Mit einem zusätzlichen Takt sank sie auf 16. Diese Pilotwerte
stammen jeweils aus demselben Start 16464.

## Zeitplan und Aufgaben

`T` bezeichnet die Zahl der Reiztakte jedes Tokens, `W` die stillen
Takte vor dem ersten Antworttoken und `Y` die stillen Takte nach
jedem zurückgeführten Antworttoken. Die zweite Entscheidung sieht
`T + Y` weitere Rechenschritte. Die Wirkung von `Y` lässt sich bei
gemeinsamem `T,W` vergleichen. Bei geändertem `T` ändert sich auch die
gesamte Verarbeitung der Frage.

Alle Läufe folgen `full` der [Präfixstudie](dialog-lexicon-prefix.md)
mit den vollen Antworten, 514 festen Eingangs- und 514 festen
Ausgangsneuronen. Über 18 Epochen erhalten sie je 145 152 Beispiele,
5 805 756 Übergänge, 963 486 Ziel-IDs und 4 536 Updates. Danach sind es
1 220 Neuronen und 47 620 Verbindungen. Die drei Phasen verwenden dieselben
Budgets für Wachstum, Verbindungsbildung und Abbau. Die Rechenzeit variiert.

| T,W,Y | Takte ohne Padding | Training korrekt / 2 688 | Namensanfang neu / 512 | Ausdruck neu / 512 | Gemeinsame Aufgaben / 160 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2,0,0 Referenz | 11 611 512 | 247 | 35 | 35 | 81 |
| 2,0,1 | 12 429 846 | 256 | 17 | 16 | 84 |
| 2,0,2 | 13 248 180 | 402 | 43 | 42 | 90 |
| 2,1,1 | 12 574 998 | 224 | 29 | 27 | 80 |
| 1,2,0 | 6 096 060 | 258 | 18 | 14 | 76 |
| 1,2,2 | 7 732 728 | 386 | 22 | 15 | 73 |
| 1,1,2 | 7 587 576 | 343 | 26 | 21 | 77 |

Alle Werte beziehen sich auf die freie Ausgabe. Schon für den korrekten
Namensanfang in beiden Richtungen bleiben die Paarzahlen bei **null**.
Dasselbe gilt bei den Zwischenmessungen nach 6 und 12 Epochen. Die
gemeinsamen 160 Aufgaben sind wiederholt benutzte Entwicklungsfragen.

## Direkter Test der Rückkopplung

Wie in der [ursprünglichen Intervention](dialog-identifier-feedback.md)
enthalten die 224 auswertbaren Paare jeweils zwei verschiedene, in
beiden Richtungen einzeln kodierte Buchstaben. Bei gleicher Frage wird
das erste Antwortzeichen versuchsweise auf den einen beziehungsweise
den anderen Buchstaben gesetzt. In allen 2 688 Vergleichen sind sämtliche
514 Ausgabewerte über die ersten beiden Takte gleich. Ab Takt drei
ändert sich mindestens ein Wert in jedem Vergleich.

Für die erste Stelle zählen positive Kontextwirkung `C1` und Gewinn
beider Richtungen gegen das ganze Vokabular. Für die zweite Stelle
zählen wir analog `C2`, die Wiederholungstendenz `R` und die gemeinsame
Verschiebung `B` aus der [formalen Bedingung](https://github.com/SirGator/NERVA_Math/blob/33154c4/docs/token-return.md).
Jede Spalte zählt Paare zum tatsächlichen Zeitpunkt der Entscheidung.
Die letzte Spalte setzt den korrekten ersten Buchstaben voraus.

| T,W,Y | C1 > 0 | Erste beide richtig | C2 > 0 | R > 0 | C2 > R | C2 > R + abs(B) | Zweite beide richtig |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,0,1 | 19 | 1 | 203 | 187 | 124 | 3 | 3 |
| 2,0,2 | 38 | 2 | 189 | 105 | 152 | 26 | 21 |
| 2,1,1 | 28 | 0 | 193 | 208 | 83 | 7 | 6 |
| 1,2,0 | 16 | 1 | 210 | 0 | 210 | 27 | 27 |
| 1,2,2 | 40 | 0 | 207 | 214 | 64 | 1 | 1 |
| 1,1,2 | 48 | 0 | 204 | 201 | 75 | 3 | 3 |

Bei `1,2,0` kann die erste Ausgabe die zweite noch gar nicht beeinflussen.
Trotzdem wären unter Vorgabe des richtigen ersten Zeichens 27 zweite
Paare richtig. Die Schwierigkeiten beginnen schon beim ersten Zeichen.
Ein gezielter [Vergleich der Antwortanfänge](dialog-lexicon-contrast-plan.md)
soll die Wirkung des vorherigen Namens auf diese Stelle trainieren.

## Ressourcen und Prüfung

| T,W,Y | Training s | Max. RSS KiB | Beobachtetes GPU-Maximum MiB |
| --- | ---: | ---: | ---: |
| 2,0,1 | 393,75 | 379 672 | 554 |
| 2,0,2 | 401,91 | 380 344 | 490 |
| 2,1,1 | 396,11 | 377 580 | 554 |
| 1,2,0 | 201,77 | 352 204 | 330 |
| 1,2,2 | 262,82 | 356 184 | 426 |
| 1,1,2 | 255,40 | 354 708 | 426 |

Die Zeiten sind Laufzeiten der abgeschlossenen Trainingsprozesse bei
mitbenutztem Rechner. Der erste Versuch für `2,0,2` endete vorzeitig.
Die einzige vollständige Protokollzeile nach Update 284 stimmte beim
Neustart bis auf die Laufzeit überein. Das Teilstück zählt weder als
weiterer Start noch zur Zeit des vollständigen Trainings. Die letzte
GPU-Auswertung überschnitt sich zeitweise mit dem Folgetraining.

Die neuronale CPU-Gegenprobe reproduzierte alle 2 688 ersten Entscheidungen
und alle 2 591 überprüfbaren zweiten der CUDA-Ausgabe. Für Letztere muss
das tatsächlich ausgegebene erste Zeichen einem der beiden Versuchszweige
entsprechen. Die sechs Gegenproben benötigten zusammen 65,37 CPU-Sekunden
und maximal 48 024 KiB RSS je Prozess.

~~~sh
cd docs/benchmarks
for f in dialog-lexicon/emit-*.json.gz
do
  python3 -B tools/dialog_identifier_prefix.py "$f"
done
python3 -B tools/dialog_identifier_feedback.py dialog-lexicon/output-time.json.gz --timed
~~~

Für eigenes Training das erste Werkzeug mit `--arm full --seed 16464`,
`--ticks T --response-wait W --output-wait Y`, `--binary PFAD` und
`--train FRISCHER_ORDNER` verwenden. Die Ordner- und Dateinamen der
sechs Konfigurationen stehen im Feld `TIMED` des zweiten Werkzeugs.
Zum erneuten Messen dort `--root ELTERNORDNER --binary PFAD` und einen
neuen Archivnamen neben den Trainingsarchiven wählen.
