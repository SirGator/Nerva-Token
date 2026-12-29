# Welche Zeitinformation liegt am Eingang noch vor?

In der [Variation der Zelldynamik](dialog-words-kinetics.md) war die
Unterscheidbarkeit am Eingang nach dem Lernen teilweise entgegen der
Erwartung gesunken. Bei `short` (Startwert −1) verringert der
gelernte Gedächtnisfaktor den medianen Abstand beim Tausch der letzten
beiden Silben von 0,02162 auf 0,00148. Bei `default` (−4) steigt er
von 0,00401 auf 0,00725. Für die beobachtete Differenz genügt die
Dynamik der Eingabezellen.

## Vorhersage ohne Anpassung an die Daten

Bei `Ein Zaluko` ergibt die Zerlegung `Ein`, Leerzeichen, `Za`,
`lu` und `ko`. Für `Ein Zakolu` sind nur die letzten beiden
Positionen vertauscht. Die sechs Kleinbuchstaben-Silben haben keine
eingehende Kante. Daher sieht jede der beiden betroffenen Zellen
zunächst drei Tokenperioden lang keinen Strom. Dann bekommt sie einen
Puls zur ersten oder zweiten der beiden Endsilben. Stille ist hier
der Eingangsstrom null, der gelernte Bias wirkt weiter.

Für die zwei Silben i und j sei $g_k$ die Differenz der Endwerte
zwischen spätem und frühem Puls. Alle übrigen Eingabezellen haben
denselben Verlauf. Der vorhergesagte Abstand lautet

$$D = \sqrt{(g_i^2 + g_j^2) / 67}.$$

Der [CPU-Test](../../examples/neural_dialog/input_pulse.rs) vergleicht
Einzelzelle und vollständigen Strom bei einem, zwei und drei Takten mit
individuellem Bias, Gedächtnis, Update-Gate und langsamem Zustand.
Danach stimmen **6.912 von 6.912** vorausberechneten RMS-Abständen
bei den Endmodellen auf 0,00000002 absolut mit den separat erfassten
Zuständen überein. 72 Messreihen aus drei Versuchen, je 96
Vergleiche, zum Teil identische Referenznetze und wiederholte
Silbenpaare. Das ist eine Funktionsprüfung. Die Fälle liefern keine
6.912 unabhängigen Bestätigungen.

## Gezielter Austausch einzelner Zellparameter

Je 18 Zellen pro Zeile aus drei Starts. Die ersten beiden Zahlen
sind Mediane über die sechs Endsilben der drei Graphen, die vier
letzten Mediane über jeweils 288 Namensvergleiche. `m` ist ein
Faktor vor der Aktivierungsfunktion. Er kann größer als eins sein.
Ein negatives $g$ bedeutet stärkere Antwort auf den früheren Puls.

| Versuch | m | Bias | g < 0 | Wie gelernt | m = 0,3 | Bias = 0 | Beides |
|---|---:|---:|---:|---:|---:|---:|---:|
| `short` | 1,091 | −0,103 | 18 | 0,00148 | 0,02162 | 0,00236 | 0,01900 |
| `medium` | 1,072 | −0,111 | 18 | 0,00341 | 0,01282 | 0,00147 | 0,01059 |
| `default` | 0,298 | −0,144 | 8 | 0,00725 | 0,00401 | 0,00232 | 0,00287 |
| `long` | −0,093 | 0,007 | 0 | 0,00099 | 0,00066 | 0,00101 | 0,00065 |
| `suffix / finish` | 0,476 | −0,174 | 9 | 0,00907 | 0,00442 | 0,00263 | 0,00288 |
| `suffix / shuffle` | 0,264 | −0,184 | 1 | 0,00525 | 0,00477 | 0,00315 | 0,00297 |

Die vier Vergleiche behalten das jeweils gelernte gemeinsame Gate.
Bei `short` zeigen bereits nach der ersten Epoche 18/18 Zellen die
umgekehrte zeitliche Reaktion. Auch `two` der Kinetikreihe zeigt
diese Umkehrung in allen 18 Zellen. Die Richtung der Änderung hängt
von der Kombination der Zellparameter ab. Der Abstand allein sagt
wenig über die endgültige Entscheidung aus. Die folgenden Fragen
betreffen die Folgen einer Änderung im gesamten Netz und das Lernen
unter veränderten Bedingungen.

## Reproduktion

[Übungsreihenfolge](dialog-words/word-order-pulses.json.gz) ·
[Zellparameter](dialog-words/kinetics-pulses.json.gz) ·
[Gezieltes Üben](dialog-words/suffix-pulses.json.gz)

~~~sh
root=docs/benchmarks/dialog-words
for a in word-order kinetics suffix
do
  python3 -B docs/benchmarks/tools/dialog_word_pulses.py \
    "$root/$a.json.gz" "$root/$a-pulses.json.gz" --paths "$root/$a-paths.json.gz"
done
~~~

Für eine eigene Messung einen freien zweiten Dateinamen und
`--root TRAININGSORDNER --binary target/release/examples/neural_dialog`
angeben. Das Verfahren prüft die Modellsummen aller vier Zeitpunkte.
Messkosten der 288 CPU-Prozesse zusammen 1,43 CPU-s, höchster RSS
77.028 KiB. Der Test fügt dem produktiven Graphen keinen Zustand hinzu.
