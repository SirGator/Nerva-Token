# Verbessert ein größerer Abstand der Eingabemuster die Antworten?

Der [Einzelzellversuch](dialog-words-pulses.md) zeigt eine mögliche
Änderung um den Faktor 14,6. Im vollständigen Netz bricht dabei die
Leistung ein. `short` beantwortet nach dem Eingriff nur noch 22 von
288 passenden Fragen korrekt. Kein einziges Paar mit vertauschten
Endsilben gelingt. Im erfolgreicheren [späten Training](dialog-words-suffix.md)
geht die gelernte Unterscheidung beim gleichen Eingriff von 145 auf
0 Paare zurück.

## Eingriff bei gleichem sonstigem Netz

Die sechs Eingabeneuronen der kleingeschriebenen Silben entsprechen
bei jedem Netz genau den sechs Ports, die für die beiden Endsilben in
Betracht kommen. Die Prüfung identifiziert sie je Modell durch die
tatsächliche Kodierung der Namen. In einer frischen Modellkopie
entfallen ab Beginn der Eingabe die individuellen Abweichungen für
den Gedächtnisfaktor m, den Bias b oder beide. Dadurch gelten an diesen
sechs Stellen m = 0,3 bzw. b = 0. Die Änderung wirkt in der Definition
und der Frage. Alle Synapsen und die übrigen 160 Zellparametergruppen
bleiben auf ihren trainierten Werten. Die Zustände entwickeln sich frei.

| Training | Entfernte Abweichung | Passend | Paar mit Tausch | Zusätzlich alle drei Einzeländerungen | Geänderte Antworten /1.440 |
|---|---|---:|---:|---:|---:|
| `short` | keine | 288 | 0 | 0 | 0 |
| | m | 22 | 0 | 0 | 839 |
| | b | 288 | 0 | 0 | 576 |
| | beide | 288 | 0 | 0 | 576 |
| `default` | keine | 285 | 0 | 0 | 0 |
| | m | 288 | 0 | 0 | 251 |
| | b | 196 | 0 | 0 | 658 |
| | beide | 214 | 5 | 1 | 474 |
| `long` | keine | 288 | 0 | 0 | 0 |
| | m | 164 | 1 | 1 | 248 |
| | b | 288 | 0 | 0 | 0 |
| | beide | 171 | 0 | 0 | 231 |
| `finish` | keine | 280 | 145 | 59 | 0 |
| | m | 237 | 0 | 0 | 433 |
| | b | 178 | 1 | 0 | 847 |
| | beide | 122 | 0 | 0 | 823 |
| `shuffle` | keine | 277 | 1 | 0 | 0 |
| | m | 279 | 2 | 1 | 60 |
| | b | 278 | 0 | 0 | 144 |
| | beide | 286 | 1 | 0 | 87 |

Je 288 Fälle aus drei Entwicklungsstarts, 48 zurückgehaltenen
Namensformen und zwei Tierarten. Bei identischer Frage müssen
zunächst die passende Definition und die mit vertauschten letzten
Silben richtig beantwortet werden. Die strengste Spalte verlangt
zusätzlich die drei Einzeländerungen. Alle Antworten sind freie
Zwei-Token-Ausgaben inklusive Punkt. Die Kontrollen stammen aus den
validierten Archiven derselben 15 Graphen. Diese Intervention zeigt
die Abhängigkeit von den gelernten Werten. Sie verändert auch die
absolute Aktivität und isoliert daher keinen reinen Zeiteffekt.
Ein von Beginn an beschränktes Training ist eine eigene Frage.

## Reproduktion

[45 Eingriffe](dialog-words/input-ablation.json.gz) ·
[Ausgangsnetze A](dialog-words/kinetics.json.gz) ·
[Ausgangsnetze B](dialog-words/suffix.json.gz)

~~~sh
p=docs/benchmarks/tools/dialog_word_input_ablation.py
root=docs/benchmarks/dialog-words
python3 -B "$p" "$root" "$root/input-ablation.json.gz"
~~~

Mit `--root VERZEICHNIS --binary PROGRAMM` und einem freien Dateinamen
für die Ausgabe werden die archivierten Graphen unter `kinetics`
und `suffix` nach Kontrolle der Modellsummen erneut gemessen.
21.600 Fragen, 26,19 CPU-s, höchster RSS 127.516 KiB. Kein
Trainingsupdate.
