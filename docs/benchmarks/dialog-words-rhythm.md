# Welche Rolle spielt der genaue Zeitpunkt der Silben?

Bei [den 20 Paaren von Netzen](dialog-words-suffix-check.md) mit
gezielter später Übung erkennen die Netze 537 von 1.920 Vertauschungen
am ersten Ausgabezeichen. Schon ein zusätzlicher stiller Takt direkt
vor beiden Endsilben in der Definition reduziert die Zahl auf **41**.
Mit demselben Takt unmittelbar hinter den Endsilben gelingen **405**.
Kein Fall wird unter allen sieben Zeitbedingungen verlässlich gelöst.

## Relative Reihenfolge und gemeinsame Verschiebung

Der Versuchsaufbau ist durch die [zeitliche Verschiebung von
Reizmustern in einer Geruchsstudie mit Mäusen](https://pmc.ncbi.nlm.nih.gov/articles/PMC8237706/)
angeregt. Wir verwenden diese Kontrollidee nur zur Untersuchung des
trainierten Graphen. Ein Taktschritt in NERVA hat keine festgelegte
biologische Entsprechung.

Bei drei aufeinanderfolgenden Takten kann man `lu ko ·` mit `· lu ko` und
`ko lu ·` vergleichen. Das Zeichen `·` steht für einen stillen Takt. In den letzten beiden Fällen verschieben sich
beide Pulse gegenüber der ersten Folge um jeweils einen Takt.
Die Gesamtdauer, die Ports, die Reizstärke, die Zeit aller weiteren
Reize und die Anzahl der stillen Schritte sind identisch.
Beim Verschieben bleibt die Sollantwort erhalten. Beim Tausch wechselt
sie. Als zusätzliche Variante führen wir `lu · ko` aus.
Ein zweiter Durchgang verlegt den Eingriff von der Definition in die
Frage. Die Simulation verwendet `timeline` mit aktiven synaptischen
Spuren, zwei stillen Takten vor der Entscheidung und dem üblichen
direkten Ausgang. Kein weiteres Lernen.

Pro Start prüfen wir je 24 vertauschbare Namenspaare für Rabe und
Wolf in allen vier Kombinationen. Ein gelöstes Paar verlangt bei
fester Frage die passende und die unpassende Definition. Ein
Viererblock verlangt außerdem die umgekehrte Frage mit beiden
Definitionen. Ziel ist jeweils das erste Zeichen `2`, `4` oder `?`.
Die ursprünglichen 7.680 Entscheidungen beider Trainingsfolgen
stimmen mit dem ersten Token der freien Antworten überein.

| Stille | Spät, Einzelentscheidungen /3.840 | Spät, Paare /1.920 | Spät, Viererblöcke /960 | Gemischt, Paare /1.920 |
|---|---:|---:|---:|---:|
| Keine zusätzliche | 2.448 | 537 | 251 | 0 |
| Definition nach beiden Silben | 2.312 | 405 | 170 | 0 |
| Definition vor beiden Silben | 1.810 | 41 | 0 | 15 |
| Definition zwischen den Silben | 2.156 | 346 | 100 | 15 |
| Frage nach beiden Silben | 2.171 | 280 | 86 | 0 |
| Frage vor beiden Silben | 2.139 | 240 | 70 | 11 |
| Frage zwischen den Silben | 2.366 | 468 | 199 | 5 |

Die gemischte Folge erreicht in keinem Zeitplan einen vollständigen
Viererblock. In der späten Folge ändern 686 von 3.840 Entscheidungen
ihren Sieger beim gemeinsamen Verschieben in der Definition und 836
beim Tausch der Reihenfolge. In der Frage sind es 1.206 bei der
Verschiebung und 642 beim Tausch. Ein gegensinniger Tausch wird
für beide Ausgangslagen gezählt. Nur 323 bzw. 344 Ausgangslagen
sind in allen drei Vergleichsbedingungen korrekt. Die Instabilität
betrifft auch Netze, die ohne Zeitänderung alle 96 Paare lösen.
In den Starts 16771, 16775 und 16777 gelingt nach dem Einfügen einer
Pause vor beiden Endsilben der Definition kein Paar mehr.

## Reproduktion

[Messdaten](dialog-words/rhythm.json.gz) enthalten die Ausgaben,
die Stärke der beiden relevanten und der jeweils stärksten anderen
Ausgabeneuronen sowie die Prüfsummen der Reizfolgen und Modelle.

~~~sh
p=docs/benchmarks/tools/dialog_word_rhythm.py
root=docs/benchmarks/dialog-words
python3 -B "$p" "$root/suffix-check.json.gz" "$root/rhythm.json.gz"
~~~

Mit `--root TRAININGSORDNER --binary PROGRAMM --jobs 3` und freiem
Archivnamen am zweiten Argument aus den gespeicherten Graphen
wiederholen. 40 Netze, 53.760 Entscheidungen, 56,72 CPU-s, höchster
RSS 109.924 KiB. Explorative Diagnose an denselben Graphen.
