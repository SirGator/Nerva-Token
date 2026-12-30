# Welche Buchstaben hinterlassen eine bleibende Spur?

Im [unabhängigen Vergleich](dialog-words-delay-check.md) hielten
42 Namen über die Abstände 0 bis 8. Das gilt bei Reizbeginn direkt
nach dem Start. **Ein einziger Takt vor dem ersten Buchstaben reduziert
die Zahl vollständig erkannter Namen bei Abstand null von 75 auf null.**
Das Netz reagiert auf die Zeit seit Beginn der Sequenz.

## Eine Zelle, zwei Zeitpunkte

[Experimente an einzelnen entorhinalen Nervenzellen](https://pubmed.ncbi.nlm.nih.gov/12432392/)
motivieren die Frage, ob nach einem kurzen Reiz eine unterscheidbare
Aktivität bleibt. Auf Netzwerkebene zeigen
[Störungen in einer verzögerten Entscheidungsaufgabe](https://www.nature.com/articles/s41586-019-0919-7)
eine Möglichkeit, Stabilität experimentell zu prüfen. Unser Experiment
betrachtet eine andere Dynamik mit direkten Tokenports. Eine biologische
Erklärung lässt sich daraus nicht ableiten.

Alle 80 eingefrorenen Graphen haben pro Buchstabe ein eigenes
Eingabeneuron ohne eingehende Synapsen. Pro Start und Bedingung
prüfen wir sechs Buchstabenzellen, insgesamt 120 je Bedingung.
Jede Zelle erhält entweder als erste, als zweite oder gar keinen
Reiz. Vier unterschiedliche Namen ohne diesen Buchstaben müssen
denselben Referenzwert liefern. Die separaten Antworten auf den
ersten und zweiten Impuls stimmen mit der Netzwerkaktivität nach
beiden Buchstaben exakt überein. Alle Werte stammen aus der Runtime.

Die Tabelle zeigt für `spread-more` pro Zeitlage die Zahl der Zellen
mit mindestens 0,5 Aktivitätsunterschied gegenüber dem Verlauf ohne
diesen Buchstaben. Der Abstand beginnt unmittelbar nach dem zweiten
Buchstaben. »Identisch« verlangt nach 64 Takten exakte Gleichheit
im verwendeten Zahlenformat.

| Vorlauf | Reizposition | 0 Takte | 8 | 12 | 64 | Identisch /120 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Erste | 120 | 120 | 120 | 62 | 54 |
| 0 | Zweite | 120 | 120 | 118 | 0 | 120 |
| 1 | Erste | 120 | 120 | 97 | 0 | 120 |
| 1 | Zweite | 114 | 2 | 0 | 0 | 120 |
| 2 | Erste | 102 | 0 | 0 | 0 | 120 |
| 2 | Zweite | 24 | 0 | 0 | 0 | 120 |

Bei zwölf Takten sind ohne Vorlauf noch fast alle Einzelreaktionen
deutlich unterscheidbar. Dennoch gelingt nur ein vollständiger Name
von 240. Der Verlust der freien Antwort setzt damit früher ein als
das Verschwinden der gemessenen Unterschiede. Eine bloße Ablesbarkeit
des Reizes belegt noch keine verlässliche Verwendung.

## Ausreichende Bedingung für dauerhafte Trennung

Bei `spread-more` liegen die Mediane von Gedächtnisfaktor $m$ und
Bias $b$ der Buchstabenports bei 1,681 und −0,344. Für die verwendete
skalare Zellregel gilt bei Stille und $m\geq0$ die folgende Bedingung.
Liegt die stimulierte Zelle nach zwei Zeichen bei mindestens 0,5,
die Vergleichszelle höchstens bei null und gelten zusätzlich

$$
\tanh(0{,}5m+b)\geq0{,}5,\qquad \tanh(b)\leq0,
$$

bleibt der Abstand unter der exakten mathematischen Dynamik für
beliebig viele **stille** Takte mindestens 0,5.
[Beweis in Lean](https://github.com/SirGator/NERVA_Math/blob/0bc210c/docs/context-binding.md).
Ein erneuter Reiz kann die Annahmen verletzen. Der Vergleich der
Fließkommawerte mit den vier Grenzwerten fordert einen Abstand
über $10^{-5}$. Er dient als numerische Prüfung des Kriteriums,
ohne Garantie für beliebig viele Schritte in Maschinenarithmetik.

37 von 120 Buchstabenports erfüllen die Bedingung nach früher
Stimulation ohne Vorlauf. Für alle 37 bleibt der Abstand auch in
der Messung erhalten. Bei späterer Stimulation erfüllt kein Port
dieselbe hinreichende Bedingung. Die übrigen drei Trainingspläne
liefern ebenfalls keinen solchen Treffer.

## Freie Antworten und Kosten

| Training | Vorlauf 0 | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| spread-more | 75 | 0 | 0 | 0 | 0 |
| spread-learn | 7 | 2 | 2 | 0 | 0 |
| four-more | 0 | 0 | 0 | 0 | 0 |
| four-learn | 0 | 0 | 0 | 0 | 0 |

Je 240 Namen mit zwölf vollständigen Antworten ohne weitere Pause
vor `?`. Der Vorlauf wurde nicht trainiert. Der Vergleich mit
Trainingszeiten muss daher sowohl Vorlauf als auch Zwischenzeit
gezielt verändern. 20.160 Zellzustände des gesamten Graphen erfasst,
davon je sechs Eingabezellen aufbewahrt. 57.600 freie Antworten.
Isolierte Reize 0,14 CPU-s, Zustandsmessung 2,78 CPU-s und Antworten
5,65 CPU-s bei höchstens 36.032 KiB RSS je Prozess.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_delay_persistence.py dialog-words/delay-persistence.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_delay_persistence.py'
~~~

[Programm](tools/dialog_word_delay_persistence.py) · [Daten](dialog-words/delay-persistence.json.gz)
