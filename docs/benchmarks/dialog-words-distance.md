# Wie lange bleibt die Reihenfolge nutzbar?

**224, dann 9, dann 0 von 240 Namen** werden vollständig richtig
beurteilt, wenn nach dem ersten Namen null, ein oder zwei stille
Netzwerktakte vergehen. Alle 20 Graphen sind unveränderte Endstände
aus Variante A des [Reihenfolgeversuchs](dialog-words-equality.md).
Sie haben im Training nur das erste dieser Intervalle erlebt.

Bei verzögerten Mustervergleichen kann schon der ungewohnte Abstand
zwischen den Reizen die Leistung mindern. Eine
[Untersuchung zu verzögerten Entscheidungen bei Tieren](https://pubmed.ncbi.nlm.nih.gov/19815926/)
motiviert deshalb einen [eigenen Trainingsvergleich mit wechselnden Abständen](dialog-words-delay-training.md).
Die Takte dieser Simulation sind keine biologischen Zeiteinheiten.

## Aufgabe und Kontrollen

Nach `AB` folgen n Schritte ohne äußeren Reiz, dann etwa `?AB` oder `?BA`.
Das Netz hat einen Takt je Zeichen und am Ende zwei weitere stille Takte.
Es muss selbst `1.` bei Übereinstimmung und `2.` bei Abweichung erzeugen.
Das erste Ausgabezeichen geht als nächster Reiz ins Netz. Alle elf
Ausgabeneuronen dürfen an beiden Positionen gewinnen.

Pro Start 16608–16627 gibt es zwölf neue Namen mit allen zwölf möglichen
Vergleichen. Ein vollständiger Name muss bei festem ersten Namen in allen
zwölf Fällen richtig sein. Umgekehrt fixiert die Spalte »Frage« den
zweiten Namen. Die Spalte »Paar« erfordert für beide Richtungen eines
umgedrehten Namens alle 24 Antworten. Das legt Verwechslungen offen, die
bei 11 von 12 negativen Antworten leicht übersehen werden.

| Zusätzliche Takte | Eigener Name richtig /240 | Dazu Umkehrung abgelehnt /240 | Vollständig /240 | Frage /240 | Paar /120 | Zwei Punkte /2.880 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 240 | 226 | 224 | 216 | 111 | 15 |
| 1 | 27 | 10 | 9 | 4 | 3 | 461 |
| 2 | 8 | 0 | 0 | 0 | 0 | 2.182 |
| 3 | 4 | 0 | 0 | 0 | 0 | 2.340 |
| 4 | 1 | 0 | 0 | 0 | 0 | 2.618 |
| 5 | 0 | 0 | 0 | 0 | 0 | 2.836 |
| 6 | 0 | 0 | 0 | 0 | 0 | 2.879 |
| 7, 8, 12, 16, 24, 32, 64 jeweils | 0 | 0 | 0 | 0 | 0 | 2.880 |

Alle neun Erfolge bei einem Zusatztakt waren bereits ohne Pause
vollständig. Das Löschen nur der temporären synaptischen Spuren direkt
vor `?` ergibt in jeder Zeile die gleiche **Anzahl** vollständiger
Namen. Nach dem Zurücksetzen der Zellaktivität bleibt bei keiner Dauer
ein vollständiger Name, auch wenn die Spuren erhalten sind. Löschen
beider Anteile ergibt je gleicher Frage bei allen zwölf Vorgeschichten
dieselbe Ausgabe. Das Programm kontrolliert diese Gleichheit und
reproduziert die freie Ausgabe ohne Pause für jede einzelne Frage.

Der Erfolgseinbruch belegt die Abhängigkeit vom Reizabstand. Ob die
Information fehlt, von einer anderen Ausgabe überlagert wird oder sich
die Reihenfolge der beiden Antwortwerte umkehrt, klärt die
[Analyse der Ausgabeneuronen](dialog-words-delay-scores.md).

## Reproduktion

161.280 frei erzeugte Zweierfolgen auf der CPU. 35,93 CPU-s, höchster
RSS 35.804 KiB je Prozess. Kein zusätzliches Training. Die Auswertung
verwendet 20 gepaarte Graphen. Wiederholte Abfragen desselben Graphen
sind keine unabhängigen Versuche.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_distance.py dialog-words/distance.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_distance.py'
~~~

[Programm](tools/dialog_word_distance.py) · [Antworten](dialog-words/distance.json.gz) ·
[Ursprüngliche Graphen und Messwerte](dialog-words/order-check.json.gz)
