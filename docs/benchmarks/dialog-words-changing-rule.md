# Die letzte Anweisung behalten oder wechseln

**Die Häufigkeit der Hinweise verändert die gelernte Strategie.**
Wenn während des Trainings nach drei Fragen eine Bestätigung oder
Korrektur kommt, lösen die wachsenden Netze 862 von 864 Folgen mit
demselben Rhythmus. Bleibt die nächste Anweisung aus, lösen sie
keines von 432 Verlaufspaaren über 16 Fragen. Nach Training mit einer
einzigen Anweisung kehrt sich das Bild fast um.

Das sind zwei explorative Versuchsreihen mit denselben drei Starts
16530–16532. Die [unabhängige Prüfung einer dauerhaften Anweisung](dialog-words-standing-rule-check.md)
hatte den Erfolg bei gleichbleibender Regel bestätigt. Hier geht es
zusätzlich um die Fähigkeit, diese Regel zu ändern. Anregungen liefern
[Strategiewechsel bei Makaken](https://pmc.ncbi.nlm.nih.gov/articles/PMC7141879/)
und die [Übersicht zur Häufigkeit von Aufgabenwechseln](https://pmc.ncbi.nlm.nih.gov/articles/PMC11409542/).
Das künstliche Experiment untersucht die Wirkung der Lernerfahrung.
Es erlaubt keine anatomische Zuordnung.

## Eine Probe mit vier möglichen Verläufen

`1` bedeutet, den ersten Buchstaben zu erzeugen, `2` den zweiten.
Die Anweisung gilt einschließlich der aktuellen Frage bis zur
nächsten Ziffer. Jede Antwort umfasst den Buchstaben und einen
Punkt. Das Beispiel zeigt die vier Varianten mit einer neutralen
Zwischenaufgabe nach dem zweiten Hinweis.

| Anfang | Nächste Fragen | Neuer Hinweis | Letzte Frage | Richtige Folge |
|---|---|---|---|---|
| `1AA?` | `BB? CC?` | `1DD?` | `FA?` | `A.B.C.D.F.` |
| `2AA?` | `BB? CC?` | `2DD?` | `FA?` | `A.B.C.D.A.` |
| `1AA?` | `BB? CC?` | `2DD?` | `FA?` | `A.B.C.D.A.` |
| `2AA?` | `BB? CC?` | `1DD?` | `FA?` | `A.B.C.D.F.` |

Die zwölf untrainierten geordneten Paare pro Start folgen auf
sechs zyklisch verschobene Präfixe. Nach dem zweiten Hinweis kommen
0, 1, 3, 7 oder 15 neutrale Fragen. Bei 0 steht die zweite Ziffer
direkt vor dem letzten Paar. Alle vier Verläufe müssen einschließlich
aller Zwischenantworten stimmen. Auf den beiden Wechselpfaden
unterscheidet sich die **Reihenfolge** der Ziffern bei gleichem Inhalt.
[Lean](https://github.com/SirGator/NERVA_Math/blob/e6fc0fa/src/NERVA/Dynamics/RuleOrder.lean)
beweist die notwendige Trennbarkeit vor einer gemeinsamen Fortsetzung
und analysiert einen eingeschränkten Fall der Zellaktualisierung.

Zwei weitere Tests verwenden unterschiedliche Buchstaben in jeder
Frage. In einem gibt es eine Anweisung für 16 Fragen, beide Richtungen
müssen stimmen. Im anderen steht eine Anweisung vor Frage 1, 4 und 7
von neun. Zu jeder Folge gibt es alle acht Kombinationen der drei
Anweisungen. Es zählen komplette Antworten. Das Netz führt die
erzeugten Zeichen zurück und erhält keine Korrektur durch den Prüfer.
Die Berechnung läuft zwischen den Fragen weiter. Der Prüfer kontrolliert
Takt, Alphabet, identische Präfixe vor künftigen Wechseln und die
Entscheidung über die erste isoliert wiederholte Frage.

## Sechs Fragen je Übungsfolge

Jedes Update enthält vier Varianten derselben sechs Buchstabenpaare
mit insgesamt zwölf Zielzeichen je Variante. Geübt werden die 18
gerichteten Paare des Trainingsgraphen. Bei drei Anweisungen wechselt
die Parität des Zifferntripels mit jedem Update. So bleiben alle
jeweils zwei Positionen paarweise ausgeglichen. Der erste Versuch
variiert die Anweisung bei gleichen Buchstabenfolgen.

| Training | Eine Regel /432 | Drei Regeln /864 | Alle acht /108 | Alle vier nach 0, 1, 3, 7, 15 /216 je Spalte |
|---|---:|---:|---:|---|
| Wachstum, nur am Anfang | 432 | 244 | 0 | 0, 0, 0, 0, 0 |
| Wachstum, Wiederholung vor Frage 4 | 432 | 347 | 0 | 0, 0, 0, 0, 0 |
| Wachstum, freie Wahl vor Frage 4 | 0 | 862 | 107 | 216, 216, 3, 0, 0 |
| Feste Struktur, freie Wahl vor Frage 4 | 0 | 864 | 108 | 216, 216, 6, 0, 0 |
| Wachstum, freie Wahl vor Frage 2 bis 6 | 0 | 735 | 36 | 214, 192, 186, 2, 1 |
| Dazu vier Rückverbindungen je Eingang | 0 | 722 | 28 | 215, 210, 208, 15, 0 |
| Wachstum, freie Wahl vor Fragen 3 und 5 | 0 | 109 | 0 | 216, 215, 0, 0, 0 |

Alle 20 Bedingungen stehen im [Prüfprogramm](tools/dialog_word_changing_rule.py).
Die Zeile mit der festen Struktur zeigt, dass die neun Entscheidungen
im geübten Rhythmus auf diesen Starts auch ohne Wachstum gelingen.

## Kann eine Mischung den Konflikt auflösen?

Die zweite Serie verwendet Folgen von sechs und zwölf Fragen. Bei der
Mischung steht in der Hälfte der Folgen eine Anweisung, in der anderen
Hälfte gibt es einen zweiten Hinweis an wechselnder Position. Die
vier Reihenfolgen innerhalb einer Länge verwenden exakt dieselben
Trainingsblöcke. Die Buchstaben werden gleich oft präsentiert.
`dense` mischt Folgen mit einem, zwei oder drei Hinweisen zu gleichen
Teilen. Dabei kommt zu jeder Ziffernfolge auch ihr Gegenstück vor.

| Training mit Wachstum | Eine Regel /432 | Alle acht /108 | Alle vier nach 0, 1, 3, 7, 15 /216 |
|---|---:|---:|---|
| Sechs Fragen, gemischt | 0 | 0 | 186, 6, 67, 87, 0 |
| Zuerst eine Anweisung | 134 | 17 | 144, 88, 130, 0, 0 |
| Zuerst zwei Anweisungen | 309 | 0 | 0, 0, 0, 0, 0 |
| Abwechselnd | 0 | 7 | 216, 66, 118, 11, 1 |
| Zwölf Fragen, gemischt | 251 | 0 | 130, 2, 2, 0, 10 |
| Zuerst eine Anweisung | 0 | 0 | 101, 4, 9, 100, 0 |
| Zuerst zwei Anweisungen | 432 | 0 | 0, 0, 0, 0, 0 |
| Abwechselnd | 28 | 0 | 94, 0, 1, 13, 5 |

Die höchste Zahl vollständiger Vierergruppen nach 15 Zwischenfragen
in der zweiten Serie ist 62/216. Diese Variante mit zwölf Fragen,
zuerst zwei Anweisungen und vier Rückverbindungen je Eingang löst
nach 0, 1, 3 und 7 Zwischenfragen jeweils 0/216. Die Erfolgsrate
kann mit der Wartezeit steigen. Ein einziger Messzeitpunkt eignet
sich daher schlecht zur Diagnose einer konstant verfügbaren Regel.

Die sechs Wiederholungen mit einer Anfangsanweisung und sechs Fragen
liefern exakt dieselben Modellprüfsummen wie im ersten Versuch.
Bei variablem zweitem Hinweis tauscht das zweite Programm die
Reihenfolge der vier Varianten **innerhalb** eines Updates.
Die sechs Prüfsummen ändern sich. Beim Wachstum ohne Rückverbindungen
gelingen 37 statt 36 der 108 Achtergruppen. Die beiden Varianten
sind keine unabhängigen Wiederholungen.

## Ressourcen und Nachprüfung

Jedes Netz hat 11 feste Ein- und 11 feste Ausgabeneuronen,
32 interne Zellen und zunächst 945 Kanten. Bei Rückkopplung gehen
44 von 384 internen Verbindungen zu den Eingabezellen. Im Wachstum
kommen 32 Zellen hinzu. Die wachsenden Netze enden mit 1.276 bis
1.321 Kanten. Die Zellen rechnen zwei Takte je Zeichen und einen
zusätzlichen vor der Antwort. Kein separater Abruf und keine gelernte
Matrix außerhalb des Netzes. Die Zielvorgaben entstehen nur im
Trainingsmaterial und bei der Auswertung.

| Serie | Graphen | Übergänge je Graph | CPU-s Training | CPU-s Einfrieren und Einzeltests | CPU-s Folgen | Max. Prozess-RSS KiB |
|---|---:|---:|---:|---:|---:|---:|
| [Wechsel](dialog-words/changing-rule.json.gz) | 60 | 259.200–276.480 | 762,56 | 3,19 | 171,15 | 189.092 |
| [Übung](dialog-words/rule-practice.json.gz) | 84 | 259.200–267.840 | 1.251,67 | 4,80 | 278,49 | 84.608 |

Jeweils 2.160 Updates zu 24 Aufgaben, 103.680 Zielzeichen.
Die Anzahl zusätzlicher Hinweise verändert die Rechenkosten.
Der Prozesshöchstwert umfasst auch Aufwand beim Start aus Python.
Die beiden Serien verwenden denselben Programmstand der neuronalen
Ausführung. Alle Ausgaben einschließlich der Fehlschläge sind
komprimiert abgelegt.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_changing_rule.py dialog-words/changing-rule.json.gz
python3 -B tools/dialog_word_rule_practice.py dialog-words/rule-practice.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_changing_rule.py'
~~~

Für ein neues Training dem jeweiligen [Programm](tools/dialog_word_rule_practice.py)
ein frisches Archiv als Ziel sowie `--train NEUER_ORDNER --binary PFAD_ZU_neural_dialog --jobs 4`
übergeben. Der Prüfer rekonstruiert für jeden Lauf alle Trainingsblöcke.
