# Ein gemeinsam positiver Vorsprung verdeckt 103 falsche Entscheidungen

Der [Trainingsvergleich AAB gegen ABA](dialog-words-serial-contrast.md)
bewertet beide richtigen Zuordnungen zusammen. Wir geben im
eingefrorenen Graphen jeweils denselben richtigen Anfang A vor.
Dann messen wir den Logitvorsprung $x$ von A vor B in AAB und
den Vorsprung $y$ von B vor A in ABA. Eine erfolgreiche Wahl
beider Zeichen verlangt zwei positive Vorsprünge und einen Sieg
gegen alle übrigen Zeichen.

| Updates | Beide Anfänge frei richtig | $x>0$ | $y>0$ | $x+y>0$ | Summe positiv trotz $y\le 0$ | Darunter Ableitungsbetrag ≤0,01 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.500 | 176 | 170 | 6 | 104 | 98 | 0 |
| 3.000 | 180 | 180 | 20 | 180 | 160 | 2 |
| 4.500 | 180 | 180 | 43 | 180 | 137 | 21 |
| 6.000 | 180 | 180 | 77 | 180 | 103 | 24 |

Je 180 Paare, sechs Startwerte. Der Median der letzten 180
Vorsprünge liegt für $x$ bei 4,108 und für $y$ bei −0,237.
Bei 77 korrekten mittleren Zeichen bleiben 47 vollständige
ABA-Antworten. Weitere Fehler betreffen also auch den Rest der Folge.
Beim einfacheren Vergleich AAB mit ABB verlieren nur eine von 180
zweiten Entscheidungen der ABB-Seite und keine der AAB-Seite.

## Was die Zusatzaufgabe tatsächlich misst

Beim bisherigen Summenvergleich erhält jede Seite denselben
Ableitungsbetrag $1/(1+\exp(x+y))$. Unter den 103 falschen
ABA-Entscheidungen beträgt sein Median 0,0311. Bei getrennter
Bewertung mit $1/(1+\exp(2y))$ wären es 0,8088. Beide Zahlen
beziehen sich auf das zusätzliche Signal an der Ausgabe vor Gewichtung
und Normierung. Das gewöhnliche Lernsignal war in allen Fällen aktiv.

[In Lean](https://github.com/SirGator/NERVA_Math/blob/48fc58d/docs/response-margins.md)
ist die Gewichtung so hergeleitet, dass der Zusatzverlust und
seine Ableitungen bei gleichen Vorsprüngen unverändert bleiben.
Eine größere Ableitung an der Ausgabe sagt noch nichts über die
Weiterleitung an frühere Synapsen.

Die Diagnose umfasst vier Zwischenstände aller 18 Graphen und
60 Vergleiche je Stand. Sie prüft die unveränderten Endpunkte
des Zustandsaustauschs, jeweils unmittelbar vor dem zweiten Zeichen.
Die Protokolle enthalten außerdem die 14 gemischten Zustände je
Vergleich. Insgesamt 69.120 Messungen in 1,76 s, 1,59 CPU-Sekunden,
maximal 35.532 KiB Prozessspeicher. Die wiederholten Beobachtungen
an denselben Graphen sind keine unabhängigen Versuche.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_word_serial_margins.py" "$d/dialog-words/serial-margins.json.gz"
~~~

[Archiv](dialog-words/serial-margins.json.gz) · [Prüfung](tools/dialog_word_serial_margins.py) · [Tests](tools/test_dialog_word_serial_margins.py)
