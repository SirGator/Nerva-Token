# Deutsche Korrekturen durch direkte Verbvergleiche lernen

**Alle drei [Hauptkriterien](dialog-words-rule-axis-check-protocol.md) sind erfüllt.** Das zusätzliche Trainingssignal für „Gib“ gegenüber „Lass“ hebt die Zahl vollständiger Korrekturgruppen von 684 auf 1.214 von 1.440. In 14 von 20 gepaarten Starts lösen die Netze mehr Gruppen, in fünf gleich viele, in einem weniger. Beim Start 16988 sinkt der Wert von 72 auf 48.

**Nachtrag.** Die [Wiederholung mit weiteren 20 Starts](dialog-words-rule-partners.md) verfehlt das Kriterium für den Verbvergleich. Der Vorteil fällt dort mit 121 zusätzlichen Korrekturgruppen deutlich kleiner aus. Die folgenden Werte gelten für die erste Serie.

## Die Aufgabe

„Gib den ersten Buchstaben aus. F C?“ verlangt „F.“, „Lass den ersten Buchstaben aus. F C?“ verlangt „C.“. Der jeweilige Wechsel zu „zweiten“ dreht diese Zuordnung wieder um. Im Test sind die vier Anweisungen bekannt. Zwölf gerichtete Paare fehlen je Netz in beiden Richtungen im Training. Auf eine Anweisung folgen mehrere Fragen. Bei Korrekturen erhält das Netz unterwegs eine weitere Anweisung. Alle Antworten werden frei erzeugt und wieder eingegeben. Der Prüfer verlangt auch den abschließenden Punkt.

* Eine Einzelgruppe umfasst alle vier Anweisungen für ein neues Buchstabenpaar.
* Eine Achtergruppe erfordert unter jeder Anweisung acht richtige Entscheidungen in Folge.
* Eine Korrekturgruppe verlangt alle 16 Kombinationen aus alter und neuer Anweisung. Nach der zweiten Anweisung liegen null, drei oder 15 neutrale Zwischenfragen mit gleichen Buchstaben vor der letzten Auswahl. Alle 48 Verläufe müssen vollständig gelingen.

| Paarung | Zusatzterm | Einzelgruppen /240 | Achtergruppen /2.880 | Abstand 0 /1.440 | Nach 3 | Nach 15 | Alle Abstände /1.440 | Starts mit ≥54 von 72 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Verb | aus | 202 | 1.536 | 1.169 | 861 | 693 | 684 | 9 |
| Verb | an | 239 | 2.526 | 1.435 | 1.351 | 1.217 | 1.214 | 16 |
| Wechsel | aus | 203 | 1.286 | 1.155 | 679 | 432 | 431 | 6 |
| Wechsel | an | 238 | 2.292 | 1.424 | 1.138 | 1.008 | 1.008 | 14 |

## Was sich wiederholt

Der Verbvergleich bringt 530 zusätzliche Korrekturgruppen und 990 zusätzliche Achtergruppen. Gefordert waren 216 und 288 sowie jeweils 14 strikte Gewinne. Bei den Achtergruppen stehen 14 Gewinne drei Gleichständen und drei Verlusten gegenüber. Bei den Einzelgruppen gibt es 37 zusätzliche Treffer bei vier Gewinnen und 16 Gleichständen. Die Korrekturergebnisse mit dem Verbvergleich für 16988 bis 17007 lauten in aufsteigender Reihenfolge

~~~text
48 72 72 66 72 0 72 72 72 72 72 72 72 0 72 72 23 72 69 72
~~~

Zwei Netze lösen keine Korrekturgruppe vollständig. Bereits ein einziger fehlerhafter Verlauf je Gruppe würde dafür genügen. Die 1.440 Gruppen bilden 20 voneinander getrennte Trainingsstarts ab. Innerhalb eines Starts teilen alle Aufgaben die gleichen gelernten Gewichte.

Der Wechsel zwischen Verb und Positionswort verfehlt das Nebenziel. Er bringt zwar 1.006 zusätzliche Achtergruppen gegenüber den geforderten 576, gewinnt aber nur bei 13 von 20 Starts. Vier bleiben gleich und drei verlieren.

## Was offen bleibt

Jeder Vergleich mit und ohne Zusatzterm nutzt die gleiche Datenreihenfolge und 2.160 Updates zu je 24 Fragen. Der Zusatzterm ergänzt die 103.680 gewöhnlichen Antwortgewichte um 19.440 Gewichtseinheiten auf dem jeweils ersten Antworttoken. Bei der Ausführung gibt es weder eine Paarung noch eine externe Regelentscheidung. Die festen Ein- und Ausgabeneuronen und der dreiphasige Lernplan bleiben erhalten.

Die beiden Kontrollläufe unterscheiden sich in der Reihenfolge **innerhalb** gleicher Batches und erreichen deutlich verschiedene Ergebnisse. Für einen direkten Vergleich der Paarungen halten wir im [Anschlussversuch](dialog-words-rule-partners-protocol.md) zusätzlich diese Reihenfolge konstant. Hier wurde weder freie deutsche Sprache noch das Verständnis neuer Anweisungen geprüft.

## Nachprüfung

80 CPU-Läufe, zusammen 9.283,699 CPU-Sekunden im Training, 46,388 bei Einzelprüfungen, 2,277 beim Export und 1.777,178 bei den fortlaufenden Prüfungen. Größtes gemessenes Prozessmaximum 113.876 KiB. Der Prüfer erzeugt die Übungspläne erneut und wertet die gespeicherten Antworten aus.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_axis_check.py docs/benchmarks/dialog-words/rule-axis-check.json.gz
~~~

[Messungen](dialog-words/rule-axis-check.json.gz) · [Prüfer](tools/dialog_word_rule_axis_check.py) · [Versuchsplan](dialog-words-rule-axis-check-protocol.md) · [Pilotversuch](dialog-words-rule-axis.md)
