# Wann scheitert die Ausgabe eines zusammengesetzten Namens?

Bei der Bitte um ein neues Kunstwort erzeugt das gemeinsame Netz
bisher keine richtige Antwort. `Zaluko` besteht in diesem Tokenizer
aus fünf Eingabereizen. Dabei kamen alle fünf Ports im Training als
Eingabe und als Ausgabe vor. Das sagt noch wenig darüber aus, ob der
Graph die Reize in dieser Reihenfolge verwenden kann.

## Übergang von einem auf zwei Reize

Wir prüfen die vorhandenen Netze `all` und `oja` mit denselben
Wortaufträgen und Namensänderungen wie bei den 96 vertraut
formulierten Prüfungen je Bereich. Bei jeder Frage verändern wir
weder die Anweisung noch die verlangte Position. Wir erweitern
den linken Begriff, den rechten oder beide um einen zweiten
bekannten Wortteil. Das ergibt einschließlich der früheren
Kontrolle vier Formen derselben Aufgabe.

~~~text
Nenne das erste Wort. Wald Tisch?
Nenne das erste Wort. WaldMond Tisch?
Nenne das erste Wort. Wald TischStern?
Nenne das erste Wort. WaldMond TischStern?
~~~

Dies ist ein Beispiel für die Kodierung. Das zweite Element liegt
vier Stellen weiter in derselben zyklisch gelesenen Liste mit 16
Elementen. Damit sind bei den zurückgelegten Abständen 1, 8 und 15
alle vier beteiligten Begriffe verschieden. Es gibt keine zyklische
Verschaltungsvorgabe für das Netz. Die Vorprüfung der Tokenisierung
bestätigt für alle Zusammensetzungen der jeweiligen Liste die
unveränderten beiden IDs. Kein Reiz kennzeichnet die gesuchte
Antwort zusätzlich.

## Messung

Die beiden Fälle mit einem längeren Wort dauern gleich lang.
Einmal ist das längere Wort die richtige Antwort, einmal der
verbleibende Ablenker. Wir prüfen, wie oft das erste Texttoken
stimmt, wie oft das ganze Wort bis zum Ende gelingt und wie oft
das Netz direkt nach einem richtigen ersten Token stoppt.
Außerdem zählen wir vollständige Vierergruppen der beiden
Reihenfolgen und beider Anweisungen. Eine Diagnose bei
gleicher Länge des gesamten Eingabetextes vergleicht nur die
beiden Fälle mit genau einem verlängerten Wort.

Ein Hinweis auf einen verfrühten Abschluss liegt in einem Bereich
vor, wenn in **beiden** Graphen mindestens 24-mal der richtige
Anfang eines verlängerten Ziels entsteht, davon mindestens drei
Viertel sofort enden und die Zahl der richtigen ganzen Antworten
bei verlängertem Ablenker mindestens 24 höher ist. Ein korrekter
erster Laut oder Wortteil allein belegt noch keine gespeicherte
Reihenfolge. Die zweiteilige Ausgabe ist in den beiden Aufgaben
eine neue Anforderung. Die einzelnen Portaktivitäten werden frei
erzeugt, auch das Ende.
