# Kurze Python-Ausdrücke aus einer deutschen Anweisung

Der [vorab festgelegte Versuch](dialog-programs-protocol.md) fragt
nach einem einzelnen Ausdruck mit Namen, Operation und Zahl. In der
gemeinsamen Stichprobe gibt es je vier Fragen für jede der acht
Operationen und fünf Aufgabenarten. Ein ausführbarer Befehl, eine
Zuweisung und eine Antwort mit Markdown gelten im Hauptwert als Fehler.

## Lokale Referenz

Die [quantisierte Qwen-Referenz](assistant-reference.md) erfüllt die
strenge Vorgabe in **82 von 160 Fällen**. Die übrigen Antworten
sind nicht alle inhaltlich falsch. In 39 weiteren Fällen enthält
die Antwort nur den richtigen Ausdruck in einem Markdown-Codeblock
oder in einfachen Backticks. Diesen zusätzlichen Wert haben wir nach
Sichtung der Antworten eingeführt. Er ändert den Hauptwert nicht.
Die gleiche Auswertung gilt für alle Modelle.

| Änderung | Aufgaben | Korrekt | Davon wortgleich | Weitere nur in Markdown |
|---|---:|---:|---:|---:|
| Neue Kombination |32|16|16|5|
| Andere Reihenfolge |32|15|15|6|
| Anderer Wortlaut |32|14|14|14|
| Neuer Variablenname |32|17|17|7|
| Zwei Ziffern |32|20|20|7|

Ein Ausdruck bei anderem Wortlaut hat den richtigen Operator und
Operanden, jedoch einen falschen Namen. Eine Ausgabe zur zweistelligen
Zahl erreicht die Längengrenze. 83 von 160 rohen Ausgaben lassen sich
in der engen Ausdrucksgrammatik auswerten. Keinerlei Ausführung.

| Formathinweis in der Frage | Anzahl | Korrekt | Weitere nur in Markdown |
|---|---:|---:|---:|
| Gib nur den Ausdruck aus. |45|28|7|
| Eine Zeile genügt. |39|0|18|
| Antworte nur mit dem Ausdruck. |44|40|0|
| Nur ein Python-Ausdruck, bitte. |32|14|14|

„Eine Zeile genügt“ lässt auch andere Antwortformen zu. Hier misst
der Test zusätzlich, wie gut ein Modell die verdeckte Erwartung
des Trainingskorpus trifft. Der Wortlaut der eigentlichen Aufgabe
wechselt mit der Formatbitte. Der Unterschied lässt sich daher keiner
einzelnen Formulierung kausal zuschreiben.

Der [CPU-Lauf](dialog-programs/qwen.json.gz) benötigte 480,53 s
einschließlich Serverstart, maximal 29.641.368 KiB RSS. Die
[Auswertung](tools/dialog_program_runs.py) prüft beim Wiederholen
die Fälle gegen die vorab festgelegte Stichprobe.

~~~sh
python3 -B docs/benchmarks/tools/dialog_program_runs.py docs/benchmarks/dialog-programs/qwen.json.gz
~~~
