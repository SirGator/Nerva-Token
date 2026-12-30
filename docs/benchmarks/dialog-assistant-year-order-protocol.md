# Entscheidet die Position einer Ziffer oder ihre Anwesenheit?

Nach [Änderung einer Ziffer](dialog-assistant-year-change.md)
veränderte sich die Präferenz des Hauptgraphen deutlich. Wir prüfen
jetzt, ob zwei direkt benachbarte Ziffern bei gleichem Inhalt
in der richtigen Reihenfolge wirksam sind. Die Netze bleiben
eingefroren. Diese Messung prüft die neuronale Wirkung einzelner
Eingaben bei der Antwort auf die deutsche Textfrage. Die ersetzten
Zahlen sind künstliche vierstellige Zeichenfolgen.

## Gekreuzte Reize

Wir verwenden alle 26 geübten und neun neuen Satzrahmen des
vorherigen Versuchs. Jeweils zwei benachbarte Stellen der
vierstelligen Zahl erhalten `AA`, `AB`, `BA` oder `BB`.
Alle übrigen Stellen bleiben unverändert. Wir entscheiden an der
ersten der beiden manipulierten Stellen. Es wird nur der gemeinsame
richtige Antwortanfang davor vorgegeben. Alle Ausgabeneuronen
nehmen an der Entscheidung teil.

Wir verwenden die Paare `1/2`, `0/9`, `3/8`, `4/7`, `5/6`. Jede
Ziffer kommt damit in genau einem Paar vor. Der primäre Vergleich
ist `1/2` an den ersten beiden Positionen der neun neuen Satzrahmen
mit `all`. Jede Eingabefassung muss dieselbe Zahl an Takten
verwenden. Wir prüfen den genauen Wechsel der beteiligten
Tokenindizes. Die drei weiteren Graphen, die übrigen Ziffernpaare,
die anderen Positionen und die geübten Satzrahmen sind Diagnosen.

## Maßstab

Sei `L` die Aktivitätsdifferenz in Logits zwischen den beiden
Ausgabeneuronen A und B. Wir bestimmen die Wirkung der früheren
und der späteren Ziffer in beiden Umgebungen.

~~~text
F = (L(AA) + L(AB) − L(BA) − L(BB)) / 2
S = (L(AA) + L(BA) − L(AB) − L(BB)) / 2
F − S = L(AB) − L(BA)
~~~

Für eine erste zuverlässige Auswahl verlangen wir bei mindestens
sechs der neun primären Paare, dass A bei `AB` und B bei `BA`
gegen alle übrigen Ausgabeneuronen gewinnen. Separat berichten wir
den Wechsel der Präferenz nur zwischen den zwei Ziffern, die Zahl
mit `F − S > 0,00001` und die Mediane von `F`, `S` und `F − S`.
Bei gleich starker Wirkung beider Positionen kann die reine
Anwesenheit einer Ziffer deutlich messbar sein. Sie würde keinen
der beiden Reihenfolgeeffekte erklären. Antworten oder neue
Verbindungen werden durch den Versuch nicht antrainiert.
