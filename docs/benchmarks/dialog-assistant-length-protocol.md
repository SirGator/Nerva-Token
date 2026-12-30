# Verdrängt schon die zusätzliche Dauer eine richtige Antwort?

Die [Neuformulierungen](dialog-assistant-format.md) sind bei allen
768 Aufgaben länger als die vertrauten Varianten. Der Unterschied
beträgt je nach Frage 7 bis 34 feste Eingabetokens. NERVA `all` verliert
dabei 280 strenge Treffer und gewinnt 47. Die hier festgelegten
Kontrollläufe mit einer Vorgeschichte liegen noch nicht vor.

## Eingriff in die Zeit vor der bekannten Frage

Wir bestimmen pro Paar den Längenunterschied **im Tokenizer der
beiden eingefrorenen Netze**. Die vertraute Frage bleibt bis zum
letzten Zeichen gleich. Vor ihr erhält der Graph eine exakt passende
Zeitspanne ohne Reiz, Leerzeichen oder die letzten entsprechend
vielen Reize aus zwei unabhängigen neutralen Kurztexten. Dabei
kann der Ausschnitt mitten in einem Wort beginnen. Es gibt keine
zusätzliche Antwortmarke zwischen Vorgeschichte und Frage.
Jeder Reiz dauert zwei Takte. Für alle Ausgaben gelten unverändert
dieselbe maximale Antwortlänge und das ursprüngliche strenge Urteil.

Die zwei selbst geschriebenen Texte enden mit je einem Leerzeichen.

> Der Fluss zieht ruhig durch die Wiesen. In den Bäumen am Ufer sitzen Vögel und beobachten das Wasser.

> Die Nacht ist kalt. Über den Dächern der Stadt liegt Schnee und am Himmel sind schon die Sterne zu sehen.

Die vier Hauptbedingungen sind somit `silent`, `space`, `river` und
`winter`. Als Kontrollen dienen die Frage allein und dieselbe Frage
nach vollständigem Rücksetzen am Ende von `river`. Beide müssen
die früheren freien Ausgaben vollständig reproduzieren. Weitere
Eingriffe begrenzen die Bildung kurzzeitiger Spuren während `river`
oder löschen anschließend getrennt die Zellaktivität oder die Spuren.
Nach Beginn der Frage arbeitet die gewöhnliche Dynamik.

## Entscheidung

Für `all` prüfen wir primär die zusätzliche Zeit ohne Eingabe.
Damit dieser Eingriff den Einbruch auf denselben Aufgaben weitgehend
nachbildet, sollen mindestens 210 der 280 verlorenen Antworten hier
ebenfalls ausfallen. Höchstens 24 der 94 in beiden Formulierungen
richtigen Antworten dürfen dabei scheitern. Die Gesamttrefferzahl
soll höchstens 47 von den 141 Treffern der Neuformulierungen
abweichen. Dieselben absoluten Maßstäbe berichten wir für die
Kontrollreize. Für `oja` verwenden wir dieselben relativen
Anteile von 75 %, 25 % (jeweils zur nächsten ganzen Zahl aufgerundet)
und 20 % des Nettoverlusts.

Zusätzlich zählen wir die Antworten am Längenlimit sowie Wiederholungen
desselben Ausgabeports an mindestens vier aufeinanderfolgenden Stellen.
Das sind Hinweise auf mögliche Fehlverläufe. Ein Verlust unter
Vorreizen zeigt die Empfindlichkeit gegenüber dem Anfangszustand
der Frage. Der Versuch untersucht keine Einfügungen innerhalb des
Satzes. Er kann die Gründe für das Scheitern bei neuer Wortwahl
oder Satzstruktur daher nur eingrenzen.
