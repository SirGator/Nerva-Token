# Kann die Gruppierung im Fine-Tuning die Entscheidungsgrenze verbessern?

Bei der nachträglichen Diagnose der [früheren Testfälle](direct-binding-margin-protocol.md)
blieb die Richtung des gemischten Effekts bei gate27 erhalten. Unter
den 25 fehlerhaften Vierergruppen wären in 17 Fällen verschobene Grenzen
zwischen den beiden Kandidaten ausreichend gewesen. Diese Information
fließt in die Hypothese ein. Die damaligen Testfälle sind damit
explorativ und bleiben von der Auswahl ausgeschlossen. Wir verändern
weder die Grenze zur Laufzeit noch die Ausgaberegel.

## Erste Serie

Die ersten 9.072 Updates der [gate27-Folge](direct-binding-blocks-protocol.md)
sind für alle Arme identisch. Wir trainieren die Starts 14701, 14702,
14703 erneut bis zum Eintritt in die dritte Phase und speichern dort
Netz und Optimierer. Alle Fortsetzungen beginnen an derselben Stelle
ihres jeweiligen Trainingslaufs. Keine Geschichte setzt die Aktivität
einer anderen Geschichte fort.

Die letzten 3.024 Updates haben je zwölf Zeilen, jede Zeile 25 Ziele.
Für jedes Verb gilt weiter Gewicht acht. Jedes der 336 Trainingsbeispiele
erscheint in jedem der 108 Durchgänge genau einmal. Wir ändern nur,
welche Zeilen zusammen präsentiert werden.

| Arm | Zusammensetzung |
|---|---|
| random | Unverändertes letztes Viertel der bisherigen Folge |
| paired | Dieselben Beschreibungen mit beiden Fragen unmittelbar zusammen |
| balanced | Beide Fragen und alle zwölf Verben je einmal an beiden Antwortpositionen |
| crossed | Je drei Tierpaare mit beiden Zuordnungen und Fragen bei fester Beschreibungsreihenfolge |
| reversed | Je drei Tierpaare mit beiden Beschreibungsreihenfolgen und Fragen bei fester Zuordnung |

Die neue Gruppierung in crossed oder reversed kann innerhalb eines
Updates Tierwörter wiederholen. Die Verteilung über einen Durchgang
bleibt identisch. Für die neu erzeugten Vierergruppen wird der
Datenstart 14912 verwendet. Außer dem gemeinsamen Checkpoint schreiben
wir pro Fortsetzung einen eingefrorenen Graphen mit Wortliste.

## Kriterien

Die unveränderte Fortsetzung muss die bisherige Validierung und die
ursprünglichen Parameter reproduzieren. Wir messen vollständige Paare
von freien Antworten auf die zwei Fragen (48 möglich), die Zahl der Tierpaare mit allen
acht richtigen Fortsetzungen (12 möglich), Verb-NLL,
Häufigkeit einzelner und vollständiger Fehler und Kosten. Die Messung
mit ausgeschalteter Spurbildung ist eine zusätzliche Kontrolle.
Wir protokollieren auch die analytische Zerlegung der ersten Verbwahl
in Richtung, Streuung und Verschiebung der Grenze.

Die beste Alternative maximiert zuerst die Summe vollständiger
Fragepaare über alle drei Starts, dann die Zahl vollständig richtiger
Tierpaare, dann minimiert sie die mittlere Verb-NLL, zuletzt zählt
die Tabellenreihenfolge. Für eine unabhängige Bestätigung verlangen
wir mindestens drei zusätzliche Fragepaare im Mittel und keine
Verschlechterung auf einem der drei Starts. Dazu sehen wir neue
Graphen 14912 bis 14914 und eine separate Folge mit zwölf neuen
Tierwörtern und Lauten vor. Die Bedingungen und Daten dafür werden
vor der Bestätigung festgehalten. Bei zu kleiner Verbesserung behalten
wir die bisherige Referenz. Auch die Buchdaten und die
bereits bekannten Testantworten dürfen die Auswahl nicht beeinflussen.
