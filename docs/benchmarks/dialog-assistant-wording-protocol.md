# Ein anderes Wort oder ein anderer Satzbau?

Die [zusätzliche Dauer vor der Frage](dialog-assistant-length.md)
erklärt den Einbruch bei den neuen Formulierungen nur teilweise. In
diesem Versuch halten wir die Eingabelänge **innerhalb der Aufgabe
exakt konstant**. Die Kontrollreize sind vor der ersten Antwortmessung
festgelegt. Wir haben ihre Zerlegung in Tokens geprüft.

## Vier Varianten eines Auftrags

| Änderung | Wort | Ausdruck |
| --- | --- | --- |
| Geübter Satzbau | Nenne das erste Wort. Wald Tisch? | Addiere 3 zu preis. Nur den Python-Ausdruck. |
| Ein Port | Schreibe das erste Wort. Wald Tisch? | Addiere 3 zu preis. Nenne den Python-Ausdruck. |
| Satzfolge | Wald Tisch? Nenne das erste Wort. | Nur den Python-Ausdruck. Addiere 3 zu preis. |
| Beides | Wald Tisch? Schreibe das erste Wort. | Nenne den Python-Ausdruck. Addiere 3 zu preis. |

Die Beispiele zeigen den Aufbau. Die Inhalte sind alle 96 Fälle
je Bereich für Wortwahl, einfache Ausdrücke und Ausdrücke mit
zusammengesetzten Namen aus der [festen Prüfung](dialog-assistant-transfer-protocol.md).
Für jede Aufgabe benutzen wir eine einzige Ausgangsform aus dem
Übungsmaterial. Im ursprünglichen Test wechselte diese Form.
Die Varianten einer Zeile behalten das korrekte Ziel. Der
Wortwechsel tauscht genau einen bereits im Training benutzten
Eingabeport. Beim Umstellen werden alle Tokens mit gleicher
Häufigkeit wiederverwendet. Die Reihenfolge und der Abstand
einzelner Wörter zur Ausgabe ändern sich dabei gemeinsam.

## Auswertung

Zuerst prüfen wir die eingefrorenen Netze `all` und `oja` mit dem
Startwert 17034. Die strenge Bewertung bleibt unverändert.
Primär vergleichen wir pro Aufgabe die Trefferzahlen nach reinem
Wortwechsel und nach reinem Umstellen. Der Unterschied entspricht
der mittleren Differenz ihrer Effekte im vollständigen 2×2-Versuch.
Von einer deutlicheren Schwäche beim Umstellen sprechen wir für
den jeweiligen Bereich nur dann, wenn der reine Wortwechsel in
beiden Netzen mindestens 20 von 96 Treffern mehr übrig lässt als
das reine Umstellen. Für den umgekehrten Befund gilt die spiegelbildliche
Grenze. Schon schwache Ausgangsleistungen begrenzen die Aussagekraft.

Zusätzlich zählen wir die in allen vier Varianten einzeln richtigen
Aufträge und die vollständigen Gruppen. Eine Gruppe besteht aus
vier Änderungen des Inhalts oder der Anweisung in je vier Formen,
also 16 freien Antworten. Die drei Bereiche werden separat
ausgewertet. Sie dienen als Diagnose und spätere Entwicklungsdaten.
Für einen Nachweis des Transfers nach weiteren Trainingsänderungen
brauchen wir neue Sätze.
