# Welche Hinweise lösen die Ausgabe eines Unterstrichs aus?

Vor der Veränderung der Hinweise. In den [neuen deutschen Satzfragen](dialog-identifier-compound-stream-check-protocol.md) generieren die beiden früheren Netze mit Start 16464 in insgesamt 192 Antworten kein einziges Mal einen Unterstrich. Mit dem ursprünglichen Aufbau gelingt auf dem Teilfeld von 96 Fragen in 61 und 70 Fällen sogar der ganze Ausdruck. Wir prüfen, wie stark die Antwort von einzelnen, beim Lernen gleichzeitig vorhandenen Signalen abhängt.

## Beobachtete Verteilung

Der ursprüngliche Tokenizer wurde für jede Zeile der beiden Lernabschnitte aufgerufen. Das sind 16.128 Zeilen vor der zeitlichen Anordnung in 18 Epochen. Die Zahl der Aktivierungen der Eingänge 326 und 97 sowie das Antwortziel 97 stimmen in **jeder einzelnen Zeile** überein.

| Eingang 326, alleinstehendes `ß` | Eingang 97, `_` | Ziel 97, `_` | Anzahl Zeilen |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 10.752 |
| 1 | 1 | 1 | 5.376 |

Das Schriftzeichen ß kommt auch in anderen Wörtern vor, etwa in „ausschließlich“. Dort gehört es zu einem längeren Token. Bei den zusammengesetzten Namen tritt der einzelne Eingang 326 immer in „Die Variable heißt“ auf. Aus der beobachteten Tabelle lässt sich allein nicht ableiten, ob das Modell für die Ausgabe des Unterstrichs das Zeichen im Namen, die Einleitung, beide Hinweise oder eine andere Eigenschaft der Aufgabe nutzt.

## Eingriffe an zwei Stellen

Alle 768 Aufgaben zu neuen Namen am Satzende mit und ohne Schlusspunkt werden in beiden eingefrorenen Netzen geprüft. Wir kreuzen fünf Einleitungen mit zwei Schreibweisen des Namens. Jede Einleitung belegt einschließlich Leerzeichen genau 15 Eingänge in zeitlicher Folge. Alle ihre Token kamen beim Training vor.

| Bedingung | Text vor dem Namen | Eingriff |
| --- | --- | --- |
| `original` | Die Variable heißt | Ursprüngliche Eingabe |
| `swiss` | Die Variable heisst | Zwei andere Token, davon eines an Stelle von `ß` |
| `now` | Die Variable ist nun | Anderes Satzende |
| `speaker` | Ich nenne die Variable | Andere Wortstellung |
| `space` | Die Variable hei t | Nur das Token `ß` durch ein Leerzeichen ersetzt |

Die letzte Bedingung ist ein künstlicher Eingriff. Bei der zweiten Namensform ersetzen wir ausschließlich `_` durch die Ziffer 2, bei Operand 2 durch 3. So bleibt der Name eine gültige Python-Variable mit drei Eingabetokens. Zum Beispiel wird `preis_gesamt` zu `preis2gesamt`. Beide Ziffern kommen im Training als Eingabe und Ausgabe vor. Die Position der Ziffer im Namen ist neu. Daher interpretieren wir in diesem Fall vorrangig das Auftreten des Unterstrichs.

Der Prüfer kontrolliert die vollständige Eingabefolge und die Zahl der Schritte. Die unveränderten Aufgaben müssen die ursprünglich erzeugten Tokenfolgen reproduzieren. Primär wird gezählt, ob die freie Ausgabe irgendwo Port 97 enthält. Zur Orientierung prüfen wir, ob der Verlust solcher Antworten sowohl bei `swiss` als auch bei `space` für **jedes** der beiden Netze mindestens 192 von 768 beträgt, solange der Unterstrich im Namen vorhanden bleibt. Wir berichten Gewinne und Verluste auf denselben Aufgaben getrennt. Dies sind zwei schon untersuchte Netze desselben Starts.

[Auswertung](tools/dialog_identifier_compound_cues.py) · [Prüfung der Eingriffe](tools/test_dialog_identifier_compound_cues.py)
