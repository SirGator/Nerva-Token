# Welche Information trägt die Spur für das zweite Verb?

In der [Zeitfensterdiagnose](direct-binding-windows-protocol.md) für
gate27 mit Start 14701 beginnen ohne Schreibvorgänge 53 von 71 falschen
Antworten erst beim zweiten Verb. Auch das korrekte erste Verb könnte
die zweite Entscheidung beeinflussen. Wir halten daher das erste Verb
und alle übrigen Eingaben bis auf **ein einziges Tierwort** fest.

## Vergleich

Wir verwenden die sieben eingefrorenen Modelle der [Ortsstudie](direct-binding-blocks.md)
und die beiden dort vorgesehenen Wiederholungen von mixed und gate27.
Wir paaren die 96 Validierungsszenen so, dass zwei Geschichten dasselbe
erste Verb und unterschiedliche zweite Verben verlangen. Nur das Tier
am **zweiten abgefragten Ort** ändert sich. Bei 24 Paaren steht es im
ersten Satz, bei 24 im zweiten. Jedes Tierpaar war vom Lernen ausgeschlossen.

Beide Verläufe erhalten bis unmittelbar vor dem zweiten Verb
dieselben richtigen Antwortwörter. Es handelt sich um bedingte
Vorhersagen. Die freie Generierung bleibt eine eigene Messung.
Die Anzahl richtiger zweiter Verben ohne Eingriff und ohne Schreibvorgänge
muss jeweils der archivierten Messung mit vorgegebenen Vorgängern entsprechen.

Wir tauschen nur die kurzlebigen Kantenzustände derselben zwei
gleichzeitig gestarteten Graphen. Unmittelbar beim Tausch müssen alle
Logits unverändert bleiben. Für jeden Eingriff beginnen wir erneut mit
den ungestörten Verläufen. Als Bezug zählen die bereits verarbeiteten
Tokens einschließlich Startsymbol.

| Zeitpunkt | Nach welcher Eingabe? |
|---|---|
| 6 bzw. 12 | direkt nach dem einzigen unterschiedlichen Tierwort |
| 13 | nach beiden Ortsbeschreibungen |
| 16 | unmittelbar vor dem ersten Verb |
| 17 | direkt nach dem vorgegebenen ersten Verb |
| 19 | nach dem Punkt des ersten Antwortsatzes |
| 21 | nach dem zweiten abgefragten Ortswort |
| 22 | nach „her“, ohne weitere Schritte vor der Messung |

Wir erfassen für jeden Zeitpunkt die Treffer beider unveränderten
Verläufe, vorhandene Trefferpaare mit zwei Spenderantworten nach Tausch,
Erhalt der beiden richtigen Antworten und die [Zerlegung des
Logitkontrasts](direct-binding-swap-protocol.md). Bei 22 müssen die
Vorhersagen und die Logitdifferenzen unverändert bleiben.

## Primäre Entscheidung

Bei 13 ist die Beschreibung der Szene abgeschlossen und die Frage
beginnt. Bei gate27 verlangen wir pro Start mindestens 24 von 48
ursprünglich richtigen Paaren und bei mindestens zwei Dritteln davon
zwei Spenderantworten, damit wir eine starke Übertragung an dieser
Stelle annehmen. Die anderen Zeitpunkte und die beiden Positionen des
Tierworts sind diagnostisch. Wir wählen keine Modelle anhand dieses
Versuchs und öffnen keine Testkombinationen.
