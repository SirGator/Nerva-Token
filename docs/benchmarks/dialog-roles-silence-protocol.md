# Die Wartezeit als Teil der Lernerfahrung

Beim [kleinen Graphen B](dialog-roles-density.md) gelang die Wahl
unbekannter Paare häufig sofort, bei 24 Takten Pause nie vollständig.
Wir prüfen zuerst, ob er mit derselben Zellgleichung lernen kann,
auf den späten Hinweis zu warten. Alle Inhalte bleiben einzelne
bekannte Reize. Ein Erfolg sagt noch nichts über Wortbildung aus.

20 neue Graphen 16510 bis einschließlich 16529. Die Namen der
Trainingspaare werden [je Start permutiert](dialog-roles-timing-check-protocol.md).
Jeder Graph beginnt mit acht Eingängen, 16 Kernzellen, acht Ausgängen,
304 Kanten und den Einstellungen B. Je 2.040 Updates, davon die
ersten 120 mit der Frage nach dem ersten Zeichen ohne zusätzlichen
Reiz. Die anschließenden 1.920 Updates bestehen aus 640 Durchgängen
über sämtliche 36 Trainingsbeispiele in Vierergruppen. Pro Durchgang
gibt es genau eine Dauer zwischen dem zweiten Zeichen und dem Hinweis.
Innerhalb jedes Blocks aus acht Durchgängen mischt eine unabhängige
Zufallsfolge die acht Dauern. Die Reihenfolge der Beispiele bleibt
in allen Bedingungen identisch.

| Training | Pausen in Takten | Schnelle synaptische Spuren |
|---|---|---|
| sofort | achtmal 0 | aktiv |
| konstant | achtmal 12 | aktiv |
| gemischt | 0, 0, 6, 6, 12, 24, 24, 24 | aktiv |
| andere Dauern | 0, 0, 4, 8, 12, 20, 22, 30 | aktiv |
| Zellkontrolle | wie andere Dauern | deaktiviert |

Pro Training 24.480 überwachte Ziele, 72.000 Tokenübergänge und
288.000 aktive Eingangstakte. Alle Pausenbedingungen haben zusätzlich
276.480 Takte ohne Eingang. In diesen entwickelt sich der Graph
autonom weiter, auch die Ableitungen laufen durch diese Zeit. Es
gibt kein zusätzliches Token und kein zusätzliches Lernziel. Der
unmittelbare Vergleich kostet entsprechend weniger Rechenzeit.

Primär prüfen wir **andere Dauern** bei 0, 6 und 24 Takten. Die
positiven Testdauern kamen im Training dieser Bedingung nie vor. Ein
unbekanntes Paar zählt nur bei zwölf richtigen Ausgaben, also beiden
Reihenfolgen, beiden Hinweisen und allen drei Zeitabständen. Alle
acht Ausgänge konkurrieren, Gleichstände zählen als Fehler. Mindestens
16 der 20 Graphen sollen jeweils mindestens vier ihrer sechs Paare
vollständig lösen. Sekundär berichten wir dieselben Zahlen in den
vier Kontrollen, die Leistung je Zeitabstand und die erhaltene
Fähigkeit, ohne Hinweis das erste Zeichen auszugeben. Die einzelnen
Fragen eines Graphen sind keine unabhängigen Versuche.
