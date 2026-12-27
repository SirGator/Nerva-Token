# Mehr gemeinsame Übung bei zwei Satzlängen

Am Ende des [ersten Versuchs](direct-binding-lengths.md) stieg die
Trefferzahl auf den bekannten Beispielen in der gemischten Endphase
noch an. Wir verlängern die gemeinsame Übung und behalten den Beginn
der vier durchgehend oder zuletzt gemischten Abläufe bei. Die zwei
Abläufe mit nur einer Länge am Ende lassen wir hier aus.

## Vorab festgelegter Vergleich

Wir teilen das Training in acht Abschnitte mit je 108 Durchgängen
zu 28 Updates ein. Die Buchstaben und die Ortsfolge entsprechen dem
[bisherigen Protokoll](direct-binding-lengths-protocol.md). Nach den
ersten zwei Abschnitten wechseln wir jeweils nach einem Durchgang
zwischen den Längen. Die Startlänge wechselt je Abschnitt.

| Folge | Ortsfolge in der Entwicklung | Entwicklung | Stabilisierung | Fine-Tuning |
|---|---|---|---|---|
| mixed | Durchgehend gemischt | MM | MMMM | MM |
| interleaved | gate27 | MM | MMMM | MM |
| short-then-mix | gate27 | SL | MMMM | MM |
| long-then-mix | gate27 | LS | MMMM | MM |

Die ersten 9.072 Updates müssen die alten Messungen für beide
Trainingslängen exakt reproduzieren. Mit dem vierten Abschnitt
beginnt der Unterschied in der Lernrate. Dies testet gemeinsam
die längere Stabilisierung und zusätzliche Trainingsmenge. Jede
der 672 Trainingszeilen kommt insgesamt 432-mal vor. Das ergibt
24.192 Updates mit 8.128.512 vorherzusagenden Tokens pro Lauf.
Fester Graph, lokale Spuren, Gewichtung und Auswertung bleiben gleich.

Die Validierung erfolgt erst am Ende. Auf Start 14701 maximieren
wir wie zuvor das Minimum gelöster Fragepaare beider Längen,
dann die Summe, dann den negativen mittleren Verbverlust, dann
die Tabellenreihenfolge. Für eine Replikation auf 14702 und 14703
sind jeweils 34 von 48 für beide Längen erforderlich. Erst wenn
alle drei Starts diese Schwelle auf beiden Längen erreichen,
folgt die Testauswertung. Die kurze Testform wurde bereits in
der separaten Ortsstudie benutzt. Die Tierpaare der langen
Testform entsprechen denen der kurzen Form. Wir behandeln sie
deshalb als zusammengehörige Beobachtungen. Ein Vorteil gegenüber
mixed setzt pro Start ein höheres Minimum und im Mittel mindestens
fünf zusätzliche gelöste Fragepaare im Minimum voraus. Wir führen
die Kontrolle ohne neue Schreibvorgänge und die bislang unbekannte
Zwischenform wieder separat auf.
