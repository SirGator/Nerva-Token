# Lernt das Netz aus einer zweiten Nennung des Namens?

Der Zusatz `Variable: ud.` am Ende eines deutschen Python-Auftrags
hilft zunächst beim Schreiben des Namens. Ein Training mit diesem
Zusatz überträgt den Erfolg in diesem Versuch nicht auf Aufgaben
ohne den Zusatz. Die Formulierung ist Teil der Trainingsdaten.
Bei einer gewöhnlichen Frage ergänzt das Programm nichts.

Alle acht Läufe trainieren die gleichen 8.064 Antworten in 18 Epochen.
Zu jeder Aufgabe gibt es zwölf gewöhnliche Texte und sechs mit
wiederholtem Namen, jeweils vorn oder hinten. Die 64 Namen des
Testteils fehlen in den Übungen. Für jedes der 256 Testpaare
unterscheiden sich die Aufgaben nur in der Buchstabenreihenfolge
des Namens. Für `ud` und `du` müssen etwa beide Aufgaben gelingen.
Bei der freien Ausgabe beginnt das Netz jeweils neu mit dem Auftrag.
Es erhält keine Hilfe bei der Auswahl der Folgezeichen.

## Was während des Lernens passiert

Nach sechs Epochen ausschließlich mit dem Zusatz am Ende gelingen bei
gleich formulierten neuen Aufträgen 312 von 512 Namensanfängen und
133 ganze Ausdrücke. Beide Reihenfolgen gelingen bei 115 von 256
Paaren für den Namen und bei 50 für den gesamten Ausdruck. Bei den
normalen Aufträgen stimmen zu diesem Zeitpunkt 0 von 512 Namen.
Mit dem Zusatz vorn statt hinten in Training und Test gelingen
13 von 512 Namen und 10 Ausdrücke. Nach zwölf weiteren Epochen ohne
Zusatz sinkt die Zahl der richtigen Namen mit dem ursprünglich
hilfreichen Schlusszusatz von 312 auf 22.

Die Tabelle zeigt die letzte Epoche. Die ersten drei Messspalten
gelten für die gewöhnliche Aufgabe. Die letzten zwei beziehen sich
auf die Version mit der im Lauf geübten Zusatzposition.

| Zeit der zweiten Nennung | Ort | Name /512 | Ausdruck /512 | Beide Namen /256 | Ausdruck mit Zusatz /512 | Beide Ausdrücke mit Zusatz /256 |
|---|---|---:|---:|---:|---:|---:|
| Erste sechs Epochen | Ende | 10 | 8 | 0 | 2 | 0 |
| Letzte sechs Epochen | Ende | 4 | 3 | 0 | 113 | 5 |
| Jede dritte Epoche | Ende | 25 | 25 | 0 | 14 | 1 |
| Ein Drittel jeder Epoche | Ende | 19 | 16 | 0 | 89 | 3 |
| Erste sechs Epochen | Anfang | 33 | 30 | 0 | 9 | 0 |
| Letzte sechs Epochen | Anfang | 7 | 7 | 0 | 30 | 0 |
| Jede dritte Epoche | Anfang | 20 | 19 | 0 | 28 | 0 |
| Ein Drittel jeder Epoche | Anfang | 18 | 15 | 0 | 14 | 0 |

In den gewöhnlichen Aufträgen gelingen bei allen acht Lernfolgen
auch nach sechs und zwölf Epochen keine beiden Namen im selben
Paar. Das [Training ohne Zusatz](dialog-lexicon-prefix.md) erreicht
am Ende 35 richtige Ausdrücke und null vollständige Paare.
Das ist ein einzelner Entwicklungsstart. Die Position der Wiederholung
ändert auch den Abstand zum Antwortbeginn. Die Resultate grenzen die
Übertragung für diese Übungen ein. Eine Ursache im Speicher, in der
Ausgabe oder in der Lernregel lässt sich hieraus allein nicht bestimmen.

## Kontrolle und Aufwand

Start 16464, zwei Takte je Token, 514 feste Eingangs- und 514 feste
Ausgangszellen mit unveränderter Segmentierung aus dem ursprünglichen
Wortschatz. Drei Lernphasen, 4.536 Updates à 32 Aufgaben, am Ende
1.220 Neuronen und 47.620 Synapsen. Alle acht Verfahren haben je 963.486
überwachte Ziele und 6.352.710 Übergänge. Ohne Zusatz sind es
5.805.756 Übergänge. Die beiden Läufe mit spätem Zusatz liefern nach
sechs und zwölf Epochen jeweils bytegleiche Modelle. Der Wechsel über
ganze Epochen beginnt mit einer Epoche mit Zusatz, gefolgt von zwei
ohne. Beim gemischten Training wird in jeder Epoche ein anderes
Drittel des Korpus ergänzt.

RTX 3060, aufsummiert 2.960,95 Sekunden für die Trainingsprozesse,
2.751,72 CPU-s, maximal 392.316 KiB RSS und bis zu 554 MiB
beobachteter GPU-Prozessspeicher. Die erfassten Ausgabeläufe
brauchten zusammen 153,83 Sekunden. Die Archive enthalten zusätzlich
die unveränderten Kontrollaufgaben und ihre Ausgaben.

~~~sh
for f in docs/benchmarks/dialog-lexicon/echo-*.json.gz
do
  python3 -B docs/benchmarks/tools/dialog_identifier_echo.py "$f"
done
~~~

Zum Trainieren einen freien Archivnamen und etwa
`--train FREIER_ORDNER --arm early-after --ticks 2` mit dem
[Dialogprogramm](../neural-dialog.md) angeben. Die ergänzende
[Messung zur eigenen Ausgabe](dialog-identifier-feedback.md)
trennt die Wirkung der Frage von der Rückkopplung des ersten Zeichens.
