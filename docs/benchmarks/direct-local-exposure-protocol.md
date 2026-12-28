# Wie oft ändert der gemeinsame Mittelwert eine tatsächliche Kontaktwahl?

Der [Satz über das gepoolte Fenster](https://github.com/SirGator/NERVA_Math/blob/cd0a5a5/docs/exposure.md)
beschreibt einen möglichen Vorzeichenwechsel. Wir zählen diesen Effekt
auf tatsächlich beobachteten Lernfenstern des Tierexperiments.

## Fester Versuch

Zehn neue Grundgraphen 16164 bis 16173, beide Tierzuordnungen und je
24 Sätze pro Fenster. Durchgehend frühere Schreibregel beim Lernen.
Wir vergleichen die gleichmäßige Verstärkung 3 mit der in der
[regionalen Vorauswahl](direct-local-flow-protocol.md) gewählten
Übertragung, in beiden Fällen mit durchgehender Vorgeschichte innerhalb
der 24 Sätze. Die Lernregel selbst bleibt unverändert.

An jeder Gelegenheit, bei der ein neuer Kontakt entsteht, betrachten
wir den Gewinner und alle damals noch freien Kandidaten dieses Empfängers.
Die ersten drei lokalen Beobachtungen stammen aus dem ersten Satz.
Die 69 übrigen Beobachtungen haben einen Vorgängersatz. Wir zerlegen
die Kovarianz in den Beitrag innerhalb der beiden Gruppen und den
Beitrag zwischen ihren Mittelwerten. Dasselbe machen wir mit der
Quellvarianz. Anschließend wiederholen wir nur die Entscheidung auf
denselben Beobachtungen, mit je Gruppe zentrierter Kovarianz und
gepoolter Varianz. Eine zweite Gegenrechnung zentriert beide Größen je
Gruppe. Diese Markierung des ersten Satzes dient nur der Diagnose.

## Warum diese Unterscheidung?

Eine andere Quelle kann gewinnen, auch wenn der bisherige Gewinner
zulässig bleibt. Wir berichten daher getrennt, wie oft

* die Kovarianz des Gewinners ihr Vorzeichen wechselt,
* er ohne den Unterschied der Gruppenmittel die Schwelle verfehlt,
* jeweils eine andere oder keine Quelle gewinnen würde,
* beide Gruppen für sich das entgegengesetzte Vorzeichen zeigen.

Wir zählen E und I getrennt. Zur Einordnung wiederholen wir die
Aufteilung mit dem 13. Satz statt des ersten. Beide Aufteilungen haben
dieselbe Größe. Als häufigen direkten Einfluss werten wir vorab den
Verlust der Zulassung bei mindestens 5 % aller tatsächlich ausgewählten
Quellen und auf mindestens sieben Grundgraphen einen höheren Anteil
als mit der 13. Zeile. Das ergibt keine Aussage über spätere Gewichte
oder einen Nutzen der separaten Zentrierung. Die tatsächliche Auswahl
muss sich aus dem unveränderten Fenster vollständig reproduzieren lassen.

## Zusammenfallende Bedingungen

Die regionale Auswahl auf 16138 bis 16143 hat das Profil
`mix2/3/3/3/3/0/0` gewählt. Bei fest vorgeschriebenen 24er-Gruppen
sind die beiden genannten Übertragungen daher identisch. Wir rechnen
genau einen Durchgang je Graph und Verbzuordnung. Eine Verdoppelung
der Beobachtungszahl wäre irreführend. Diese Präzisierung erfolgt vor
der Messung der 20 Entwicklungsverläufe.
