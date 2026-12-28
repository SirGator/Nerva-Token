# Überträgt sich die fortlaufende Ausbildung auf die Tieraufgabe?

Die [Tieraufgabe](direct-local-spacing.md) gelang aus Ruhe. Der
[Farbenversuch](direct-local-context.md) profitierte vom Erhalt der
Vorgeschichte beim Lernen. Hier folgt eine vorab festgelegte Übertragung
ohne Suche auf den Prüfbeispielen.

## Gleicher Inhalt und Umfang

20 neue Grundgraphen 16072 bis 16091 mit Verbzuordnung 0 und Verschiebung
um drei. 21 feste Rezeptoren, 21 feste Ausgänge, 214 innere Zellen.
Wie im Tierexperiment 256 Epochen zu 24 Vierwortsätzen, drei Ticks
je Wort, 18.432 lokale Beobachtungen je Modell. Gewichtsfaktor 3,
Paarstärke 1 und Ziel für den Zellmittelwert 0,5. Alle vier Epochen
darf eine Quelle je Ausgang wachsen, höchstens 16 pro Ausgang. Ein
Modalverb je Tier ist von der Ausbildung ausgeschlossen, mit Index
(Grundgraph + Tierindex) modulo vier.

| Bedingung | Reihenfolge | Neustart | Schreibprofil beim Lernen |
|---|---|---|---|
| original | Wie im Tierexperiment | Jeder Satz | Bisherig |
| reset | Neu gemischt je Epoche | Jeder Satz | signed |
| four | Gleich gemischt | Alle vier Sätze | signed |
| full | Gleich gemischt | Nur am Epochenanfang | signed |
| old | Gleich gemischt | Nur am Epochenanfang | Bisherig |

Wir mischen ganze Sätze mit SplitMix64 ab 920000 + Grundgraph. Die
Lernregel erhält keine Wortart, keine Paarung zwischen zwei Sätzen und
keine Information über die Reihenfolge der späteren Prüfung.

## Freier Lauf

Je Modell 256 aufeinanderfolgende Aufgaben mit signed. 16 Kopien
aller 16 Aufgaben werden einmal mit SplitMix64 ab 930000 + Grundgraph
gemischt. Entweder nur das Tier vorgeben und Modalverb, Verb und Punkt
frei erzeugen oder das Tier mit dem zurückgehaltenen Modalverb vorgeben
und Verb und Punkt frei erzeugen. Jedes der vier Modalverben ist bei
freier Wahl gültig. Alle 21 Neuronen konkurrieren an jeder Ausgabestelle.
Auch falsche Ausgaben gehen in den Zustand für spätere Sätze ein.
Bei einem Gleichstand scheitert der Rest der Sitzung.

Primär vergleichen wir full gegen reset. Für einen Nutzen verlangen
wir mindestens 512 weitere vollständige Sätze von 10.240, mindestens
14 positive Grundgraphen und einen Gewinn in beiden Aufgabenarten.
Die Qualitätsgrenze liegt bei jeweils 95 % der 5.120 Sätze.
Wir berichten auch den Unterschied zu original und die Entwicklung
vom ersten zum letzten Viertel.

Für full vergleichen wir zusätzlich vier Permutationen der gewachsenen
hemmenden Quellen, getrennte Blockaden der gewachsenen E und I und
eine Sitzung ohne schnelle Schreibvorgänge. Für einen Vorteil der
Zuordnung oder der Schreibvorgänge verlangen wir je 512 Treffer mehr
und 14 positive Grundgraphen. Diese Aufgabe erfasst die Übertragung
bekannter Wortbeziehungen auf neue Paarungen im fortlaufenden Betrieb.
Freie natürliche Sprache bleibt offen.
