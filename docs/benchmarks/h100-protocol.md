# H100 · Feste Token-Reize am selben Fast-Netz

Alle Arme verwenden den bisherigen trainierbaren linearen Kopf.
Einbettungsbreite, Graph, Anfangsgewichte, Lernraten und Skalen
stimmen für gleiche Größe und denselben Seed überein. Alle außer A
frieren die Eingabetabelle einschließlich Adam-Momenten und
Weight Decay ein.

| Arm | Eingabe vor der gemeinsamen externen Skalierung |
|---|---|
| A | Bisherige trainierbare Zufallseinbettung |
| B | Identische Ausgangstabelle wie A, fest |
| B-unit | Dieselben Richtungen wie B mit L2-Norm 1 je Zeile |
| C | Genau ein eigener Eingang pro Token mit Wert 1, Spalte floor(i × W / V) |
| D | Festes bipolares Muster, gleich viele positive und negative Werte, L2-Norm 1 |
| E | 16 verschiedene Eingänge pro Token, acht positiv und acht negativ, L2-Norm 1 |
| F | 125 ON/OFF-Paare bei 251 Eingängen, je ein aktiver Kanal pro Paar, L2-Norm 1 |

D verwendet die größte gerade Zahl an Spalten. D und E bestimmen ihre
Spalten mit eigener deterministischer Permutation je Token. F verwendet
so viele Paare wie in die Eingabebreite passen. Für jeden Rezeptor liefert
das niederwertigste Bit des nächsten Generatorwerts einen Grauwert 0
oder 1. Gegenüber der konstanten Referenz 0,5 bestimmt sein Vorzeichen
den ON- oder OFF-Kanal. ON liegt in der ersten, OFF in der zweiten
Hälfte. Die Seeds 100300, 100400 und 100500 bestimmen D, E und F.
Die Codes verwenden keine Wortmerkmale oder Labels.

Die Einheitseingaben C–F und B-unit haben dieselbe Energie je Token
und höchstens 1 Spitzenwert vor der übernommenen Kalibrierung.
A und B behalten ihre ursprüngliche Energie, damit der Unterschied
zwischen ihnen ausschließlich in der Lernbarkeit der Eingabe liegt.
D-high und F-high erhöhen die L2-Norm explorativ auf die theoretische
anfängliche RMS-Norm von A und B, sqrt(W/3). Die Tabellen werden im
Pilot dicht repräsentiert.

## Gemeinsames Sprachtraining

A–F sowie B-unit laufen für die Seeds 13501–13503. D-high und F-high
laufen für Seed 13501. Alle 1.000er-Läufe verwenden 1.024 Updates
mit vier Geschichten, 90.112 reguläre Zielübergänge und die
H99-Reihenfolge. A, B und C laufen zusätzlich mit 10.000 Zellen,
128 Updates und Seed 13501. Die 256 Trainingsgeschichten und je 64
Validierungs- und Testgeschichten verwenden dasselbe 135er-Vokabular.

Wir messen NLL über alle Positionen, Verb-NLL, vollständige Paare,
freie Fortsetzungen und Testwerte mit ausgeschalteter Schreibung.
Wir berichten das RMS der Merkmalsdifferenz gegenüber dem Start
auf allen 22 Validierungspositionen und Auslesezellen. Die anfängliche
Merkmals-RMS ordnet die Differenz ein. Die Veränderung der Inputamplituden
wird separat geprüft. Kleine Differenzen können mit niedriger Qualität
einhergehen.

Primär vergleichen wir A und B. Ziel sind je Seed mindestens vier
zusätzliche vollständige Testpaare bei höchstens 0,03 Nats je Ziel
höherer Gesamt-NLL. Dieselbe Schwelle berichten wir für C–F explorativ.

## Erster Update aus H98

Je Seed erfolgt nach den exakt reproduzierten H98-Fits All und Raw
derselbe erste Viererbatch einmal regulär und einmal mit eingefrorener
Eingabe. Beide Läufe trainieren Graph, Zellparameter und Kopf mit
denselben Ausgangsgradienten. Der ursprüngliche gefittete Kopf liest
auch nach Training die veränderten Merkmale aus. So trennen wir die
unmittelbare Änderung der Eingabetabelle von den ebenfalls vorhandenen
Änderungen an Graph, Zellen und Lesekopf.
