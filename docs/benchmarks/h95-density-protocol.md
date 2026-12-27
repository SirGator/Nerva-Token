# H95 · Dichte der Kontextziele im Trainingsmaterial

**Vor der Messung festgelegt.** Wir ändern die statistischen Beziehungen
im Text. Der [native Fast-Trainer aus H94](h94.md) lernt weiterhin
jede nächste Position mit demselben Gewicht.

## Ein Farbspiel mit drei Hinweisen

> Mia zieht Rot, Jan Blau und Leo Rot. Nun ruft Mia Rot, Jan Blau und Leo Rot.

Eine Folge umfasst mit Start- und Endmarke 23 Tokens. Die gezogenen
Farben an den Positionen 3, 6 und 9 variieren unabhängig zwischen
Rot und Blau. Die Rufe stehen an den Positionen 14, 17 und 20.
Für jeden Hinweis liegen also zehn Tokens zwischen Hinweis und Ruf.
Die Startmarke hat Position 0.

- **Dense** koppelt alle drei Rufe an die jeweils gezogene Farbe.
- **Sparse** koppelt nur den dritten Ruf. Für denselben Anfang treten
  die vier möglichen Kombinationen der ersten beiden Rufe gleich
  häufig auf. Die Personen dürfen beliebige Farben rufen.

Wir nehmen acht Namen. Zu jedem der acht möglichen Startnamen $i$
verwenden wir in zyklischer Reihenfolge die Namensindizes $(i,i+1,i+2)$
im Training, $(i,i+2,i+6)$ in der Validierung und $(i,i+3,i+5)$ im
Test, jeweils modulo acht. Jede Dreiergruppe erhält alle acht
Kombinationen der gezogenen Farben. Training enthält je vier Zeilen
pro Anfang, bei Dense vier identische Folgen. Sparse hat 256 verschiedene
Folgen, Dense 64. Beide Trainingsmengen haben je 256 Folgen. Die
Häufigkeiten sämtlicher zusammenhängender Tokenfenster bis Länge elf
sind gleich. Die beiden Testmengen verwenden die vollständige Kopplung
und je 64 Folgen für beide Varianten.

## Budget und Entscheidung

Fast hat 128 Neuronen, vier Schichten, Grad 16, vier Ticks je Eingabe
und Schreibskala 0,65. Wir paaren fünf Initialisierungen (13501–13505)
und mischen mit demselben Strom ab Seed 95100. In 16 Durchgängen mit
je 64 Updates zu vier Folgen ergeben sich 90.112 Zielübergänge pro Modell.
Graph-Lernrate 0,0001 und Kopf-/Embedding-Lernrate $0{,}003\cdot64/(N/4)$
sowie die Initialisierung folgen H94. Wir prüfen vor und nach Training
mit dem richtigen Präfix sowie nach Training bei abgeschalteter Schreibung.
Die Validierung nach vier Durchgängen verändert die Trainingsdauer nicht.

**Primär** messen wir, wie oft das Modell nach 16 Durchgängen beim
dritten Ruf beide möglichen Antworten im jeweils selben Kontext korrekt
vorhersagt. Diese Zuordnung ist in beiden Trainingsmengen zuverlässig.
Zwei Testfälle eines Paars unterscheiden sich nur bei der betreffenden
gezogenen Farbe und ihrem Ruf. Pro Modell und Position gibt es 32 Paare.
Der höchste Score über den ganzen Wortschatz entscheidet. Wir berichten
die Differenz Dense minus Sparse je Seed und im Mittel. Als diagnostische
Größen zählen die zwei zusätzlichen Positionen, Einzelworttreffer, Verlust
und die mittlere Differenz zwischen dem Score der richtigen und der
anderen Farbe. Ein identischer Scorevektor für beide Hälften eines
Paars erzielt im Mittel die Differenz null.

Ein möglicher Anschluss bei ausbleibendem Abruf prüft dieselbe Aufgabe
mit 1.000 Neuronen und den ersten drei Seeds. Dieser Lauf wird getrennt
ausgewertet. Die Aufgabe prüft Kontextnutzung bei vorgegebenem Präfix.
Die verringerte Zahl verschiedener vollständiger Folgen und die geringere
Ungewissheit der ersten beiden Antworten bei Dense gehören zum Eingriff.
