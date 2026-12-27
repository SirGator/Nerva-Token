# Welche Texte lohnen sich bei gleichem Lernbudget?

Eine niedrigere NLL auf einem einzelnen Buch kann von dessen Stil oder
Wortschatz abhängen. Wir vergleichen die Menge verschiedener Beispiele,
die Zahl der Quellen und die Reihenfolge der Daten. Die Untersuchung
betrifft kurze Ausschnitte englischer Prosa. Die Daten stammen aus
lokalen Kopien von Project Gutenberg. [SHA-256-Prüfsummen](direct-library.sha256)
legen die Ausgaben fest. Die Rohtexte bleiben außerhalb des Repositorys.

## Trennung

Wir verwenden die bisherige Normalisierung ab Zeichen 8.192 des
Buchkörpers und dieselben 135 Symbole. Der Tokenizer lernt ausschließlich
aus den ersten 8.192 Zeichen des Trainingsausschnitts von pg11. Vor
Beginn prüfen wir, dass diese Zeichen auch bei kleinstem Datenumfang
in den Trainingsblöcken enthalten sind.

* Training in fester Quellreihenfolge mit pg11, pg16, pg1342, pg1661,
  pg514, pg74, pg84 und pg2600. Jeweils die ersten 2.048 verschiedenen
  Blöcke von 23 Tokens. Im Training überspringen wir identische
  dekodierte Blöcke über alle Bücher hinweg.
* Validierung auf den ersten 256 Blöcken von pg12, pg45 und pg36.
* Bestätigung auf den ersten 512 Blöcken von pg46, pg76, pg345 und pg98
  nach Auswahl der Datenstrategie. Diese Bücher wurden für den direkten
  Vergleich zurückgehalten. Frühere Versuche anderer Modellfamilien
  können sie bereits verwendet haben.

Ein doppelter Block bei der Bewertung oder eine Kollision mit dem
Trainingsvorrat beendet die Messung. Die Blockgrenze setzt den
Netzzustand zurück. Innerhalb jedes Blocks sind alle 22 folgenden
Tokens Ziele. Die Auswertung nutzt das richtige Präfix. Sie misst
keine Qualität langer frei erzeugter Texte.

## Fünf Lernfolgen

| Kürzel | Unterschiedliche Blöcke | Verwendung |
|---|---:|---|
| single | 2.048 | Nur pg11, achtmal neu gemischt wie zuvor |
| diverse | 2.048 | Die ersten 256 pro Buch, achtmal neu gemischt |
| full | 16.384 | Einmal global gemischt |
| interleaved | 16.384 | Einmal pro Quelle mischen, dann je acht Beispiele mit einer zufälligen Permutation aller Quellen |
| blocked | 16.384 | Dieselben acht lokalen Mischungen nacheinander in Quellreihenfolge |

Wir verwenden den Datenstart 94100 unabhängig vom Netzwerkstart.
Die letzten drei Strategien unterscheiden sich ausschließlich in der
Reihenfolge. Der Vergleich diverse gegen single variiert die Quellen
bei gleicher Zahl verschiedener Blöcke. Der Vergleich full gegen diverse
ändert bei gleichen Quellen die Zahl der Wiederholungen und die
Abdeckung der Bücher.

## Graph und Messung

Die Auswahl aus dem [Versuch zur Rückkopplung](direct-balance-protocol.md)
legt den Graphen anhand der dortigen Validierung fest. Bei verfehlter
Auswahlschwelle verwenden wir die bisherige Referenz mit 1.000 Zellen
und 16.000 Synapsen. Vier Rechenschritte, individuelle Biaswerte,
Temperatur 0,02 und Lernraten 0,008, 0,004, 0,0016 bleiben gleich.
Jeder Lauf mit GPU-Training sieht 4.096 Batches zu vier Blöcken
und 360.448 Ziele. Die Gewichte im Graphen lernen in allen drei
Phasen. Die Struktur bleibt fest, damit die Datenwirkung messbar bleibt.
Nach 1.024 und 2.048 Updates wechseln die Phasen.

Wir messen die NLL pro Token und den Anteil richtiger nächster Tokens
je Buch zu Beginn sowie nach 1.024, 2.048 und 4.096 Updates. Zusätzlich
berichten wir den NLL-Rückgang pro 100.000 Ziele, Zeit und Speicher.
Die mittlere Validierungs-NLL nach 4.096 Updates über alle drei Bücher
und Starts 14801 bis 14803 entscheidet. Bei Gleichstand nehmen wir die
erste Strategie in Tabellenreihenfolge.

Die gewählte Strategie und single werden mit 14804 bis 14806 neu trainiert.
Bei identischer Wahl genügt ein Lauf pro Start. Für die Bestätigung muss
der Gewinner bei jedem Start im Mittel über alle vier Bücher besser sein
und der mittlere Gewinn mindestens 0,02 Nats betragen. Dieselbe Regel gilt
separat gegenüber einem Bigramm und je einem Modell mit bis zu drei und
vier aufeinanderfolgenden Tokens. Die Häufigkeitsmodelle zählen dieselben
einzigartigen Trainingsblöcke einmal, ohne Verbindungen über Blockgrenzen.
Die Unigramme erhalten einen Pseudozählwert pro Token, jede längere
Historie insgesamt zehn gemäß der nächstkürzeren Verteilung.
Wir prüfen auch den Effekt des Abschaltens neuer Spuren. Jeder
Vergleich gilt für das konkrete Datenbudget und die festgelegten Bücher.
