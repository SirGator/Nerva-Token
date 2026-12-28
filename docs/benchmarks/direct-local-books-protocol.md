# Hilft die lokale Wahl von E- und I-Quellen bei natürlicher Prosa?

Beim [kleinen Satzmodell](direct-local-credit.md) verbesserten lokal
entstandene Kontakte den Lernerfolg bei gleichem Datenbudget. Hier
übertragen wir die Regel auf die direkte [Bücherstudie](direct-passes.md).
Das Vokabular besteht aus 135 BPE-Einheiten. Jede hat ein eigenes
Eingabe- und Ausgabeneuron. 256 innere Zellen, Profil loop, vier
Schritte pro Token, weiches Routing (0, 0,5), Temperatur 0,02 und
synaptische Spuren wie bei der Bücherreferenz.

## Kontrolle und Eingriff

Ein Durchgang in der Reihenfolge interleaved mit Mischstart 94100.
16 Blöcke je Fenster, je 23 Tokens und 22 Ziele. Alle Netzwerke sehen
360.448 Ziele. Jeder Block beginnt aus Ruhe, innerhalb des Blocks läuft
das Netz durch. Umschaltung nach Fenster 256 und 512, Lernraten des
gemeinsamen Trainings 0,008, 0,004 und 0,0016. Bewertet wird die NLL
in Nats pro Ziel bei gegebenem Präfix. Top-1 bleibt eine Nebenmetrik.

* fixed ist die direkte Referenz mit 32.000 Synapsen und gemeinsamem
  Training aller 1.024 Fenster.
* local startet ohne die 10.800 Kontakte vom inneren Netz zu den
  Ausgaben. Während der ersten 80 Fenster entwickeln sich nur diese
  Verbindungen und die Grundströme der Ausgaben. Jeder Empfänger
  darf pro Fenster eine der 256 inneren Quellen auswählen. Bis zu
  80 Eingänge, keine Auffüllung fehlender Kontakte.
* random übernimmt Entstehungszeit, Empfänger und Vorzeichen jedes
  neuen Kontakts aus local. Aus allen noch freien Quellen dieses
  Vorzeichens wird zufällig gewählt. Gewichte und Grundströme werden
  anhand der eigenen Aktivität gelernt.
* structure und random-reset setzen die neuen Gewichte und erlernten
  Grundströme vor Fenster 81 auf null. Die jeweiligen Kontakte bleiben.

Die [Regel](direct-local-stories.md) sieht die abgegebene Quellaktivität
vor dem letzten Schritt des aktuellen Tokens, die freie Antwort f des
Empfängers und danach z am zugehörigen Rezeptor des Folgetokens. Die
Kovarianz mit z − f, orientiert nach dem Vorzeichen der Quelle, entscheidet
über Bildung und Gewicht. Rate 0,003, Gewichtsgrenze 0,5, Varianzschutz
0,0001 und Grundstromanpassung um 0,1 mal den Mittelwert von 0,5 z − f.
Das letzte Token jedes Blocks wird dafür ebenfalls eingespeist. Wir
protokollieren die Zahl der Schritte und die zusätzlich nötige Berechnung
der Vorzeichenvorlage für random. Ab Fenster 81 trainieren alle vier
Eingriffe auf derselben restlichen Folge mit 944 gemeinsamen Updates
einschließlich der Zellbiaswerte. Die feste Referenz erhält also 80
gemeinsame Updates mehr. Der Vergleich mit passenden Zufallsquellen
isoliert die Quellwahl innerhalb der lokalen Entwicklung.

## Vorab festgelegte Auswertung

Training und Validierung verwenden [dieselbe Aufteilung](direct-library-protocol.md)
auf acht und drei Bücher. Alle fünf Bedingungen auf 16410 bis 16412,
Validierung nach 80, 256, 512 und 1.024 Fenstern. Nur der letzte
Mittelwert über je drei Validierungsbücher und Starts wählt zwischen
local und structure, Gleichstand zugunsten local.

Erst nach dieser Wahl werden die gewählte Variante, ihre passende
Zufallskontrolle und fixed auf 16413 bis 16417 neu ausgebildet und
auf den ersten je 512 Blöcken aus pg135, pg205, pg2376 und pg2680
[geprüft](direct-local-books.sha256). Diese vier Werke gehören weder
zum Training noch zur Validierung oder den bisherigen Testbüchern
dieser direkten Reihe. Es gibt im Projekt weitere Korpusstudien.
Doppelte dekodierte Prüfblöcke führen zum Abbruch.

Ein Vorteil erfordert je Vergleich mindestens 0,02 Nats geringere
mittlere NLL, positive Differenz auf mindestens vier der fünf
Graphen und auf mindestens drei der vier Bücher. Beide Vergleiche
werden getrennt ausgewiesen. Diagnostisch messen wir die Testleistung
ohne neue synaptische Spuren, die Häufigkeitsmodelle bis Ordnung
vier, die Kontaktverteilung, Zeit und Speicher. Das Experiment prüft
den Transfer auf kurze Textblöcke, freie Langtextqualität bleibt offen.
