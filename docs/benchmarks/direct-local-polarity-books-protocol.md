# Welche Verbindungen helfen beim gemeinsamen Sprachtraining?

In der [Vorauswahl](direct-local-books-protocol.md) lagen die am
Empfänger lokal entwickelten Kontakte nach Zurücksetzen ihrer Stärke
bei 3,2491 Nats gegenüber 3,2638 bei Zufallsquellen und 3,2861 bei
fester Topologie. Gegenüber dem festen Modell ändern sich zugleich
die Topologie, die Anfangsstärken und der Beginn des gemeinsamen
Trainings. Wir trennen diese Einflüsse vor einer Architekturentscheidung.
Die unabhängige Prüfung der vorherigen Studie läuft zum Zeitpunkt
dieser Festlegung noch.

## Versuchsplan

Acht weitere Grundgraphen 16418 bis 16425. Alle erhalten die vorherige
Aufteilung auf acht Trainings- und drei Validierungsbücher, identische
Blöcke, Zeitpunkte, Lernraten und direkte Portzuordnungen. Die gemeinsame
Prüfung verwendet vier weitere Werke pg1497, pg3207, pg1232 und pg5827
mit je 512 Blöcken ([Prüfsummen](direct-local-polarity-books.sha256)).
Diese Titel bleiben bis zur Ausführung dieser Festlegung außerhalb der
direkten Versuche. Eine Überschneidung mit anderen Korpusstudien im
Projekt ist möglich. Es gibt keine Auswahl anhand dieser Messungen.

Ein lokaler Durchgang über die ersten 80 Fenster liefert pro Graph einen
Plan für neue Kontakte. Die Eingänge zu den Ausgaben sind dabei anfangs
leer. Wir erfassen die tatsächlichen Quellen, Empfänger, Vorzeichen und
Zeitpunkte. Für jeden belegten Platz ziehen wir außerdem eine zulässige
Zufallsquelle gleicher Polarität ohne Zurücklegen pro Empfänger.
Anschließend werden die neuen Beträge und Grundströme auf null gesetzt.
Die Auswahl enthält keinerlei Informationen aus späteren Fenstern.
Sie wird vor dem gemeinsamen Training jedes Faktors unverändert verwendet.

| Bedingung | Erregende Quellen | Hemmende Quellen | Gemeinsames Training |
|---|---|---|---|
| both | lokal | lokal | Fenster 81 bis 1.024 |
| excitatory | lokal | zufällig | Fenster 81 bis 1.024 |
| inhibitory | zufällig | lokal | Fenster 81 bis 1.024 |
| neither | zufällig | zufällig | Fenster 81 bis 1.024 |
| late | ursprüngliche, Betrag null | ursprüngliche, Betrag null | Fenster 81 bis 1.024 |
| zero | ursprüngliche, Betrag null | ursprüngliche, Betrag null | Fenster 1 bis 1.024 |
| fixed | ursprünglich | ursprünglich | Fenster 1 bis 1.024 |

Bei late werden die ersten 28.160 Ziele ausgelassen. Diese Diagnose
verarbeitet nur 332.288 Ziele. Die vier gekreuzten Bedingungen teilen
die Zeit der Quellbildung, die bei separater Nutzung zu jeder
Bedingung hinzukäme. Die Verteilung der Polaritäten über die Empfänger
ist in diesen vier Bedingungen gleich. Sie kann von derjenigen des
ursprünglichen Graphen abweichen. Die historischen Zufallskontrollen
erhalten keine Änderungen.

## Messung

Primär die mittlere NLL in Nats pro nächstem Token bei vorgegebenem
Präfix, ohne Einschränkung der 135 möglichen Ergebnisse. Alle finalen
Kontraste zuerst pro Graph und Buch. Ein positives Vorzeichen steht
für geringeren Verlust durch die genannte Änderung.

* Beitrag erregender Quellwahl als Mittel der Differenzen
  neither − excitatory und inhibitory − both.
* Beitrag hemmender Quellwahl als Mittel der Differenzen
  neither − inhibitory und excitatory − both.
* Zusätzlicher gemeinsamer Nutzen als
  excitatory + inhibitory − neither − both.
* Weitere Kontrollen sind fixed − zero für die Initialisierung,
  late − zero für das frühere Training und late − neither für die
  verbleibenden Unterschiede des Kontaktplans. Die letzte Differenz
  umfasst Zahl, Verteilung und Zuordnung der zufälligen Kontakte.

Diese Mechanismenkontraste gelten bei mindestens 0,005 Nats und
positivem Unterschied auf sechs von acht Grundgraphen und drei von
vier Büchern als praktisch auffällig. Für die strengere Frage nach
einem Vorteil des gesamten Verfahrens bleibt die Grenze 0,02 Nats
gegenüber **jeder** der Bedingungen neither, fixed und zero, mit
gleicher Konsistenz über Graphen und Bücher. Ein Zusammenwirken
mit umgekehrtem Vorzeichen wird separat berichtet. Weitere
Diagnosen sind der Zeitverlauf, Top-1, Abschalten neuer Spuren
bei der Prüfung sowie Zeit und Speicher. Die Ergebnisse beziehen
sich auf eine Modellgröße, ein Datenbudget und eine feste Reihenfolge.
