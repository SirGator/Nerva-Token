# H108 · Strukturelle Entwicklung bei direkter Sprachein- und -ausgabe

Wir prüfen, ob der Einsatz der vorhandenen Lern- und Wachstumsregeln
bei gleicher Zahl verarbeiteter Trainingsbeispiele die Vorhersage
verbessert. Die Frage betrifft zunächst die Lernkurve auf der
Validierung. Ein Vergleich bei einer vorab festgelegten Zielqualität
und neuen Testpassagen würde eine gesonderte Bestätigung verlangen.

## Vergleich

Pro Korpus verwenden wir drei identische Starts je Bedingung
(14101, 14102, 14103), die regionale Anfangsstruktur broad mit
1.000 Zellen und 16.000 Synapsen, vier Schritte, 2.048 verschiedene
Trainingstexte und 1.024 Updates. Bei Geschichten nehmen wir den
[ausgewählten Trainingslauf](direct-data.md) mit Startfaktor 2
und Temperatur 0,08, bei [Buchtext](direct-book.md) Faktor 3 und
Temperatur 0,02. Die Lernrate ist 0,008. Der Zellbias wird pro
Zelle, die Rückkopplungsstärke gemeinsam gelernt. Die Reihenfolge
ist für alle Arme identisch. Wir vergleichen nach 22.528, 45.056
und 90.112 Trainingszielen.

| Arm | Lokales Oja-Lernen | Neue Relais und Pruning | Neue Kontakte aus Aktivität |
|---|---|---|---|
| fixed | aus | aus | aus |
| oja | an | aus | aus |
| growth | an | an | aus |
| formation | an | aus | an |
| full | an | an | an |

Die drei Phasen werden nach 256 und 512 Updates umgeschaltet.
Alle Arme trainieren langfristige Graphgewichte und Zelleigenschaften.
In allen Phasen bleiben kurzfristige Synapsenspuren aktiv. Für
Oja-Lernen verwenden wir die bisherige Basisrate 0,0005, für
Neurogenese höchstens 64 zusätzliche Zellen in der Entwicklung und
für Pruning höchstens eine Entfernung pro Update in der Entwicklung
und zwei in der Stabilisierung. Die Schranken für Gewicht und
Wichtigkeit folgen dem [H101-Training](h101-training.md). Im
Fine-Tuning bleibt die Struktur fest.

## Bildung fehlender Kontakte

Bei jedem 16. Update in Entwicklung und Stabilisierung ziehen wir je
Ausgabeneuron 32 interne Quellkandidaten ohne Wiederholung. Die
Quelle kann auch eine bereits gewachsene Zelle sein. Jede vorhandene
Verbindung ist ausgeschlossen. Wir verwenden die schon berechneten
vier Trajektorien dieses Batches. Jede liefert 88 tatsächliche
Übergänge. Die Korrelation über Sequenzgrenzen wird ausgeschlossen.
Die Auswahl sieht weder Zieltoken noch Fehlergradienten. Der
Framework-Beobachter verlangt eine positive Kovarianz von mindestens
10⁻⁸ zwischen dem vorigen Betrag der Quellaktivität und dem aktuellen
Betrag der Zielaktivität. Wir erlauben eine Kante je Ziel und Fenster,
höchstens 16 neue Kontakte in einem Entwicklungsfenster und acht
bei der Stabilisierung. Die Anfangsstärke beträgt 0,02.

## Auswertung

Primär vergleichen wir full und fixed je Start bei 1.024 Updates.
Als Kandidat gilt eine Senkung der Buch-NLL um mindestens 0,02 Nats
im Mittel und in allen drei Starts in dieselbe Richtung. Für die
Geschichten verlangen wir denselben Verlustgewinn ohne Rückgang der
Gesamtzahl gültiger freier Paare. Wir dokumentieren die Zwischenstände,
die Zahl der tatsächlich angewandten Änderungen, das Endbudget und
die Teilvergleiche. Der anfängliche Graph und die Trainingsdaten
sind gleich. Die Rechenkosten nach der Änderung und die endgültige
Parameterzahl dürfen abweichen und werden mitberichtet. Der Vergleich
mit und ohne neue Kontakte vermischt den Effekt der Auswahlregel mit
der Änderung des Kantenbudgets.
