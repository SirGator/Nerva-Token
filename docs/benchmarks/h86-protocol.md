# H86 · Wodurch begrenzt sich der Transfer auf unbekannte Paare?

**Vor den neuen Läufen festgelegt.** Wir verwenden dieselben zehn
Initialisierungen und dieselben Testgeschichten wie in [H85](h85.md).
So lassen sich Unterschiede je Initialisierung bilden und die
Ausgangswerte anhand der vollständigen Ausgaben überprüfen. Dies ist
eine Anschlussuntersuchung am bekannten Testdesign.

## Hauptvergleich

Das Ziel ist die exakte, frei erzeugte Folge aller sieben Tokens einer
im Training ausgelassenen Kombination aus Tier und Jahreszeit. Wie bei
[H85 Reweighted](h85-transfer-protocol.md) werden dabei die einzelnen
Tier- und Jahreszeithäufigkeiten ausgeglichen. Der primäre Zwischentext
enthält bei 64 Tokens alle acht neutralen Sätze je zweimal (Balanced).

| Lauf | Neuronen | Trainingsgeschichten | Eingriff |
|---|---:|---:|---|
| Referenz | 128 | 48 | H85 Fast |
| A | 128 | 144 | mehr verschiedene Geschichten |
| B | 256 | 48 | größeres Netz |
| C | 256 | 144 | beide Änderungen |
| D | 128 | 48 | gemeinsames Training von Graph, Embeddings und Auslese |
| E | 128 | 48 | vorhandene H83-Prognose beeinflusst lokale Schreibstärke |

A, B, C und die Referenz werden mit drei Schreibbedingungen gekreuzt.
Die passive Prognose (Observe) muss als Fast die Referenz von H85
wortgenau reproduzieren. Predict und Mirror verwenden die vorhandene
[H83-Regel](h83.md) in üblicher und umgekehrter Richtung. Sie führen
dieselbe Prognose mit demselben Zustandsbudget aus. Die Grundskala
bleibt 0,65. Die tatsächliche Schreibstärke darf sich ändern. Der
Vergleich mit Mirror prüft zusätzlich die Richtung der Modulation.
Ein Vorteil gegenüber Fast allein würde die Richtung nicht isolieren.

Alle Zellen nutzen vier Schritte pro Token, vier Schichten, Grad 16 und
dieselbe Ridge-Regularisierung. Bei 256 Neuronen wachsen auch die
Embeddingbreite von 33 auf 65, die Merkmalszahl des Kopfes von 128
auf 256 und die Kantenanzahl von 2.048 auf 4.096. Gleiche Seeds
erzeugen bei anderer Größe andere Initialwerte. B und C prüfen die
Größe des Gesamtsystems. Das Rechenbudget steigt.

Das H85-Training mit 48 Geschichten ist eine echte Teilmenge des
größeren Trainings. Wir setzen den ursprünglichen Generator nach den 48
Trainings- und 24 Testgeschichten fort, schließen die 24 Testgeschichten
aus und ergänzen 96 weitere Geschichten mit eigenen ersten vier Sätzen.
Die Menge möglicher Tier-Jahreszeit-Paare und die Längen 0, 16 und 64
bleiben unverändert. Mehr Daten variieren hier die Ablenkung.
Ein fehlendes Paar bleibt auf jeder Länge ausgeschlossen.

## Auswertung

Je Initialisierung zählen wir bei 24 Geschichten und sechs einzeln
ausgelassenen Kombinationen 144 Fälle. Für A, B, C, D und E bestimmen
wir die Differenz zur jeweiligen Referenz in Prozentpunkten. Ein
konsistenter Vorteil verlangt mindestens fünf Prozentpunkte in wenigstens
acht von zehn Initialisierungen. Für eine richtungsspezifische Wirkung
von E muss die Schwelle zusätzlich gegen Mirror erreicht werden.
Die Wechselwirkung ist der Zugewinn von C abzüglich der Zugewinne von
A und B. Wir berichten die Einzelwerte. Die Schwellen sind praktische
Entscheidungsregeln, kein Signifikanztest.

Zusätzlich betrachten wir dieselben Fälle mit zufällig mit Zurücklegen
gezogenen Zwischensätzen (Drawn). Im Größenvergleich prüfen wir auch
das ungewichtete Auslassen (Holdout) und das Training mit allen Paaren
(Full). Diese Ergebnisse dienen der Diagnose. Die Kriterien werden
nicht nachträglich auf die günstigste Zelle verschoben.

D nutzt die tatsächlichen lokalen Schreibereignisse von Fast. Vor
der Messung werden Optimierung, Schrittzahl, Kontrolllauf und
Gradientenprüfung gesondert dokumentiert. Eine Ableitung durch einen
Lauf ohne diese Spuren würde eine andere Fragestellung beantworten.
