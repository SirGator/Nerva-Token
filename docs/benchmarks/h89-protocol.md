# H89 · Verbessert die Auswahl von Trainingsgeschichten die freie Fortsetzung?

**Pilotplan vor der Leistungsmessung.** Wir ändern die Auswahl ganzer
Geschichten. Die Reihenfolge der ausgewählten Beispiele im Training
bleibt nach Geschichtenindex sortiert. Alle Varianten verwenden die
[Fast-Regel und den gemeinsamen linearen Lesekopf aus H85](h85-protocol.md).
Graph und Einbettungen sind fest. Jeder Lesekopf standardisiert ausschließlich
seine eigenen Trainingszeilen und bewertet das ganze Vokabular.

## Getrennte Daten

Wir ziehen für jede Geschichte 16 Sätze mit Zurücklegen aus den acht
neutralen H85-Sätzen. Die ersten vier Sätze unterscheiden sich als Folge
bei allen 84 Geschichten. Unter vier aufeinanderfolgenden Gruppen von
Zufallsstarts ab 89001 war 89013 die erste mit dieser Eigenschaft.
Diese Prüfung verwendet keine Netzwerkantworten.

| Gruppe | Startwerte für H85 `draw` | Geschichten |
|---|---|---:|
| Auswahlvorrat | 89013 und 89014 | 48 |
| Validierung | erste zwölf aus 89015 | 12 |
| Test | 89016 | 24 |

Die Geschichten aller Gruppen sind für alle Varianten und Netzgrößen
identisch. Die sechs Tier-Jahreszeit-Kombinationen sind im Training
vollständig vertreten. Wir trainieren jede ausgewählte Geschichte mit
16 und 64 Zwischentokens sowie einmal alle sechs Anfänge ohne Zwischentext.
Auf Validierung und Test werden immer 64 Zwischentokens verwendet.
Ein Treffer verlangt alle sieben frei generierten Tokens. Das ergibt je
Initialisierung 144 Testfälle.

## Auswahl

Wir mischen die 48 Indizes mit Fisher-Yates und SplitMix64 ab
`Netzseed + 890000`. Die ersten vier Geschichten bilden den gemeinsamen Start,
die weitere Reihenfolge entscheidet Gleichstände. Bei zwei Geschichten
ist der Abstand die Summe der absoluten Differenzen ihrer acht
Satzhäufigkeiten plus das Vierfache derselben Summe für ihre ersten
vier Sätze. So haben beide Trainingslängen das gleiche Höchstgewicht.

- **Random** nimmt die ersten zwölf der gemischten Indizes.
- **Diverse** fügt achtmal die Geschichte mit größtem Mindestabstand
  zu allen bisher gewählten Geschichten hinzu.
- **Nearest** nimmt die ersten acht Validierungsgeschichten in ihrer
  ursprünglichen Reihenfolge. Zu jeder fügt es die nächstgelegene noch
  verfügbare Trainingsgeschichte hinzu. Dafür sind keine Modellantworten nötig.
- **Adaptive** trainiert nach vier und nach acht Geschichten je einen
  vorläufigen Kopf. Je Runde bewertet es alle zwölf Validierungsgeschichten,
  zuerst nach Anzahl falscher Fortsetzungen, bei Gleichstand nach Zahl
  falscher Tokens und schließlich nach kleinerem Index. Für jede der
  vier schwierigsten kommt die nächstgelegene noch verfügbare
  Trainingsgeschichte hinzu. Validierungsgeschichten können in beiden
  Runden als Suchziel dienen. Ihre Antworten gelangen nie in den Fit.
- **Full** nutzt alle 48 als zusätzliche Referenz mit höherem Budget.

## Entscheidung und Aufwand

Primär vergleichen wir **Adaptive mit Random bei 128 Neuronen**. Die
Auswahl gilt im Pilot als konsistent besser, wenn sie bei mindestens
acht der zehn Initialisierungen mindestens fünf Prozentpunkte mehr
exakte Treffer erreicht. Das sind mindestens acht von 144 zusätzlichen
Treffern je Netz. Alle anderen Vergleiche sind diagnostisch. Insbesondere
prüft Nearest die Nutzung der Validierungstexte ohne Fehlerrückmeldung.
Wir berichten alle Varianten und wählen keinen Gewinner anhand des Tests.

Die Seeds 12901–12910 werden bei 128 und 256 Neuronen gepaart. Die ersten
drei laufen zusätzlich bei 1.000 Neuronen als explorativer Größenvergleich
für H92. Auswahl und Testdaten bleiben beim Größenwechsel unverändert,
außer dass Adaptive auf unterschiedliche Modellfehler reagieren kann.

Die einmal berechneten H85-Trainingsaktivitäten können über alle Fits
einer Initialisierung geteilt werden. Für den Einzelbetrieb berichten wir
die erforderlichen Eingabetokens bei Wiederverwendung dieser Aktivitäten
und die Zeilenzahl aller Fits. Je Geschichte fallen 6 × (31 + 79)
Eingaben an, dazu einmal 6 × 15 ohne Zwischentext. Ein Eingabetoken
benötigt vier Takte. Adaptive benötigt zusätzlich 2 × 12 × 6 × 79
Eingaben für freie Validierung und zwei weitere Fits. Wir trennen diese
von den 24 × 6 × 79 identischen Testeingaben und benennen den Aufwand
für Satzstatistiken separat. Tokenzahlen ersetzen keine Laufzeitmessung.

## Explorative Ergänzung nach der Hauptmessung

Bei 1.000 Neuronen erreichten bereits alle Varianten mit zwölf Geschichten
die Höchstquote. Wir prüfen deshalb zusätzlich die ersten 1, 2, 4, 8 und
12 Geschichten derselben Zufallsreihenfolge je Seed 12901–12903. Die
Trainingslängen und der einmalige Block ohne Zwischentext bleiben gleich.
Bei zwölf Geschichten muss jede erzeugte Folge dem Random-Arm entsprechen.
Da wir denselben Test wiederverwenden, ist dieser Vergleich explorativ.
