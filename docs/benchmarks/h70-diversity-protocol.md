# H70-K · Ein gemeinsamer Lesekopf für unbekannte Füllfolgen

[H70-J](h70-continuous.md) zeigte im Zusatztest, dass ein Kopf eine
einzelne bekannte Störfolge gut kompensieren kann. H70-K prüft, ob
allein eine größere Vielfalt von Störfolgen beim Kopftraining den
Abruf und das Ersetzen bei unbekannter Reihenfolge verbessern.

## Kontrollierter Vergleich

Wir übernehmen die 128 Neuronen, 2.048 Kanten, vier internen Schritte,
die lokale Schreibregel aus F und den Erhalt 0,9995 aus J. Offenes Lesen
gilt im gesamten Verlauf. Zusätzliche Übertragungsdynamik bleibt aus.
Die zwei Abfragebedingungen sind Open (aus Ruhe, nur die Spur übernehmen)
und LiveOpen (vollständigen Zustand nach dem Schlussmarker übernehmen).
Jede Frage verzweigt vom selben Zustand. Wir trainieren pro Graph,
Abfragebedingung und Trainingsplan genau einen linearen Ridge-Kopf.
Dieser Kopf bleibt für alle Abfragen, Längen und Füllfolgen fest.
Er erhält allein die neuronale Antwort. Das Netz erfährt weder die
Füllerkennung noch die Rolle einzelner Tokens.

Alle Pläne verwenden die 54 Trainingsbelegungen aus F in vier Rotationen
und für jedes der 216 Präfixe alle drei Längen 0, 16 und 64. Wie in
[H70-F](h70-joint-protocol.md) werden nur Änderungen innerhalb der
Trainingsmenge verwendet. Pro Länge gibt es 216 unveränderte Präfixe
und 1.160 Änderungen. Mit den Gewichten sechs für die vier ursprünglichen
Antworten, drei für den geänderten Wert und eins für die übrigen
Antworten sind das 36.432 gewichtete Zeilen je Kopf über alle Längen.
Nur die Zuordnung der Störfolgen zu den 216 Präfixen variiert.

| Plan | Verschiedene Folgen | Präfixe je Folge | Zuteilung |
|---|---:|---:|---|
| Legacy | 4 | 54 | Wie J, fest nach Rotation mit Seeds 731, 733, 739, 743 |
| D1 | 1 | 216 | Gemischt |
| D4 | 4 | 54 | Gemischt |
| D24 | 24 | 9 | Gemischt |
| D216 | 216 | 1 | Gemischt |

Für die vier D-Pläne verwenden wir drei Wiederholungen mit je einem
eigenen Vorrat von 216 Folgen (Seeds 3001–3216, 4001–4216, 5001–5216).
Pro Wiederholung mischen wir die Indizes 0 bis 215 mit dem vorhandenen
Fisher-Yates-Verfahren und SplitMix64 mit Seed 2501, 2502 bzw. 2503.
Jedes Präfix erhält den gemischten Index modulo der Zahl der Folgen.
Damit sehen alle D-Pläne derselben Wiederholung dieselbe Zuordnung zu
den 216 Indizes und nutzen verschachtelte Teilmengen des Vorrats. Eine
16er-Folge ist immer der Anfang derselben 64er-Folge. Jede Folge besteht
aus unabhängig gemischten Viererblöcken aller Schlüssel. Legacy bleibt
als historische Referenz separat. Der direkte Vergleich zur Vielfalt
ist D216 gegen D4, weil bei beiden die Zuteilung gemischt ist.

## Test und Entscheidung

Die zehn neuen Graphen 2201–2210 sehen dieselben 15 Testbelegungen in
16 vom Training getrennten Reihenfolgen. Wir testen jeden der vier
möglichen Schlüssel mit beiden alternativen neuen Werten. Wie in J
können geänderte Endbelegungen mit dem Training überlappen. Für jede
Prüfung laufen alle Köpfe auf denselben Antwortvektoren.

- **Haupttest** mit 16 neuen gemischten Folgen, Seeds 2301–2316.
- **Belastungstest** mit vier periodischen Folgen, IDs 2401–2404.
  Wir wiederholen die aufsteigende Schlüsselfolge um 0, 1, 2 oder 3
  Stellen nach links rotiert. Auch hier enthält jeder Viererblock alle
  Schlüssel genau einmal.

Alle 672 unterschiedlichen Trainings- und Testfolgen einschließlich
Legacy werden auf Eindeutigkeit schon bei Länge 16 geprüft. Länge null
ist absichtlich gleich. Die beiden Testmengen werden getrennt bewertet.

Wir verwenden die [Zähler aus E](h70-update-protocol.md) mit 960
Änderungsfällen pro Zelle. Für einen vollständigen Fall müssen die
vier ursprünglichen Antworten und alle acht Antworten in den beiden
Alternativen stimmen. Wir mitteln je Graph über die Füllfolgen einer
Testmenge und über die drei Wiederholungen jedes D-Plans. Ein Kriterium
gilt für eine Testmenge und eine Abfragebedingung, wenn es bei mindestens
acht von zehn Graphen erfüllt ist. Die Wiederholungen zählen als
gepaarte Trainingsbedingungen innerhalb eines Graphen.

1. **Primär** muss D216 gegenüber D4 bei 64 mindestens fünf Prozentpunkte
   mehr vollständige Fälle erzielen. Bei 0 und 16 darf der Rückstand
   jeweils höchstens drei Punkte betragen. Bei 64 darf der Anteil der
   Fälle mit beiden neuen Werten richtig (paired_update) höchstens
   drei Punkte sinken.
2. **Abruf** verlangt bei 64 mindestens zehn Punkte mehr vollständig
   richtige ursprüngliche Vierergruppen für D216 gegenüber D4.
3. **Historische Referenz** verlangt bei 64 mindestens fünf Punkte mehr
   vollständige Fälle für D216 gegenüber Legacy.

D1 und D24 zeigen den Verlauf. Es erfolgt keine Auswahl anhand der
Testdaten. Als zusätzliche Diagnose zählen wir, wie viele der 240
ursprünglichen Vierergruppen für denselben Kopf bei **jeder** Füllfolge
einer Testmenge nach 64 Tokens stimmen. Hier muss für jeden Schlüssel der
Zielwert einen strikt höheren Score haben als jeder andere Wert.
Zusätzlich erfassen wir die Schnittmenge mit den bei Länge null strikt
richtigen Gruppen. Diese Diagnose hat keine eigene Entscheidungsschwelle.
Sie prüft die Robustheit auf genau den gemessenen Folgen.
