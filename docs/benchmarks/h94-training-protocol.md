# H94 · Gemeinsames Fast-Training mit nächstem Token als Ziel

[H87](h87-resources.md) hat an der Million einen Optimiererschritt mit
einem Aktivitätsverlust geprüft. H94 verwendet die 4-Tick-Fast-Dynamik
für die reguläre Vorhersage des nächsten Tokens. Die Kreuzentropie
aktualisiert den nativen Softmax-Kopf, die Einbettungen, plastische
Kantengewichte sowie den gemeinsamen Zustandsfaktor und Bias. Die harten
lokalen Schreibentscheidungen werden beim Ableiten auf dem ausgeführten
Zweig festgehalten. Der Vergleich nutzt die vorhandene lokale Regel.

## Daten, Größe und Budget

Das [Korpus](../../examples/fast_language/corpus.rs) enthält ursprüngliche,
synthetisch erzeugte deutsche Texte. Jede Folge hat 23 Tokens
einschließlich Anfang und Ende. Der Wortschatz umfasst 135 Tokens.
Im Test kann ein Tierverb an Position 19 nur dann eindeutig
vorhergesagt werden, wenn das Netz das Tier an Position 10 kennt.
Benachbarte Testfolgen unterscheiden sich jeweils nur im Tier und Verb.
Wir trennen die Vorlagenkombinationen der 256 Trainingsgeschichten von
den je 64 Geschichten für Validierung und Test. Die Berechnung verwendet
einen festen Teil der beiden letzten Mengen.

| Neuronen | Seeds | Schreibstärke | Updates × Folgen | Ziele | Val/Testfolgen |
|---:|---|---|---|---:|---|
| 1.000 | 13401–13403 | 0,65 und 0 | 128 × 4 | 11.264 | 24/24 |
| 10.000 | 13401–13403 | 0,65 und 0 | 128 × 4 | 11.264 | 24/24 |
| 1.000.000 | 13401 | 0,65 | 4 × 1 | 88 | 0/2 |

Jeder Lauf hat Grad 16, vier Schichten, vier Ticks je Eingabe und
Initialisierung nach derselben Größenregel. Bei 1.000 und 10.000 Neuronen
umfasst der Lauf zwei vollständige Durchgänge über die 256 Geschichten.
Ein deterministisches Mischen mit Seed 94100 legt die Reihenfolge fest.
Die Graph-Lernrate beträgt 0,0001. Die gemeinsame Lernrate für Kopf
und Einbettung beträgt `0,003 × 64 / Auslesebreite`. Der Kopf wird
mit der bereits vorhandenen Skalierung der Startgewichte nach Wurzel
der Breite initialisiert. Die kleinere Lernrate bei breiter Auslese ist
eine Startannahme und wurde auf diesen Tests nicht gesucht.

Der Nullarm setzt die Erhöhung der Spur auf null. Die übrigen
Schalt- und Übertragungsregeln bleiben Teil des Vorwärtslaufs.
Zum Schluss messen wir das trainierte Fast-Netz zusätzlich mit
Schreibstärke null, um die unmittelbare Wirkung der Spuren bei festen
Gewichten zu prüfen. Für die Million ist nur der kurze Fast-Lauf
vorgesehen. Die beiden Testtexte prüfen den Ausgabepfad vor und nach
mehreren Optimiererschritten. Sie begrenzen jede Qualitätsaussage.

## Messung

Wir protokollieren den Verlust in Nats pro Ziel, die Treffer des
späteren Verbs bei gegebenem richtigem Präfix, die Prozessspitze
des residenten Hostspeichers und die Zeit je Update. Die Validierung
läuft bei 0, 32, 64, 96 und 128 Updates. Der Test läuft bei 0 und am
Ende. Eine frei erzeugte Fortsetzung je kleinem Lauf zeigt den
Unterschied zur Metrik mit vorgegebenem Präfix. Ein additiv geglättetes
Bigramm lernt auf denselben bis dahin verarbeiteten Tokenpaaren.
Es ist eine einfache Referenz für lokale Statistik.

Primär prüfen wir, ob der Verlust auf getrennten Texten nach dem
gemeinsamen Training sinkt und ob die Zahlen über die vorab gesetzten
Budgets endlich bleiben. Die Gegenüberstellung der Schreibstärken
und Größen ist explorativ. Ein niedrigerer mittlerer Tokenverlust
kann aus der lokalen Grammatik kommen. Der getrennte Verbwert prüft
eine kontextabhängige Entscheidung in diesem Korpus.

## Längerer Anschlusslauf

Nach dem ersten 1.000er-Lauf legen wir eine längere Messung fest.
Der Testloss war bereits gesunken, während die Verbtreffer etwa
auf dem Niveau des Bigramms lagen. Wir trainieren 1.000 Neuronen
für 1.024 Schritte mit vier Geschichten pro Schritt. Das sind 16
Durchgänge über dasselbe Trainingsmaterial und 90.112 Zielübergänge
je Modell. Beide Schreibstärken verwenden dieselben drei neuen Seeds
13411–13413. Gewertet werden die Geschichten 32 bis 55 in Validierung
und Test, die in der Hauptmessung unbenutzt waren. Die fünf
Validierungspunkte sind 0, 256, 512, 768 und 1.024. Training und
Lernraten folgen der Hauptmessung.
