# H85 · Ändert ein früher Kontext die frei erzeugte Fortsetzung?

**Vor der ersten Leistungsmessung festgelegt.** [H84](h84.md) prüfte die
Rekonstruktion alter Werte. Hier entscheidet die tatsächlich erzeugte
Fortsetzung. Die Netzwerkzustände laufen nach dem letzten Eingabewort
weiter. Weder ein zusätzlicher Abrufreiz noch die explizite Ausgabe des
früheren Inhalts sind vorgesehen.

## Zwei unabhängige Folgen desselben Anfangs

Die sechs Anfänge in einer Gruppe unterscheiden sich nur bei Tier und
Jahreszeit. Ein Beispiel mit verkürztem Zwischentext ist

> Es ist Winter. Der Hund wartet. Ein Licht flackert. Jetzt

Die Sollfortsetzung lautet „bellt er. Draußen schneit es.“. In der
synthetischen Welt bellt der Hund, der Hahn kräht und der Frosch quakt.
Im Winter schneit es, im Sommer donnert es. Die Wetterregel ist eine
Konvention des Korpus. Die Fortsetzung enthält keines der fünf
Kontextwörter. Punkte zählen als einzelne Tokens.

Für jede Gruppe bleiben Zwischentext und Schlusswort in allen sechs
Fällen identisch. Wir mischen Blöcke von acht neutralen Sätzen zu je
vier Tokens. Wir trennen die Geschichten für Training und Test bereits
an den ersten vier Sätzen und verwenden bei Bedarf längere Ausschnitte
derselben Geschichte. Wir trainieren mit 48 Geschichten nach 16 und 64
Zwischentokens sowie mit den sechs Anfängen ohne Zwischentext. Wir
testen 24 andere Geschichten nach 16, 32 und 64 Zwischentokens.
32 prüft zusätzlich eine ungesehene Länge. Länge 0 wird nur als
Trainingskontrolle berichtet.

## Training und Generierung

Zehn Initialisierungen (12201–12210) der H84-Ringtopologie mit 128
Neuronen und 2.048 Kanten, vier interne Schritte pro Wort oder Punkt.
Das Vokabular wird auf die Wörter der Aufgabe erweitert. Der Graph
und die Embeddings bleiben fest. Ein gemeinsamer linearer Ridge-Kopf
pro Netz und trainierter Variante lernt alle sieben Folgetokens und
alle Trainingslängen gemeinsam. Wie in H84 beträgt die Regularisierung
der standardisierten Ausgänge 0,00001. Während des Trainings verarbeiten
wir die richtige Fortsetzung bis zum jeweils nächsten Ziel.

Im Test erhält die Auslese nur die 128 aktuellen Ausgänge. Sie wählt
jeweils den größten Score über das ganze Vokabular. Ausschließlich
das gewählte Token geht als nächster Reiz in denselben Strom zurück.
Kein Nachtrainieren, keine Wortliste je Position, keine Rückgabe des
Sollworts und kein erneutes Lesen des Anfangs. Die Zwischenzustände
werden nur bei einer neuen unabhängigen Geschichte zurückgesetzt.

| Variante | Lauf und Auslese |
|---|---|
| Fast | Lokale Aktivitätsregel wie H84, Skala 0,65 |
| End | Feste Schreibphase alle vier Schritte, Skala 0,5 wie H82 |
| Static | Rekurrente Berechnung ohne synaptische Schreibvorgänge |
| Erase | Fast mit gleichem Kopf, genau einmal nach „wartet.“ Spuren löschen. Aktivität und lokale Detektoren laufen weiter |
| Blank | Fast mit gleichem Kopf, ab dem Zwischentext aus leerem Zustand. Alle sechs Ausgaben müssen identisch sein |

Fast, End und Static lernen jeweils ihren eigenen Kopf auf denselben
Beispielen. End ist eine Referenz mit anderer Schreibstärke. Erase und
Blank sind Eingriffe nur im Test. Bei Erase ist erneutes Schreiben
möglich. Blank prüft, ob der identische Rest allein die Aufgabe lösen kann.

## Entscheidung

Primär zählt bei 64 Zwischentokens der Anteil **vollständig richtiger
sieben Tokens**. Außerdem messen wir zwei gezielte Kontextwechsel.

- Bei gleicher Jahreszeit müssen alle drei Tiere das richtige erste
  Verb erzeugen. Das ergibt 48 Dreiergruppen pro Netz.
- Beim Wechsel der Jahreszeit mit demselben Tier müssen die ersten vier
  generierten Tokens übereinstimmen und beide Wetterverben an Position
  fünf stimmen. Das ergibt 72 Paare pro Netz.

Fast muss je Netz wenigstens zwei Drittel der 144 Fortsetzungen exakt
treffen, mindestens zehn Prozentpunkte über jeder der Varianten Static,
Erase und Blank liegen und mindestens die Hälfte der Dreiergruppen und
der Paare bestehen. Mindestens acht der zehn Netze müssen alles zusammen
erreichen. Wir berichten ergänzend die Einzelwörter, beide Verben
gemeinsam, die Tokenquote, alle sechs Fortsetzungen einer Gruppe,
den Vergleich mit End und die anderen Längen. Ein durchgehend gleiches
Ergebnis kann höchstens ein Sechstel der Fortsetzungen pro Gruppe exakt
treffen. Eine hohe Quote bei den fünf konstanten Tokens allein reicht
hier nicht aus.

Der Test untersucht die Wirkung zweier Kontextänderungen auf die Ausgabe
unter kontrollierten Bedingungen. Allgemeines Sprachverständnis und
Leistung auf natürlichem Text bleiben eigene Fragen.
