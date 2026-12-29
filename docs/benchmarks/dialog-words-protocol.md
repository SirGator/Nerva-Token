# Welche Vorstufe gelingt bei unbekannten Namen?

Das [Programmieren mit schmalem Wortschatz](dialog-identifiers.md)
mischt den Umgang mit einem unbekannten Bezeichner mit der
Interpretation einer deutschen Frage und der Ausgabe von Python.
Wir trennen zunächst fünf Lernaufgaben mit demselben direkten
Graphen. Dies ist eine funktionale Testreihe, keine Annahme über
eine zwingende biologische Reihenfolge.

| Aufgabe | Beispiel eines Reizes | Freie Fortsetzung | Gegenprobe |
|---|---|---|---|
| Zeichen wiedergeben | `A?` | `A.` | alle sechs Eingabezeichen |
| Reihenfolge erhalten | `AB?` | `AB.` | `BA?` muss `BA.` ergeben |
| Position im Namen | `AB2` | `B.` | dieselben Zeichen, anderer Hinweis |
| Ganzen Namen wählen | `AB\|CD2` | `CD.` | Reihenfolge und Hinweis kreuzen |
| Lokale Zuordnung | `AB1\|CD2?AB` | `1.` | Hinweis ändern, Frage wechseln, zweite Angabe konstant halten |

Die letzte Aufgabe misst eine momentane Zuordnung zu einer von zwei
Klassen. In den Trainingsdaten kommt jeder Name gleich oft mit
jeder Klasse vor. Die beiden Kennzeichnungen sind unabhängig,
auch 11 und 22 kommen vor. Zur vollständigen Lösung eines geordneten
Wortpaars gehören alle acht Ausgaben zu beiden Fragen und allen
vier Belegungen. Der Inhalt ist keine dauerhafte Wortbedeutung.
Eine Frage `?AB` ohne vorangehende Angaben wird immer gegen beide
möglichen, gleich häufigen Belegungen gespiegelt. Dafür gibt es kein
eindeutig richtiges Ziel. Sie wird weder trainiert noch als Fehler
bei der Zuordnung gezählt.

Zwölf neue Startgraphen 16530 bis 16541, jeweils eine unabhängige
[Umbenennung der Reize](dialog-roles-timing-check-protocol.md).
Aus neun bekannten Paaren werden 18 Namen in beiden Richtungen.
Die anderen zwölf Namen sind vollständig zurückgehalten. Sämtliche
Zeichen kommen an beiden Stellen auch im Training vor. Die Prüfung
verwendet alle verschiedenen Namen jeder Teilmenge, einschließlich
gleichem Anfang, gleichem Ende und umgekehrter Reihenfolge. Die
Ausgabe erfolgt frei bis zur Soll-Länge einschließlich Punkt.
Jedes erzeugte Zeichen geht wieder ins Netz ein. Kein Ausgabefilter,
kein Nachschlagen und keine Korrektur. Jeder Durchlauf beginnt vor
dem ersten Zeichen aus dem Ruhezustand.

Die fünf Lernblöcke enthalten jeweils 7.344 Beispiele in 306 Updates
zu 24 unabhängigen Folgen. Vollständige Kontraste bleiben im selben
Update. Zwei Bedingungen verwenden exakt dieselben 1.530 Batches.
In der ersten folgen die Blöcke der Tabellenreihenfolge, in der
zweiten sind die Batches gemischt. Messung aller Fähigkeiten nach
jedem Fünftel. Zusätzlich üben separate Graphen je eine Aufgabe mit
denselben 306 Batches, um Schwierigkeiten beim ersten Lernen und
bei der Kombination auseinanderzuhalten. Die separaten Graphen
durchlaufen die Lernphasen in ihrem eigenen kürzeren Zeitrahmen.

Elf direkte Eingänge und Ausgänge `ABCDEF12?|.`, 16 Kernzellen,
je zwölf Kontakte pro Eingang und je zwölf zu jedem Ausgang, vier
Takte pro Reiz, anfänglicher Zellkoeffizient 0,3. Wie beim
[kleinen Graphen B](dialog-roles-density.md) bleiben die Kanten
identisch, die Gewichte, Zellparameter und das gemeinsame
Aktualisierungsgate ab −4, 8, −0,5 werden gemeinsam trainiert.
Schnelle synaptische Spuren bleiben aktiv. Wir variieren zunächst
die Lernerfahrung, ohne eine neue Zellfunktion einzuführen.

**Vorab gewählte Schwellen.** Primär zählen die sechs vollständigen
Umkehrpaare beim Kopieren unbekannter Namen am Ende des gemeinsamen
Trainings. Mindestens zehn der zwölf Graphen derselben Bedingung
sollen mindestens fünf von sechs Paaren exakt erzeugen. Das ist
eine erste Schwelle für Sequenzübertragung. Bei der Auswahl ganzer
Namen und der momentanen Zuordnung verlangen wir separat mindestens
80 Prozent vollständige Gruppen bei mindestens zehn Graphen. Wir
berichten alle Zwischenstufen, auch bei verfehlten Zielen. Die
weiteren Zwischenvergleiche sind explorativ. Ein erfolgreicher
Zweizeichentest belegt kein allgemeines Sprachverständnis.
