# H70-D · Lernt ein lokales Schreibgatter Interferenzschutz?

[H70-C](h70-diagnosis.md) zeigte einen deutlichen Verlust durch spätere
Schreibvorgänge. Dieser Vorabplan untersucht eine gemeinsame lokale Regel
auf zwei getrennten Lernaufgaben. Alle Referenzmessungen aus C sind
bereits bekannt.

## Regel und Anpassung

Für jede Kante werden die vorangegangene Quellaktivität und die aktuelle
Zielaktivität jeweils auf [−1, 1] begrenzt. Ihr Produkt mit dem Vorzeichen
des Kanals heißt e, die bisherige Spur s.

```text
z  = s / (0,001 + |s|)
g  = sigmoid(c₀ + c₁ |e| + c₂ |z| + c₃ e z)
s′ = clip(0,9995 s + 0,225 g e, −0,9, 0,9)
```

Die vier Koeffizienten sind für alle Kanten gleich. Leseregel, Retention,
Grundgraph und Gewichte bleiben fest. Die Regel bekommt weder Positionen
noch Rollen, Zielantworten oder Schreibmasken. Die vorige Spur moduliert
die Übertragung bis zum Ende eines Tokens.

Wir minimieren den mittleren negativen Logarithmus der Wahrscheinlichkeit
des Zielwerts (NLL in Nats) per deterministischer direkter Suche. Start
bei (−3, 8, 0, 0). In jeder Runde werden vom aktuellen Punkt aus für
jede der vier Koordinaten beide Richtungen getestet. Nur der beste
strikt verbessernde Nachbar wird übernommen. Schrittweiten zu Beginn
(4, 16, 12, 16), nach jeder Runde halbiert. Bei Gleichstand hat der
frühere Kandidat Vorrang, Reihenfolge nach Koordinate, zuerst negativ.
Jede Aufgabe beginnt erneut am Startpunkt. Sämtliche Bewertungen werden
protokolliert. Es gibt keine nachträgliche Auswahl anhand der Testdaten.

## Synthetischer Abruf

Vier Runden, 33 Bewertungen. Zwei separate Graphen (881, 883).
Für jeden Kandidaten und Graphen wird der lineare Kopf wie in C auf
54 Trainingsbelegungen bei Länge 0 und 16 mit Füllseed 701 angepasst.
Zielfunktion für die Koeffizienten ist die NLL der drei möglichen
Antworttokens nach Softmax über die vierfachen Ridge-Scores. Die 12
Validierungsbelegungen in vier Rotationen, Füllseed 719 und Längen
0, 16 und 64 gehen gleich gewichtet ein. Diese NLL ist ein Maß für
die synthetische Aufgabe mit vorgegebener Anfrage.

Die ausgewählten Koeffizienten bleiben für alle zehn Testgraphen aus
C fest. Jeder Graph erhält pro Regel seinen eigenen auf den bisherigen
Trainingsdaten angepassten Kopf. Testbelegungen, Reihenfolgen, zwei
Füllfolgen und Reset nach 512 Fülltokens bei langer Verzögerung bleiben
wie in C. Wir werten direkte Abfragen (Now), 16, 64 und 1.024 Fülltokens
nach den vier Paaren sowie 64 **vor** den vier Paaren (Late64) aus.
Der Schlussmarker wird immer verarbeitet. Alle Anfragen starten aus Ruhe.

| Arm | Regel |
|---|---|
| Fixed | Bisherige intrinsische Regel, Zähler müssen C reproduzieren |
| Initial | Logistisches Gatter vor der Anpassung |
| Learned | Eingefrorene gelernte Koeffizienten |
| ActivityOnly | Gelernte c₀ und c₁, c₂ und c₃ auf null gesetzt, Kopf neu angepasst |
| Erased | Spur gelöscht, derselbe Kopf wie Learned |

Die folgenden Kriterien werden separat geprüft, jeweils in mindestens
8/10 Graphen nach Mittelung über beide Füllfolgen auf **beiden** Paarmaßen.

1. Langabruf nach 1.024 Tokens mit Learned mindestens 20 Prozentpunkte
   besser als jeweils Fixed, Initial und Erased.
2. Aufnahme bei Now und Late64 mit Learned höchstens fünf Punkte
   schlechter als Fixed sowie mindestens 20 Punkte besser als Erased.
3. Beitrag der Spurenmerkmale bei 1.024 Tokens mit Learned mindestens
   zehn Punkte besser als ActivityOnly.

Late64 prüft die Aufnahme neuer Inhalte nach einem Vorlauf. Die
Eingaben geben keine eindeutige Anweisung zum Behalten oder Ersetzen
einzelner Paare. Dies begrenzt die Aussage über gezieltes Überschreiben.

## Buchtext

Eigene Suche über **zwei Runden** (17 Bewertungen) ausschließlich auf
PG514 mit dem eingefrorenen Medium-Modell Seed 37 bei Update 4.096.
Die vollständigen Sprachlogits liefern die NLL. Wir verwenden wie im
[ersten Buchversuch](h70-intrinsic.md) vier disjunkte Passagen mit
je 256 Warmup-Tokens und 128 Zielen. Nur die aktive Spur geht in die
Anpassung ein.

Transfer auf PG55 und PG16 mit Seeds 37 und 91. Diese Bücher wurden
im Projekt bereits verwendet. Sie sind von der neuen Anpassung
ausgeschlossen. Wir vergleichen das Grundmodell, die bisherige feste
Regel, den Startpunkt, die gelernte Regel sowie die Löschung der
gelernten Spur am Übergang vom Warmup zur Messung. Die Spur darf sich
danach neu aufbauen. Das jeweils nächste Eingabetoken stammt aus dem
Buch. Dies ist ein Pilot zur Vorhersage mit eingefrorenem Sprachmodell.

Als vorläufigen Nutzen verlangen wir mindestens **0,001 Nats pro
Ziel** weniger als beim Grundmodell im Mittel über alle vier Testzellen
und eine Verbesserung gegenüber Grundmodell und Startpunkt in mindestens
drei der vier Zellen. Die Löschkontrolle wird gesondert berichtet.
