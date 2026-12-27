# Zwei Orte, zwei Tiere, zwei passende Fortsetzungen

Der [bisherige Versuch](direct-stories.md) erlaubt eine einzelne
kontextabhängige Entscheidung. Jetzt soll der Graph zwei gleichzeitig
gültige Beziehungen erhalten, die Reihenfolge der Ausgabe einem neuen
Hinweis anpassen und beide passenden Verben frei erzeugen.

> Am Tor wartet ein Hund. Am Bach ruht ein Hahn.
> Der Wind bewegt die Zweige. Vom Bach her

Eine vollständige richtige Fortsetzung lautet „kräht es. Vom Tor her
bellt es.“ Gibt der Prompt stattdessen das Tor vor, müssen die beiden
Verben in der anderen Reihenfolge kommen. Auch die Reihenfolge der
beiden ersten Sätze variiert unabhängig davon. Die Orte haben keine
feste Zuordnung zu den Tieren.

## Aufteilung vor der ersten Messung

Die zwölf Tiere mit zwölf verschiedenen Verben werden in der Reihenfolge
Hund, Kater, Hahn, Frosch, Rabe, Spatz, Wolf, Esel, Specht, Löwe, Bär und
Uhu in sechs Zweiergruppen 0 bis 5 aufgeteilt. Die Gruppen dienen nur
zur Datenteilung. Jede Kombination zweier Gruppen liefert vier Beispiele
mit identischen übrigen Wörtern. Wir halten die Paarungen 01, 23 und 45
für die Validierung und 03, 15 und 24 für den Test zurück, jeweils in
beiden Richtungen. Damit entfallen 96 der 144 Zuordnungen auf das
Training, je 24 auf Validierung und Test. Im Training können auch zwei
Tiere derselben Art an unterschiedlichen Orten stehen.

Jedes Tier, jedes Verb, beide Orte und beide Reihenfolgen sind gleich
häufig. Die Texte variieren in den beiden Einleitungssätzen und im
Zwischensatz. Die Validierung benutzt zwei neue Satzkombinationen,
der Test vier weitere. Eine Kontrolle verwendet bekannte Tierpaare
mit neuen Sätzen. Für jede Kombination aus Tieren und übrigen Sätzen
prüfen wir beide Reihenfolgen der Eingabe und beide Fortsetzungen.

## Erster Vergleich

Die direkte Architektur startet mit 1.000 Zellen, 16.000 Synapsen,
vier Schritten pro Token, Verstärkung 2, Temperatur 0,08 und Lernrate
0,008. Der Graph lernt seine Gewichte, einzelne Zellbiaswerte und
eine gemeinsame Gedächtnisstärke. Wir vergleichen die Datenorganisation
bei zunächst fester Struktur. Die Phasen wechseln nach 384 und 768
Updates. Die 1.536 Trainingsfolgen mit je 31 Vorhersagen werden viermal
verarbeitet, also 190.464 Ziele bei 1.536 Updates.

| Reihenfolge | Gewicht je Ziel | Gewicht an beiden Verben |
|---|---:|---:|
| Gemischte Einzelbeispiele | 1 | 1 |
| Gemischte Einzelbeispiele | 1 | 8 |
| Vier Beispiele mit demselben Rahmen | 1 | 1 |
| Vier Beispiele mit demselben Rahmen | 1 | 8 |

Bei der Gewichtung werden ausschließlich die beiden Lernfehler stärker
gewichtet. Im Betrieb erhält das Netzwerk nur die nächsten einzelnen
Eingabeneuronen und die selbst erzeugten Tokens. Es gibt keine
Einschränkung der erlaubten Ausgaben, keine Auswahl aus einer Verbliste
und keine Einspeisung der korrekten Fortsetzung. Die Antwort muss auch
mit dem richtigen Satzende und dem Stoppsymbol abschließen.

Wir beginnen mit dem Entwicklungsstart 14701. Primär zählt der Anteil
der Fälle, in denen **beide Abfragereihenfolgen vollständig stimmen**.
Sekundär messen wir die Treffer der Einzelverben, die vollständigen
Einzelantworten und die mittlere NLL der beiden Verben bei vorgegebenem
Verlauf. Bei Gleichstand entscheiden mehr vollständige Einzelantworten,
dann die niedrigere Verb-NLL und schließlich die Tabellenreihenfolge.
Kandidaten unter 70 % bei den Doppelantworten bleiben in der Entwicklung.
Wir behalten alle Fehlversuche und lassen die Testpaare dann unangetastet.
Für einen Durchgang über der Schwelle prüfen wir zuerst die Replikation
mit weiteren Starts. Für das endgültige Qualitätsurteil zählen neue
Testpaare und der Abstand zur Kontrolle mit bekannten Paaren.
Die Aufgabe ist eine eingeschränkte synthetische Sprachwelt.
