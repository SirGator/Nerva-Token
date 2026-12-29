# Wählt der Graph anhand eines späten Reizes die richtige Rolle?

Das kleinste Experiment nutzt acht feste Rezeptoren und acht feste
Ausgabeneuronen für `A B C D E F 1 2`. Leerzeichen dienen nur der
Darstellung. Nach `AB` soll zuerst `A` folgen. Im zweiten Teil soll
der nächste Reiz die Entscheidung steuern. `AB1` verlangt `A`,
`AB2` verlangt `B`. In `BA1` und `BA2` tauschen die Inhalte die Rollen.
Der Gewinner muss alle sieben Konkurrenten strikt übertreffen.
Auch die beiden Ziffern sind mögliche Ausgaben.

## Trainingsverteilung

| Bedingung | Paare vor dem Zusatzreiz | Rolle aller sechs Buchstaben |
|---|---|---|
| literal | AB CD EF | nur drei als erstes Ziel |
| reverse | AB CD EF und ihre Umkehrungen | jeder einmal an jeder Stelle |
| balanced | AB AC AE BD BF CD CE DF EF und ihre Umkehrungen | jeder dreimal an jeder Stelle |

Die erste Bedingung bildet den Vorschlag wörtlich ab. Die Ziele für
FA, BE und DC sind darin nie eine positive erste Antwort. DC ist die
Umkehrung von CD. Die zweite Bedingung ändert die Rollenabdeckung,
die dritte erhöht die Zahl unterschiedlicher Partner.

**Primäre Prüfung** für alle drei Bedingungen sind die sechs
ungeordneten Paare AF, CF, BC, BE, DE und AD. Beide Reihenfolgen sind
in sämtlichen Läufen unbekannt. Jedes Symbol tritt zweimal in dieser
Menge auf. Wir dokumentieren zusätzlich alle anderen Kombinationen
einschließlich der drei vorgeschlagenen Beispiele und `FC1`, `FC2`.
Für die Risikoanalyse betrachten wir auch identische Zeichen.

## Modell und Zeitverlauf

Wir nutzen den bestehenden direkten Graphen des Dialogtrainings
mit einem ungeteilten rekurrenten Kern aus 32 Zellen. Kontaktgrad
12, drei Schritte pro Eingabereiz, Lernrate 0,005, Zeitkoeffizient
0,65 im Kern, Adam für die Zellparameter und unveränderte
Temperatur 0,02. Keine Portmaske, Zusatzmatrix, Rollenvariable,
Kopieroperation oder getrennte Recheneinheit bei der Ausführung.
Die Lösung kommt als Ziel nur im Lernfehler und bei der Auswertung vor.
Die beiden Zahlen gelangen wie jeder andere Reiz ins Netz.

Wir vergleichen zunächst dieselben 480 Updates für die Startgraphen
16465 bis 16469. Pro Update zwölf unabhängige Folgen, aus fortlaufend
neu gemischten vollständigen Runden. Im ersten Viertel lernt das
Netz nur die erste Stelle, im Rest beide Zahlenreize gleich oft.
Pro Folge zählt nur die letzte Vorhersage. Nach 120 und 240 Updates
wechseln die Lernphasen. Der erste Vergleich lässt die Struktur fest.
Die beiden Faktoren sind die bestehende zustandsabhängige
Zellaktualisierung mit Start `−1, 4, −0,5` und lokale schnelle
Schreibvorgänge mit `0,65, −0,5, 12, −6, −12`. Zusätzlich prüfen wir
am vollständigen Modell die strukturelle Entwicklung mit lokalem
Lernen. Sie wird getrennt von den Faktoren ausgewertet.

Vor dem Training, nach dem ersten Viertel, nach der Hälfte und zum
Schluss prüfen wir eingefrorene Kopien. Die Prüfung beeinflusst
weder Reihenfolge noch Phasenwechsel. Zwischen den Reizen derselben
Folge läuft der Graph durchgehend weiter. Zwischen unabhängigen
Beispielen startet er im Ruhezustand.

## Zielwerte und Kontrollen

Primärer Lauf ist `balanced` mit beiden Mechanismen und fester
Struktur. In mindestens vier von fünf Graphen sollen jeweils
mindestens zehn der zwölf neuen Anordnungen am ersten Prüfpunkt
die richtige erste Stelle liefern. Am Ende sollen in mindestens vier
von fünf Graphen mindestens vier der sechs neuen Paare in **allen
vier** Anordnungen aus Reihenfolge und Auswahlsignal stimmen.
Wir berichten zusätzlich die Treffer bei bekannter Kombination,
einzelne richtige Entscheidungen, beide Auswahlen pro Reihenfolge,
Erhalt der ersten Aufgabe und den gemischten Logitkontrast gemäß
[AssignmentSquare](https://github.com/SirGator/NERVA_Math/blob/65e06d3/Token/Stability/AssignmentSquare.lean).

Am Ende löschen wir in getrennten Kontrollläufen unmittelbar vor
dem Auswahlsignal die Synapsenspuren, die Zellaktivität einschließlich
Detektoren oder beides. Ohne beide Speicher darf bei gleichem
Auswahlsignal keine Eingabeabhängigkeit bleiben. Weitere Prüfungen
fügen vor dem Signal sechs oder 24 Schritte ohne Reiz ein oder
deaktivieren kurzfristige Schreibvorgänge von Anfang an. Eine
Leistungseinbuße nach einem Eingriff betrifft diesen gelernten Graphen.
Die Vergleiche mit neu trainierten Graphen prüfen die Ersetzbarkeit.

Die Ergebnisse sind Entwicklungsmessungen an einem kleinen
Zeichenvorrat. Ein Transfer auf unbekannte Symbole, andere
Paaraufteilungen oder Sprache benötigt eigene Versuche.
