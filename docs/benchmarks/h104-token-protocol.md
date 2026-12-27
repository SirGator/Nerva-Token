# H104 · Kann lokale Kovarianz den fehlenden Tokenpfad finden?

Wir prüfen vor jedem überwachten Update, ob die beobachtete zeitliche
Zuordnung die **Endpunkte einer vorher fehlenden Kante** festlegt.
[H102](h102-growth.md) zeigte, dass ein zusätzliches Relais parallel
zu einer vorhandenen Kante keine getrennten Komponenten verbindet.

## Versuchsaufbau

Ein Netz besitzt 48 erregende Zellen mit 16 direkten Eingängen und
16 Ausgängen. Acht Reize $S_i$ treiben je eine Quelle $X_i$. Acht
Kontexttokens $C_j$ treiben je ein Ziel $Y_j$, das zum zugehörigen
Ausgang für $C_j$ führt. Die 24 plastischen Startkanten haben Gewichte
zwischen 0,35 und 0,45. Aus keiner Quelle besteht ein Weg zu einem
Ausgang. Alle 64 Verbindungen $X_i \to Y_j$ fehlen.

Alle 16 inneren Zellen liegen gegenseitig im Radius 0,05, alle Ports
außerhalb. Jede der acht Zielzellen darf aus allen anderen inneren
Zellen wählen. Ein Kontakt braucht nach 768 Beobachtungen mindestens
0,0015 zentrierte Kovarianz von Quellbetrag am vorigen und Zielbetrag
am aktuellen Tick. Höchstens acht Kanten mit Startgewicht 0,1 werden
einmalig angelegt. Gesucht werden weder neue Zellen noch neue Ports.
Die Bildungsregel erhält den Kandidatenraum und die Aktivitäten. Die
Sollzuordnung bestimmt ausschließlich die Eingabefolge und die Prüfung.

Pro Seed 13501–13503 permutieren wir Präsentationsreihenfolge und
Zuordnung unabhängig. Für jedes Netz durchlaufen wir alle acht
zyklischen Umnummerierungen der Zielpermutation. Jede denkbare
Quell-Ziel-Kombination ist somit pro Seed genau einmal die Sollkante.
Die 24 Fälle teilen sich drei Startgraphen.

## Beobachtung und Kontrollen

Jeder Block enthält acht Episoden. Die Reihenfolge ist die gezogene
Permutation mit einem anderen zyklischen Startpunkt je Block. Für
jede der insgesamt 64 Episoden beginnen Aktivität und Spuren in Ruhe.
Der normale Fast-Strom verarbeitet zwölf Ticks. Bei Tick 1 beginnt
ein Reiz, bei Tick 2 das zugeordnete Kontexttoken. Beide Impulse
haben Amplitude 0,9 und dauern vier Ticks. Die Uhr läuft über
Episodengrenzen weiter. Die Bildung verwendet das gesamte Fenster.
Die Gewichte bleiben während der Beobachtung unverändert.

| Arm | Quellenfolge gegenüber den Kontexten | Kontakte |
|---|---|---|
| Fixed | Gepaarte Folge | Bildung aus |
| Paired | Gepaarte Folge | Bildung an |
| Shift | Quellen stets eine Position voraus | Bildung an, alternative Zuordnung |
| Balanced | Quellen in Block 0 bis 7 um 0 bis 7 Positionen voraus | Bildung an, alle 64 Paare gleich oft |

Jedes Eingabetoken erscheint in jeder Bedingung achtmal. Shift enthält
eine andere eindeutige Beziehung. Balanced ist die eigentliche
Entkopplungskontrolle bei gleichem Zeitplan und gleichen Häufigkeiten.
Gleiche Auftretenszeiten der beiden Gruppen können auch hier eine
geringe positive Kovarianz erzeugen.

## Entscheidung

Wir prüfen vor und direkt nach Bildung aus Ruhe jeden Reiz **ohne**
Kontexttoken und separat jedes Kontexttoken. Nach vier Ticks muss
der richtige Ausgang alle 15 anderen strikt übertreffen. Bei
Gleichstand gibt es keinen Treffer. Die Antwortstärke ist die
Aktivität des Sollausgangs abzüglich seiner Aktivität bei Stille.
Wir zählen außerdem neue Kontakte und gerichtete Wege.

Das primäre Kriterium verlangt in allen 24 Fällen acht richtige neue
Verbindungen, acht korrekte Reizantworten und je mindestens 0,005
Aktivitätsgewinn gegenüber Stille in Paired, ohne Verlust einer
bisherigen Kontextantwort. Fixed und Balanced dürfen keine vollständige
Lösung erreichen. Shift soll alle acht alternativen Zuordnungen treffen.
Wir dokumentieren auch jeden falschen Kontakt und alle Teiltreffer.

Anschließend folgen explorativ je 64 Updates mit einem Batch aus
den acht Paaren $[S_i,C_{p(i)}]$, Kreuzentropie über alle 16 Ausgänge,
Lernrate 0,001 und unveränderter Topologie. Gemessen werden Verlust,
Antwortstärke und Erhalt der Kontextantworten. Das ist Lernen an
denselben acht Zuordnungen. Transfer auf unbekannte Zuordnungen oder
natürliche Sprache wird hier nicht geprüft.

## Explorative Ergänzung nach dem Hauptlauf

Die gewählten Kanten bei Gewicht 0,1 treffen die Endpunkte. Die
schwächste Antwort bleibt jedoch unter 0,005. Nach 64 Updates steigt
die mittlere Antwortstärke, während weniger Reize den richtigen
Gewinner haben. Das primäre Urteil bleibt unverändert.

Wir wiederholen die vier Bedingungen mit Anfangsgewicht 0,4 für neue
Kontakte. Das ist die Mitte des Gewichtsintervalls der vorhandenen
Kanten. Zusätzlich zählen wir für beide Gewichte, wie oft der richtige
Ausgang nach Abzug der jeweiligen Ruheaktivität an allen 16 Ausgängen
strikt gewinnt. Wir erfassen die Spannweite der Ruheaktivitäten der
acht Kontext-Ausgänge und die Zahl der Reizantworten ab 0,005.
Die Subtraktion dient nur der Diagnose nach der Messung. Die native
Ausgabe und das Training bleiben unverändert.
