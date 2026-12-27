# H102 · Was neue Relais an Signalwegen verändern

**Keine der 1.536 neuen Zellen hat eine zuvor fehlende Verbindung
zwischen alten Netzteilen hergestellt.** Eine angelegte Kante mit
Gewicht null genügte hier dagegen zum Lernen. In allen 48 Läufen
pro Variante blieben nach dem Lernen der zweiten Gruppe alle acht
Zuordnungen korrekt, auch bei fester Topologie.

[Vorabplan](h102-growth-protocol.md) · [Messwerte](h102-growth.tsv) ·
[Versuchsprogramm](../../examples/neural_path_growth.rs)

## Warum eine getrennte Komponente getrennt bleibt

Die geprüfte Regel `GradientGrowth::plan_after` wählt eine vorhandene
gerichtete Kante $u \to v$ mit negativem Gewichtsgradienten und ergänzt
$u \to r \to v$ über eine neue Zelle $r$. Die alte Kante bleibt erhalten.
In jedem Weg zwischen alten Zellen kann man den Besuch von $r$ wieder
durch $u \to v$ ersetzen. Es kommt also kein neues erreichbares Paar
alter Zellen hinzu. Umgekehrt geht kein alter Weg verloren. Die Aussage
gilt schrittweise auch für weitere solcher Ergänzungen, solange keine
sonstigen Topologieänderungen stattfinden.

Das Programm prüft nach jeder Geburt die gerichtete Erreichbarkeit
zwischen allen 40 Ausgangszellen. Angelegte Kanten mit Gewicht null
zählen in dieser Prüfung mit. Als Kontrolle fügt ein separater Test
eine tatsächlich fehlende Kante ein. Er erkennt die geänderte Struktur
bereits bei Gewicht null und den durchgehend positiv gewichteten Weg
erst bei positivem Gewicht.

## Lernen und Erhalt

Das Netz sagt nach vier Ticks den zugehörigen von acht Ausgängen voraus.
Ein Treffer erfordert einen strikt höheren Wert als bei jedem anderen
Ausgang. Es gibt 64 Updates nur für A, dann 64 nur für B. Die letzte
Spalte folgt nach 32 weiteren Updates mit A und B bei halber Lernrate
und fester Struktur. Jede Gruppe umfasst vier Eingaben. Die 48 Läufe
je Zeile kombinieren drei Gewichtsinitialisierungen, acht rotierte
Zielzuordnungen und beide Reihenfolgen der Eingabegruppen.

| Anfangswege | Wachstum | A nach A / 192 | Davon nach B erhalten | B nach B / 192 | Alle acht nach B / 48 | Alle acht nach Konsolidierung / 48 |
|---|---|---:|---:|---:|---:|---:|
| Cut, alle getrennt | aus | 6 | 0 | 24 | 0 | 0 |
| Cut | an | 24 | 0 | 48 | 0 | 0 |
| Mixed, nur A verbunden | aus | 192 | 72 | 18 | 0 | 0 |
| Mixed | an | 192 | 192 | 48 | 0 | 0 |
| Dormant, Gewicht null | aus | 192 | 192 | 192 | 48 | 48 |
| Dormant | an | 192 | 192 | 192 | 48 | 48 |
| Weak, schwache Kanten | aus | 192 | 192 | 192 | 48 | 48 |
| Weak | an | 192 | 192 | 192 | 48 | 48 |

In Cut waren die acht Logitvektoren für alle Eingaben innerhalb eines
Messpunkts exakt gleich. In Mixed traf das auf die vier getrennten
B-Eingaben zu. Ein fester Gewinner kann dadurch pro Lauf einen Treffer
erzielen. Solche Einzeltreffer zeigen keine Unterscheidung der Eingaben.

In Dormant stieg die Zahl der zugeordneten Paare mit positivem
Gewicht auf dem gesamten Weg von null auf vier nach A und acht nach B.
Die feste Topologie erreichte bereits in jedem Seed 16 von 16
vollständigen Lösungen. Damit war die vorab verlangte Verbesserung um
zwei Läufe pro Seed ausgeschlossen. Trotz perfekter Rangfolge blieben
die Abstände klein. Die mittlere NLL nach B betrug in Dormant
1,99375 mit fester Topologie und 1,99668 mit Wachstum, in Weak 1,96683
und 1,99706. Eine uniforme Verteilung über acht Ausgaben ergibt 2,07944
Nats je Ziel.

## Welche Wirkung bleibt nach Abschalten der Relais?

Wir setzen nur die hinzugefügten Kantengewichte in einer Auswertungskopie
auf null. Die übrigen Gewichte und die gemeinsamen Zellparameter behalten
ihre trainierten Werte. Die Kopie ohne Eingriff reproduziert alle
ursprünglichen Logits exakt. Für diese kurze Aufgabe aus dem Ruhezustand
genügen vier reguläre Zellschritte. Die erste lokale Freigabe liest einen
Nullzustand, die zweite kann frühestens nach dem vierten Schritt schreiben.

Die zusätzliche Aufteilung der Abschaltung nach Gruppen entstand nach
Sichtung der gemeinsamen Treffer. In Mixed fallen unmittelbar nach A
die A-Treffer von 192 auf 144, wenn wir die neuen Kanten abschalten.
Nach B bleiben dagegen selbst nach Abschaltung alle 192 A-Treffer
erhalten. Der mittlere Abstand des richtigen zum besten anderen Logit
sinkt nur von 0,06913 auf 0,06721. Bei vollständig fester Topologie
blieben nach B je Seed 20, 20 und 32 von 64 A-Antworten richtig.
Der Unterschied hängt somit auch vom Trainingsverlauf ab. Welche
Änderungen an den übrigen Parametern dafür entscheidend sind, bleibt
offen. In Dormant und Weak bleiben nach B auch ohne die zusätzlichen
Kanten alle 384 Antworten je Bedingung richtig.

Jeder Lauf enthält 768 trainierte Zuordnungen einschließlich
Wiederholungen. Die feste Topologie benötigt dafür 122.880 Zellschritte
im Vorwärtslauf. Mit Wachstum sind es 142.976 bis 143.040. Alle Messungen
prüfen bekannte Zuordnungen. Sie belegen weder Transfer auf neue
Kombinationen noch eine Überlegenheit beim Sprachtraining.

## Reproduktion

Die TSV enthält für jeden Lauf die vier Zeitpunkte Start, A, B und Both.
`paths` und `positive` zählen erreichbare Zielpaare strukturell und
mit durchgehend positiven Kantengewichten. `positive_relays` zählt
neue Zellen auf positiv gewichteten Wegen von irgendeiner Eingabe zu
irgendeiner Ausgabe. Ein solcher Weg kann länger als vier Ticks sein.

~~~bash
cargo test --locked --release --example neural_path_growth
out=$(mktemp)
cargo run --locked --release --example neural_path_growth > "$out"
cmp "$out" docs/benchmarks/h102-growth.tsv
~~~
