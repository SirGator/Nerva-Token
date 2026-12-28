# Lokale Kontaktbildung und mittlere Zellantwort

Nach dem ersten Tierwort erzeugt der direkte Graph **311 von 320**
bekannten Sätzen vollständig. Für **152 von 160** Anfängen gelingt die
Generierung mit beiden getrennt gelernten Tier-Verb-Zuordnungen. Bei
festem Grundstrom gelang das auf denselben Graphen kein einziges Mal.

## Was die Zelle lernt

Der [vorige Versuch](direct-local-pairing.md) ließ die Wahl der
Kontaktpartner und die Änderung der Stärken von der zentrierten
Abweichung abhängen. Wird jeder Abweichung im Fenster ein konstanter
Wert hinzugefügt, bleibt die Kovarianz gleich. Der
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/b20de2a/src/NERVA/Development/LocalBaseline.lean)
zeigt das für die benutzte fortlaufende Summation in exakter Arithmetik.
Er begrenzt auch den Fehler einer Anpassung des Grundstroms, wenn die
mittlere Antwort hinreichend gleichmäßig auf diesen Strom reagiert.
Die Annahme über diese Reaktion bleibt beim rekurrenten Graphen offen.

Das [Protokoll](direct-local-offset-protocol.md) ergänzt die
[gemeinsame lokale Regel](https://github.com/SirGator/NERVA/blob/f2ca15e/src/development/local_response.rs)
um den Mittelwert. Das Ausgabeneuron vergleicht seine Antwort f mit
der späteren Reaktion z des zugehörigen Eingangs. Jedes Fenster von
24 Beobachtungen liefert die Korrektur 0,1 · Mittel(a · z − f).
Der Grundstrom ist auf ±0,5 begrenzt und wirkt in jedem Zeitschritt
vor der Zellaktivierung. Seine Wirkung auf die Rückkopplung in die
inneren Zellen ist im Laufzeittest geprüft. Bei der Generierung sind
Struktur, Stärken und Grundströme fest.

## Auswahl auf fünf Entwicklungsgraphen

| Faktor a | Beide ab Tier / 40 | Beide ab Modalverb / 40 | „können“ / 80 |
|---|---:|---:|---:|
| Ohne Anpassung | 0 | 33 | 1 |
| 0 | 21 | 40 | 55 |
| 0,025 | 27 | 40 | 63 |
| 0,05 | 31 | 40 | 68 |
| **0,1** | **36** | **39** | **77** |
| 0,2 | 29 | 29 | 80 |
| 0,4 | 2 | 2 | 80 |
| 1 | 0 | 0 | 80 |

Schon der reine Ausgleich der eigenen mittleren Antwort bei a = 0
ermöglicht vollständige Sätze. Hohe Faktoren liefern zuverlässig das
häufige Modalverb, verdrängen anschließend aber die einzelnen Verben.

## Bestätigung auf 20 neuen Graphen

| Bedingung | Beide ab Tier / 160 | Frei ab Tier / 320 | „können“ / 320 | Verb / 320 | Punkt / 320 |
|---|---:|---:|---:|---:|---:|
| Lokal angepasst | 152 | 311 | 315 | 316 | 320 |
| Fester Grundstrom | 0 | 0 | 0 | 298 | 316 |
| Gelernter Grundstrom bei Ausgabe entfernt | 0 | 0 | 0 | 301 | 315 |
| Zufällige Quellen gleicher Polarität | 24 | 100 | 320 | 100 | 320 |
| Spätere Antwort zwischen Sätzen rotiert | 0 | 14 | 320 | 14 | 320 |
| Neue erregende Kontakte gesperrt | 0 | 0 | 320 | 5 | 0 |
| Neue hemmende Kontakte gesperrt | 89 | 224 | 319 | 233 | 299 |
| Keine neuen Kurzzeitspuren | 152 | 311 | 315 | 316 | 320 |

Die erste Spalte verlangt bei gleichbleibendem Anfang vollständig
richtige Ausgaben in beiden Wörterbüchern. Die nächsten Spalten
zählen jede Zuordnung einzeln. Für die drei Einzelwörter wird der
korrekte bisherige Satz vorgegeben, für die beiden freien Maße nur
das Tier. Der Vorsprung gegenüber zufälliger Quellwahl beträgt 128
Paare. Er ist auf allen 20 Graphen positiv. Die neuen hemmenden
Kontakte steigern die Trefferzahl auf 18 Graphen, auf zwei bleibt
sie gleich. Das erfüllt die Kriterien. Spezifische Hemmung einzelner
Konkurrenten lässt sich aus dieser Sperre allein noch nicht ableiten.

Die Ausgabe bleibt wenig sicher. Der mittlere Verlust über alle drei
Positionen sinkt von 2,334 auf 2,265 Nats. Am Verb allein steigt er von
2,131 auf 2,243. Die hohe Trefferzahl betrifft jeweils den eindeutigen
Sieger unter 18 möglichen Tokens. Sie belegt weder zuverlässiges
Sampling noch freie Sprachqualität. Die acht trainierten Sätze verlangen
eine bekannte feste Folge. Ungesehene Wortkombinationen bleiben offen.

## Reproduktion

Die [Rohdaten](direct-local-offset) enthalten Antworten und alle
18 Grundströme. 80 Entwicklungsprozesse benötigten 72,85 CPU-Sekunden
und maximal 17.448 KiB RSS je Prozess. Auf den Bestätigungsgraphen
waren es 40 Prozesse, 147,20 CPU-Sekunden und 17.968 KiB.

~~~sh
python3 -B docs/benchmarks/tools/direct_local_offset.py
cargo test --release --locked --features checkpoint --lib initialized_currents
cargo build --release --locked --features checkpoint --example neural_signal
python3 -B docs/benchmarks/tools/direct_local_offset.py --collect /tmp/new-local-offset
~~~
