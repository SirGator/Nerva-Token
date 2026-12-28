# Welche Quellen braucht die lokale Lernregel?

**159 von 160 zurückgehaltenen Anfängen** führen in beiden
Wörterbüchern zu Verb und Punkt. Mit der bisherigen Einstellung
auf denselben Graphen sind es 133. Die neue Regel gewinnt auf 16
von 20 Graphen. Beim Vertauschen der hemmenden Quellen gibt es
im Mittel sogar 159,25 Treffer. Die im [ersten Versuch](direct-local-transfer.md)
beobachtete Bedeutung ihrer Identität lässt sich bei der höheren
Trefferquote nicht mehr belegen.

## Aufbau und Auswahl

Jeder der 21 Ausgänge besitzt anfangs keine Eingangsverbindungen.
Die [lokale Regel](direct-local-pairing.md) kann bis zu 16 Kontakte
aufbauen. Bei der Auswahl berücksichtigen wir pro Empfänger 64,
128 oder alle 214 inneren Zellen desselben Graphen. Jede kleinere
Menge ist in der größeren enthalten. Die Regel bewertet, wie gut
die Quellaktivität x mit der Abweichung c · z − f zusammenhängt.
Dabei ist f die eigene freie Antwort, z die spätere Aktivität des
zugehörigen Eingangs beim nächsten Wort. Die
[Regulation des Mittelwerts](direct-local-offset.md) bleibt gleich.
Das Netzwerk sieht im Training jeweils drei von vier Modalverben
für jeden Tiernamen. Jeder Tiername hat pro Wörterbuch ein einziges
gültiges Verb. Es genügt, dessen Zuordnung beim Wechsel des
Modalverbs beizubehalten.

In der Entwicklung erreichen zehn Einstellungen 40 von 40 Paaren.
Die [vorab festgelegte Auswahl](direct-local-pool-protocol.md) ergibt
214 Quellen, c = 0,5 und 256 Durchgänge. Der mittlere Verbverlust
liegt mit 1,961953 knapp unter 1,962215 bei voller Stärke und nur
64 Durchgängen. Das rechtfertigt keine allgemeine Aussage über die
benötigte Lernzeit. Für die Bestätigung verwenden wir 20 unabhängige
Graphstarts mit jeweils zwei getrennt trainierten Zuordnungen.

## Bestätigung

Ein Paar verlangt in beiden Zuordnungen nach Tier und Modalverb
zuerst das richtige Verb und nach Rückgabe der eigenen Wahl einen
Punkt. Beide Entscheidungen verwenden alle 21 Ausgänge.
Die Verb-NLL in Nats bezieht sich nur auf den ersten dieser Schritte.

| Bedingung | Bekannte Paare / 480 | Neue Paare / 160 | Neu einzeln / 320 | Verb allein / 320 | Verb-NLL |
|---|---:|---:|---:|---:|---:|
| 64 Quellen, c = 1 | 431 | 133 | 289 | 294 | 2,514 |
| 64 Quellen, c = 0,5 | 455 | 143 | 301 | 303 | 2,563 |
| 214 Quellen, c = 1 | 441 | 152 | 311 | 320 | 1,690 |
| 214 Quellen, c = 0,5 | 473 | **159** | **319** | 320 | 1,975 |
| Zufällige Quellwahl beim Lernen | 76 | 21 | 85 | 86 | 2,899 |
| Neue E gesperrt | 0 | 0 | 0 | 0 | 3,218 |
| Neue I gesperrt | 472 | 158 | 316 | 320 | 2,081 |
| Ohne gelernten Grundstrom im Test | 476 | 160 | 320 | 320 | 1,779 |
| Ohne neue Kurzzeitspuren | 473 | 159 | 319 | 320 | 1,975 |
| I vertauscht, Lauf 1 | 473 | 159 | 318 | 318 | 2,029 |
| I vertauscht, Lauf 2 | 472 | 159 | 319 | 320 | 2,037 |
| I vertauscht, Lauf 3 | 475 | 159 | 318 | 320 | 2,029 |
| I vertauscht, Lauf 4 | 475 | 160 | 320 | 320 | 2,023 |

Die Suche unter mehr Quellen erhöht die Zahl gelöster Paare bei
beiden Stärken. Die Halbierung von c verbessert die vollständigen
Folgen, während der Verbverlust steigt. Die gewählte Einstellung
verfehlt nur einmal den Punkt. Das Entfernen des Grundstroms nach
dem Training löst auch diesen Fall. Damit bleibt offen, ob das
gleiche Netz ohne diese Regulation überhaupt so lernen würde.

Das Qualitätsziel und der Vergleich zur alten Einstellung sind
erfüllt. Der Vorteil gegenüber der mittleren I-Vertauschung liegt
bei −0,25 Paaren und null gewonnenen Graphen. Alle vier Tauschläufe
erhöhen jedoch den mittleren Verbverlust. Die Rolle der hemmenden
Quellen bei probabilistischer Ausgabe bleibt eine eigene Frage.
E und I bezeichnen die Polarität der Verbindungen. Bei vorzeichenbehafteter
Aktivität kann auch eine E-Verbindung einen negativen Beitrag liefern.

## Kosten und Nachprüfung

18.432 Übergänge pro Netz mit 21 Empfängern ergeben 24.772.608
Beobachtungen möglicher Kontakte bei 64 Quellen und 82.833.408
bei 214. Die Inferenz hat in allen Fällen dieselbe Obergrenze von
336 neuen Kontakten. Pro Entwicklungsprozess einschließlich der drei
Messzeitpunkte betragen die medianen CPU-Zeiten 2,300, 2,386 und
2,498 Sekunden in Reihenfolge der Quellzahlen. Alle 120 Prozesse
zusammen benötigen 287,55 CPU-Sekunden bei maximal 19.488 KiB RSS
je Prozess. In der Bestätigung sind es 160 Prozesse, 472,05
CPU-Sekunden und maximal 24.780 KiB. Der frühere Lauf mit Start
15651 und Zuordnung 0 wurde mit der erweiterten Implementierung
bytegleich wiederholt.

Die [Rohdaten](direct-local-pool) enthalten alle Verbwerte, die
Folgeentscheidungen, Quellvertauschungen und Prozessmessungen.
Das Skript prüft die Teilung, rekonstruiert die Auswahl und wertet
erst danach die Bestätigung aus.

~~~sh
python3 -B docs/benchmarks/tools/direct_local_pool.py
cargo test --release --locked --example neural_signal --features checkpoint local_pairing
cargo build --release --locked --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_pool.py --collect /tmp/new-local-pool
~~~
