# Das Umschalten gemeinsam unterrichten

[Versuchsplan](dialog-roles-order-protocol.md) und
[erster Versuch](dialog-roles.md) legen Beispiele und Kriterien fest.
Die ersten 120 Updates sind in allen drei Bedingungen pro Startgraph
identisch. Anschließend enthält jede Runde alle 36 Trainingsbeispiele
genau einmal. `mixed` mischt einzelne Beispiele, `cues` hält beide
Antworten zu einer Reihenfolge zusammen und `square` zusätzlich
beide Reihenfolgen. Der Graph erhält stets eine unabhängige Sequenz
aus genau drei Reizen. Alle zwölf Endfehler eines Updates wirken über
denselben Optimierer. Es gibt keinen Zusatzverlust für die Gruppe.

| Updates | Gruppe | bekannt /180 | vier bekannt /45 | neu /120 | beide neu /60 | vier neu /30 | erste ohne Zahl /60 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 480 | mixed | 123 | 5 | 62 | 2 | 0 | 60 |
| 480 | cues | 141 | 20 | 63 | 4 | 0 | 60 |
| 480 | square | 139 | 19 | 63 | 5 | 0 | 60 |
| 2.040 | mixed | 168 | 36 | 72 | 14 | 3 | 60 |
| 2.040 | cues | 180 | 45 | 78 | 20 | 4 | 60 |
| 2.040 | square | 180 | 45 | 79 | 21 | 7 | 59 |

**Alle bekannten Paare gelöst, viele neue Paare weiterhin falsch.**
Je Startgraph ergeben sich nach 2.040 Updates 0/1/0/1/1 vollständige
neue Paare für die Einzelmischung, 1/1/1/0/1 für die Zweiergruppen
und 0/2/0/3/2 für die Vierergruppen. Selbst bei 180/180 bekannten
Einzelfällen bleibt der Gewinner bei 34 von 60 neuen Anordnungen
für beide Zahlen gleich (`square`). Die mittlere Summe der vier
richtigen Logitlücken steigt bei `square` von 1,48 auf 9,12.
Das schützt einzelne Entscheidungen noch zu wenig.

| 2.040 Updates, neu /120 | normal | Spur gelöscht | Zellen gelöscht | beide gelöscht | ohne Schreiben | 6 Schritte Pause | 24 Schritte Pause |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | 72 | 72 | 20 | 20 | 72 | 33 | 16 |
| cues | 78 | 78 | 20 | 20 | 78 | 30 | 20 |
| square | 79 | 79 | 20 | 20 | 79 | 28 | 19 |

Nach der Pause gelingt in keiner Einstellung ein vollständiges
Paar. Nach dem Abschalten der Schreibvorgänge bleiben die
Trefferzahlen erhalten. Das spricht hier für eine zeitlich enge
Abhängigkeit von der Zellaktivität. Die Abstände zwischen den
Gruppierungen bei neuen Paaren bleiben explorativ.

## Kontrollen und Aufwand

Jeder der fünf Starts 16465–16469 wurde pro Gruppe zweimal trainiert.
Die kurze Wiederholung des ursprünglichen Laufs reproduziert alle
acht Logits bei allen Eingriffen. Im verlängerten Lauf stimmen alle
Exporte bis Update 480 byteweise mit dem jeweiligen kurzen Lauf
überein. Sämtliche 11.340 Antworten aus den 105 Exporten stimmen
mit einem maximalen Logit überein. Beim langen Lauf 24.480
Zielentscheidungen und 72.000 Übergänge, beim kurzen 5.760 und 15.840.
Alle Graphen haben 48 Neuronen und 400 Synapsen.
Die 30 Läufe mit Prüfungen brauchten 31,12 CPU-Sekunden
bei bis zu 36.664 KiB RSS je Prozess. Die erneute Generierung
benötigte 0,55 CPU-Sekunden und bis zu 38.776 KiB.

~~~sh
python3 -B docs/benchmarks/tools/dialog_role_order.py docs/benchmarks/dialog-roles/order.json.gz
cargo build --locked --release --example neural_dialog --features checkpoint
python3 -B docs/benchmarks/tools/dialog_role_order.py neu.json.gz --train neue-graphen \
  --binary target/release/examples/neural_dialog
~~~

[Protokoll für die Gruppen im rekurrenten Graphen](dialog-roles-regions-protocol.md)
