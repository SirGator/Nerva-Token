# H70-B2 · Schreibentscheidungen im Tokenstrom

Alle zehn Modelle erfüllten das vorab festgelegte Kriterium für
eingestreute Einträge. Nach 1.024 Fülltokens, einem Reset in der
Mitte und einem vor der Abfrage waren 18.601 von 19.200
Einzelantworten korrekt. Acht Modelle erreichten mindestens 90 %
auf beiden Paarmaßen. Die Paarregel traf alle 19.200 vorgesehenen
Schreibpositionen dieser Bedingung ohne zusätzliche Writes.

[Versuchsplan](h70-stream-protocol.md) · [600 Messzeilen](h70-stream.tsv) ·
[Versuchscode](../../examples/key_value_recall/edge_stream.rs)

| Eingestreute Einträge | Einzelabrufe / 19.200 | Abfragepaare / 19.840 | Schreibpaare / 2.560 |
|---|---:|---:|---:|
| Paarregel, Retention 0,9995 | 18.601 | 18.627 | 2.310 |
| Paarregel, nur abschließender Reset | 18.601 | 18.627 | 2.310 |
| Vorgegebene Schreibpositionen | 18.601 | 18.627 | 2.310 |
| Paarregel, Retention 1 | 19.168 | 19.776 | 2.560 |
| Rekurrenz und Spur gelöscht | 6.528 | 1.216 | 0 |

Die Paarregel nutzt einen mit Rollenlabels trainierten linearen Kopf
und die vorherige erkannte Rolle. Sobald die Ablenkung selbst gültig
aussehende Schlüssel-Wert-Paare enthält, fällt der Abruf mit der
Paarregel auf 5.808 von 19.200 Einzelantworten und null korrekte
Schreibpaare. Die vorgegebene Schreibmaske erreicht dort 18.446
Einzelantworten und 2.254 Schreibpaare. Die Grammatik mit disjunkten
Symbolrollen begrenzt die Aussage über natürlichen Text.

Die Messung verwendet Token `7fc82ab` und NERVA `ff9e408`.
Zur Wiederholung das Beispiel `key_value_recall` im Release-Modus
bauen und mit `--h70-stream SEED` für die zehn Seeds aus dem
Versuchsplan ausführen.
