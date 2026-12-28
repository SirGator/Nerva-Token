# Geänderte Rangfolge, kein besserer Start

Im [vorigen Versuch](direct-local-exposure.md) hätte eine separate
Zentrierung für den ersten Satz bei vielen hemmenden Kontakten die
Quellwahl verändert. Jetzt wirkt sich jede alternative Wahl auf die
weitere Graphentwicklung aus. **Keine Verbesserung beim Start**.
Bei gemeinsamer Zentrierung gelingen zwei von 320 ersten Antworten
ab Tiername, beim separaten Zentrieren des ersten Satzes keine.

## Geänderte Entwicklung

[Vorab festgelegte Bedingungen](direct-local-ranking-protocol.md).
20 neue Grundgraphen mit zwei Verbzuordnungen. Die lokale Auswahl kann
die Statistik zweier Beobachtungsgruppen über
[`CenteredPairing::within_groups`](https://github.com/SirGator/NERVA/blob/a9fd3a1/src/development/local_pairing.rs)
nutzen. Bei getrennter Zentrierung der Antwort bleibt die Varianz der
Quelle über alle Beobachtungen erhalten. Bei „beide“ entfernen wir
auch die Varianz zwischen den beiden Quellmittelwerten. Nur zur
Diagnose kennt die Ausbildung hier die Satzposition. Der klassische
Lernweg ist weiterhin die Referenz. Die Gewichte und Zellströme
verwenden in allen Fällen die ungeteilten Beobachtungen.

| Separate Zentrierung | Start ab Tier / 320 | Start mit Modalverb / 320 | Strom ab Tier / 10.240 | Strom mit Modalverb / 10.240 | Neu gewachsene I |
|---|---:|---:|---:|---:|---:|
| Keine | 2 | 250 | 9.122 | 10.106 | 2.531 |
| Erster Satz, Antwort | 0 | 227 | 9.068 | 10.082 | 1.981 |
| Erster Satz, beide | 1 | 222 | 8.902 | 10.098 | 2.012 |
| Erster Satz, Antwort nur bei I | 2 | 236 | 8.906 | 10.142 | 2.213 |
| 13. Satz, Antwort | 6 | 244 | 9.146 | 10.094 | 2.538 |
| 13. Satz, beide | 6 | 246 | 9.369 | 10.113 | 2.531 |

Unter der primären Intervention bleiben von 2.531 ursprünglich
hemmenden Verbindungen 1.589 mit genau gleicher Quelle und gleichem
Ziel erhalten. Von 10.909 erregenden bleiben 10.692 gleich.
Eine andere Reihenfolge der Geburten kann schließlich doch dieselbe
Verbindung liefern. Entsprechend unterscheiden sich die Zahlen von
der lokalen Gegenrechnung. Die gemessene Veränderung reicht nicht
aus, um den früheren Startfehler zu beheben. Ein Wechsel zu einer
positionsabhängigen Lernregel ist durch dieses Ergebnis nicht begründet.

## Reproduktion

[Gewachsene Kontakte, Wortfolgen und Prozessdaten](direct-local-ranking).
240 Prozesse mit 700,687 CPU-Sekunden und maximal 20.232 KiB RSS je
Prozess. Der Test mit nur einer nichtleeren Beobachtungsgruppe ergibt
identische Kontaktwahl, Gewichte und Zellströme.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_ranking.py
python3 -B docs/benchmarks/tools/direct_local_ranking.py --collect /tmp/new-ranking --jobs 6
~~~
