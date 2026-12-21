# Validierungsbasierte Suche nach Token-Readouts

```sh
cargo run --locked --release --example memory_copy -- --search
```

Die Suche verwendet die [Delayed-Copy-Datensplits](multiscale-delayed-copy.md)
mit 64 zusätzlichen Trenntokens. Der Framework-Generator erzeugt sechs
Readout-Varianten. Für jede Variante und jeden der fünf Seeds startet
das Training vom gleichen initialisierten Backbone des jeweiligen Seeds
und führt 20 Updates auf dem Kopiersuffix aus. Die Varianten decken
einen deaktivierten Speicher, einzelne Retentionen von 0,50 und 0,99
sowie die Kombination 0,90 und 0,99 bei Mischanteilen von 0,15, 0,35
und 0,65 ab. Aktive Retentionen werden gemeinsam mit dem Backbone trainiert.

Die drei Auswahlziele sind mittlerer Validierungsverlust, Parameterzahl
und Bytes des zusätzlichen Inferenzzustands. Durchsatz, tatsächlicher
Trainingsaufwand und Gesamtspeicherverbrauch gehen in diese Suche nicht
ein. Die Testdaten werden ausschließlich für die Pareto-Front ausgewertet.

| Variante auf der Front | Parameter | Kontextbytes | Validierungsverlust | Testverlust | Testgenauigkeit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard-Readout | 202 | 0 | 1,139102 | 1,129201 | 25,7 % |
| Eine lange Retention | 203 | 32 | 1,137674 | 1,128994 | 25,7 % |
| Zwei Retentionen, Mischanteil 0,65 | 204 | 64 | 1,130804 | 1,125854 | 28,0 % |

Die zwei Retentionen mit höherem Mischanteil liefern den niedrigsten
Validierungs- und Testverlust. Alle ausgewählten Varianten bleiben auf
dieser Aufgabe unter der Trefferquote einer gleichverteilten Vorhersage
über die drei Nutzsymbole. Die [CSV](multiscale-copy-search.csv) enthält
auch die dominierten Kandidaten mit ihren Validierungsmetriken.

Gemessen auf CPU mit NERVA `1b5f02d` und NERVA Token `dc2029a`.
