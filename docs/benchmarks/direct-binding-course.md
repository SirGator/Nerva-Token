# Zwei Orte und zwei Tiere lernen

Beim Start 14701 lernte der direkte Graph mehr passende Fortsetzungen,
wenn er zuerst die kurzen Texte sah. Die Ortsangabe steuert die Wahl
zwischen den beiden Tieren weiterhin kaum. Dieselbe Szene muss dazu
je nach erster Nachfrage zwei unterschiedliche Antworten ergeben.

| Lernfolge | NLL aller Ziele | NLL der Verben | Erstes Verb richtig / anderer Ort / sonstige | Ganze Antwort von 192 | Beide Nachfragen von 96 |
|---|---:|---:|---:|---:|---:|
| Lang, lang | 0,7211 | 3,5808 | 32 / 33 / 127 | 0 | 0 |
| Kurz, lang | 0,6519 | 1,5452 | 80 / 78 / 34 | 32 | 0 |
| Lang, kurz | 1,5024 | 3,3817 | 48 / 49 / 95 | 3 | 0 |
| Gemischt | 0,6400 | 2,2405 | 56 / 56 / 80 | 16 | 0 |
| Kurz, lang, paarweise | 0,7367 | 2,2384 | 54 / 54 / 84 | 9 | 0 |
| Paarweise mit Kontrast | 0,6717 | 1,7649 | 61 / 61 / 70 | 27 | 1 |

Die Verluste in Nats nutzen jeweils das richtige Präfix. Ab dem ersten
Verb generiert das Modell bei allen Treffermessungen in der Tabelle
frei bis zum Endsymbol. Bei gleicher Datenmenge sehen die mittleren
drei Lernfolgen genau dieselben Batches. Die erste Zeile verbraucht
36.864 zusätzliche Zielübergänge. Die letzten beiden Zeilen isolieren
die Wirkung des Kontrasts bei gleicher paarweiser Anordnung.

## Was die Kontrollen zeigen

* Der niedrigste Gesamtverlust entsteht beim Mischen. Das Netz kann
  viele einfache Wörter vorhersagen und die Verbentscheidung verfehlen.
* Bei kurz vor lang sinken die vollständigen Antworten ohne neue
  synaptische Spuren von 32 auf 12. Der Verbverlust steigt auf 2,6065.
  Mit bekannten Tierpaaren gelingen 81 Antworten und ein Fragepaar.
  Auch dann wählt das Netz am ersten Verb 95-mal das richtige Tier und
  97-mal das andere. Eine passende Tierauswahl allein löst die Bindung
  an den Ort noch nicht.
* Der Kontrast verbessert die Zahl vollständiger Antworten gegenüber
  dem paarweisen Training um 18. Ein einziges beidseitig gelöstes Paar
  unterschreitet die [vorab gesetzte Grenze](direct-binding-course-protocol.md)
  von 68 deutlich. Die unabhängigen Testpaare bleiben geschlossen.

Wir prüfen als Nächstes [die Zeit zwischen zwei Reizen](direct-binding-period-protocol.md)
mit der Lernfolge kurz vor lang. Diese Folge hatte den niedrigsten
Verbverlust und die meisten vollständigen Antworten.

## Nachvollziehen

Sechs CPU-Läufe mit je 3.072 Updates verbrauchten zusammen 2.907,25
Prozesslaufsekunden bei maximal 25.236 KiB RSS pro Prozess. Laufzeiten
überlappen. Das ist eine Diagnose an einer Initialisierung.

```sh
python3 -B docs/benchmarks/tools/direct_course.py --report docs/benchmarks/direct-binding-course
```

[Verlaufsdaten](direct-binding-course/results.tsv) und
[Einzelentscheidungen](direct-binding-course/free.tsv) enthalten auch
die Diagnosen mit verkürztem Text und unterbrochener Spurbildung.
