# Längeres Training löst die acht bekannten Fälle

Der unveränderte direkte Graph mit 1.000 Zellen kann die Tier- und Ortsreihenfolge bei der ersten Antwort gemeinsam verwenden. Das gelingt hier mit **allen acht Entscheidungen bei allen drei Initialisierungen** unter drei verschiedenen Lernzielen. Schon ein zusätzlicher, bisher ungesehener Satz lässt die Trefferzahl stark sinken.

| Ziele mit positivem Gewicht | Richtige erste Antworten im Training /24 | Vollständige Läufe /3 | NLL am ersten Laut | Mit Zwischensatz /24 | Ohne Schreiben /24 |
|---|---:|---:|---:|---:|---:|
| Erster Laut | 24 | 3 | 0,00515 | 10 | 24 |
| Beide Laute | 11 | 0 | 0,69138 | 12 | 12 |
| Alle außer zweitem Laut | 24 | 3 | **0,00261** | 2 | 24 |
| Alle | 24 | 3 | 0,00671 | 5 | 24 |

Die Kombination beider Lautziele ohne die übrigen Wörter hilft hier in keinem der drei Läufe. Der zweite Laut ist bei verschiedenartigen Tieren nach Vorgabe des richtigen ersten Lauts eindeutig. Warum sein Gradient gerade ohne übrige Sprachziele schadet, ist offen. Die drei erfolgreichen Bedingungen erreichen auch nach dem Abschalten neuer synaptischer Spuren dieselben Trefferzahlen auf den kurzen Fällen. Der Test beobachtet nur das erste Verb. Die Teilaufgabe ist auf acht bekannte Vorsätze zu zwei Tieren begrenzt. Die Folgestudie muss ganze Fortsetzungen und weitere Tiere prüfen.

Alle zwölf Läufe nutzen die gleichen 153.600 Übergänge und je 460.800 interne Schritte für ihre Trainingsvorwärtsläufe. Bei nur einem Laut erhalten 6.144 Positionen positives Gewicht, bei zwei Lauten 12.288, ohne den zweiten Laut 147.456 und beim vollen Satz alle 153.600. Die Phasen wechseln nach 768 und 1.152 Updates. Gegenüber dem [früheren Kurzlauf](direct-binding-micro.md) wächst damit auch die Dauer der ersten beiden Phasen. Summierte CPU-Laufzeit 1.342,92 s, maximaler RSS 23.584 KiB je Lauf.

[Versuchsplan](direct-binding-targets-protocol.md) · [Lernverläufe und Abstände zum stärksten Konkurrenten](direct-binding-targets.tsv) · [Prüfung](tools/direct_targets.py)

~~~bash
python3 -B docs/benchmarks/tools/direct_targets.py --jobs 6
python3 -B docs/benchmarks/tools/direct_targets.py --report docs/benchmarks/direct-binding-targets.tsv
~~~
