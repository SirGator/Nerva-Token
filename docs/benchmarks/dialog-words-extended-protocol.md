# Prüfplan für längeres Lernen zweier Zuordnungen

In der Erprobung verschiedener Übergänge von Gleichheit zur
Eigenschaftszuordnung war die direkte Übung der Zuordnung am stärksten.
Bei drei bereits bekannten Graphen gelangen 396 von 396 vollständigen
Gruppen. Alle vier Eigenschaftsbelegungen und beide Fragen an dieselben
zwei neuen Namen mussten korrekt sein. Die bekannte Aufgabe lautet
beispielsweise `AB1|BA2?AB` mit der Antwort `1.`. Die folgenden Grenzen
werden vor der Auswertung an weiteren Starts festgelegt.

20 neue Startzahlen 16668 bis 16687 mit den bisherigen
Zeichenpermutationen, je 18 geübten und 12 neuen Namen, direkte Ports
und 32 innere Zellen. Die Struktur bleibt fest. Jede Übungseinheit
umfasst 1.224 Updates zu je 24 Folgen. X enthält nur unterschiedliche
Eigenschaften, U alle Belegungen. Je Zeichen ein Takt und zwei
weitere Takte vor der ersten Antwort, außer in E. Wiederholungen
verwenden dieselben Beispiele in anderer Reihenfolge.

| Variante | Einheiten | Geprüfte Änderung gegenüber A |
|---|---|---|
| A | XXUU | Referenz des längeren Lernens |
| B | XU | Halbe Trainingsdauer mit relativ gleich langen Phasen |
| C | XUXU | Dieselben vier Einheiten in anderer Reihenfolge |
| D | XXUU gemischt | Dieselben Batches global durchmischt |
| E | XXUU | Zwei Takte pro Zeichen und einer vor der Antwort |
| F | XXUU | Keine kurzfristigen Schreibvorgänge |
| G | XXUU | Kein aktivitätsabhängiges Zellupdate-Gate |

Primär vergleichen wir A und B nach ihrem jeweiligen letzten Update.
A soll mindestens 120 zusätzliche vollständige Gruppen aus den
240 Gruppen mit umgekehrten Namen lösen, bei mindestens 14 von
20 Starts in dieser Teilmenge besser sein und mindestens 95 Prozent
der 2.400 übrigen Gruppen lösen. Als zusätzlicher Zuverlässigkeitstest
sollen 16 Starts mindestens zehn der zwölf Umkehrungen und 114 der
120 übrigen Gruppen richtig lösen.

Die weiteren Vergleiche dienen der Diagnose. Insbesondere stimmen die
Batches von C bis Update 2.448 genau mit B überein. Das längere
Gesamtbudget verschiebt die beiden Grenzen der Trainingsphasen von
612 und 1.224 auf 1.224 und 2.448. Damit lässt sich am gleichen
Datenpräfix die Auswirkung dieses Zeitplans messen. Bei D sind Umfang
und Häufigkeiten vollständig erhalten. E ändert das Rechenbudget.
F und G wiederholen das Training mit einer einzelnen Änderung.
Eine bessere Leistung in diesem Versuch erlaubt keine Aussage
über beliebig lange Namen oder das Verstehen von Sprache.
