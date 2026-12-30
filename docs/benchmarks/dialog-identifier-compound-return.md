# Warum wiederholt sich der erste Teil eines Python-Namens?

Bei 384 neuen Anfragen mit dem Namen am Ende ohne Punkt (`terminal`) erzeugt das [gemischt trainierte Netz](dialog-identifier-compound-protocol.md) den richtigen Anfang einschließlich `_` in allen 384 Fällen. In 277 Fällen folgt der richtige zweite Teil, in 94 der erste Teil noch einmal. Das Ergebnis bezieht sich auf den erzeugten Namen. Am Ende stimmen 265 vollständige Python-Ausdrücke.

## Den ersten Ausgabereiz ersetzen

Wir spielen jede Frage im eingefrorenen Netz erneut vor. Im ersten Zweig erhält es seinen korrekten ersten Namensteil, im zweiten den anderen und im dritten einen unbeteiligten, ebenfalls geübten Teil. Danach folgt in allen Fällen derselbe Unterstrich. Der Kontrollteil ist in beiden Namensrichtungen identisch. Jeder der 16 möglichen Kontrollteile kommt pro Panel 24-mal vor, jeder Name hat acht unterschiedliche Kontrollen. Alle drei Verläufe dauern gleich lang. Die Eingriffe werden ausschließlich zur Diagnose benutzt.

Von den 94 Wiederholungen bleiben **78 beim ersten Teil aus der Frage**, obwohl dieser Teil bei der Rückführung durch einen dritten ersetzt ist. Die übrigen 16 liefern nun den richtigen zweiten Teil. Kein Fehler folgt dem eingesetzten dritten Teil. Das spricht gegen eine Erklärung aller Wiederholungen durch das gerade ausgegebene Token. Der erste Namensteil ist bereits Teil des Eingabereizes.

| Namen und Position | Erste Entscheidung richtig /384 | Zweite nach richtigem Anfang /384 | Zweite nach vertauschtem Anfang | Zweite nach drittem Teil | Wiederholungen beim richtigen Anfang | Davon gleiches Wort trotz drittem Teil |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Neu, ohne Punkt | 384 | 277 | 301 | 289 | 94 | 78 |
| Neu, mit Punkt | 337 | 296 | 313 | 305 | 70 | 60 |
| Bekannt, ohne Punkt | 384 | 344 | 362 | 351 | 40 | 27 |
| Bekannt, mit Punkt | 382 | 348 | 367 | 355 | 36 | 25 |

Bei vertauschtem Anfang erhält das Netz den gewünschten zweiten Teil selbst schon vor dem Unterstrich. Ein Anstieg dort beweist deshalb keine bessere Verarbeitung der ursprünglichen Reihenfolge. Die zweite Entscheidung in der Tabelle setzt stets den eingegebenen Anfang voraus. Bei neuen Namen mit Punkt gelangen im freien Lauf 337 richtige Anfänge und danach 249 richtige zweite Teile. Der Prüfer vergleicht jeden tatsächlich übereinstimmenden Anfang mit der freien Ausgabe.

## Gerichteter Reizeffekt und Wiederholung

Wie bei der [Untersuchung einzelner Buchstaben](dialog-identifier-feedback.md) verwenden wir den Abstand der beiden jeweiligen Ausgangslogits. Hier wirkt der erste Teil vor der Entscheidung vier neuronale Takte lang, davon zwei mit dem Unterstrich als weiterem Reiz. Nach der [Zerlegung in Lean](https://github.com/SirGator/NERVA_Math/blob/33154c4/docs/token-return.md) ist die kleinere der beiden gewünschten Differenzen genau `C − R − |B|`. Dabei steht C für die Wirkung des vertauschten Namens in der Frage, R für die relative Begünstigung einer Wiederholung durch die Rückführung und B für die gemeinsame Vorliebe für einen der Kandidaten. Der Prüfer vergleicht diese Formel mit der direkt gemessenen kleineren Differenz. Die angegebenen Mediane werden für jede Größe einzeln über die 192 Umkehrpaare gebildet.

| Namen und Position | C | R | Betrag B | Kleinere Differenz | Beide gewünschten zweiten Teile gewinnen /192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neu, ohne Punkt | 1,022 | 0,393 | 0,996 | 0,067 | 101 |
| Neu, mit Punkt | 1,414 | 0,428 | 1,323 | 0,395 | 113 |
| Bekannt, ohne Punkt | 2,681 | 0,375 | 0,461 | 1,258 | 155 |
| Bekannt, mit Punkt | 3,112 | 0,354 | 0,564 | 2,183 | 156 |
| Neu, vor der Formatvorgabe | 0,428 | 1,045 | 2,483 | −2,973 | 0 |
| Neu, am Anfang der Frage | 0,118 | 1,661 | 2,349 | −3,789 | 0 |

An den geübten Positionen unterscheidet der Graph bekannte Namen deutlich stärker nach der Reihenfolge als neue, während die mittleren Rückwirkungen ähnlich sind. Für den nächsten Lernversuch bietet es sich an, bei gleichbleibendem ersten Wort gezielt verschiedene zweite Wörter in derselben Übung zu zeigen.

## Welche Zustände tragen die Wirkung?

Unmittelbar vor dem Ereignis zum Antwortbeginn entfernen wir die kurzfristigen Synapsenspuren oder setzen die neuronale Aktivität zurück. Ohne Spuren steigt die Zahl richtiger zweiter Teile nach richtigem Anfang bei neuen Namen ohne Punkt von 277 auf 283. Mit Punkt fällt sie von 296 auf 284. Nach Rücksetzen der neuronalen Aktivität sind es jeweils **null**. Das gilt auch beim kompletten Neustart. Das Zurücksetzen kann das Netz allgemein aus dem eingeübten Arbeitszustand bringen. Aus diesen Eingriffen folgt keine Aussage über die Notwendigkeit synaptischer Spuren während des Trainings.

## Reproduktion

Ein Entwicklungsstart 16464. Vier Eingriffe mit je 3.072 Fragen, je eine Messung vor der ersten Ausgabe und drei Fortsetzungen. Auf der RTX 3060 zusammen 286,1 Sekunden Laufzeit, 228,4 CPU-Sekunden und maximal 299.644 KiB Prozessspitze bei parallelem Training. GPU-Speicher wurde für die Diagnostik nicht pro Prozess erfasst. Keine weitere Optimierung der Gewichte.

~~~sh
python3 -B docs/benchmarks/tools/dialog_identifier_compound_return.py \
  docs/benchmarks/dialog-lexicon/compound-mix-16464.json.gz \
  docs/benchmarks/dialog-lexicon/return-mix-16464.json.gz
~~~
