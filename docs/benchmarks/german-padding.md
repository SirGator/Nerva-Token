# Unterschiedlich lange deutsche Texte in einem GPU-Batch

Gemeinsame Aufnahmen kürzen die Zeit für 58.490 echte Übergänge von
17,06 auf 10,54 Sekunden. Bei unveränderter Reihenfolge der
Gradientensummen sind alle vier eingefrorenen Modelle **bytegleich**.

## Messung

Wie im [Protokoll](german-years-protocol.md) angekündigt, trainieren
wir zweimal mit und zweimal ohne Auffüllung. Pro Prozess laufen
zwei Epochen mit denselben 32 Beispielen, 320 Zielen und acht Updates
auf der RTX 3060. Die beobachteten Spitzen im Grafikspeicher sind
Stichproben des einzelnen Prozesses. Die reale Spitze kann höher
liegen. RSS bezeichnet den höchsten Arbeitsspeicher des Prozesses.
Die Zeit enthält Start und Export. Die GPU wird auch für den Desktop
verwendet.

| Version | Zusatzperioden höchstens | Zeit beider Läufe in s | Echte Übergänge/s | RSS in KiB | GPU in MiB | Letztes Verlustfenster |
|---|---:|---|---|---|---:|---:|
| [Erster Versuch](german-years/padding.json) | 0 | 17,585 / 17,578 | 3.326 / 3.327 | 325168 / 326868 |234|2,528095|
| Erster Versuch |128|11,056 / 11,056|5.290 / 5.291|431672 / 431456|778|2,541467|
| [Getrennte Summen](german-years/ordered.json) |0|17,060 / 17,055|3.428 / 3.429|326356 / 326684|234|2,528095|
| Getrennte Summen |128|10,540 / 10,538|5.550 / 5.550|430980 / 430896|778|2,528095|

In der ersten Version (`5c5e01a` mit Framework `6dfdff7`) stimmen
Wiederholungen derselben Einstellung überein. Das Gruppieren ändert
aber die Summenreihenfolge in FP32. Bei gleicher Lernaufgabe liegt
das am stärksten abweichende Verlustfenster um 0,047047 auseinander.
Eine nachträgliche Diagnose mit dem korrigierten Rückwärtslauf ergab
schon beim ersten Versuch den Kontrollgraphen. Wegen paralleler
GPU-Arbeit verwenden wir diesen Lauf nur zum Vergleich der Dateien.

Die zweite Version (`ae736de` mit Framework `8818f9e`) führt die
gemeinsame Vorwärts- und Rückwärtsrechnung mit getrennten
[Teilsummen](https://github.com/SirGator/NERVA/blob/8818f9e/src/compute/cuda/activity/device.rs)
aus. Die [Aufrufstelle](../../src/model/fast_training/language/resident.rs)
bewahrt beim Addieren die ursprünglichen Gruppen gleich langer
Beispiele. Für die Zeitmessung haben wir vor dem Commit kompiliert.
Die anschließende Bereinigung betraf nur den Checkpoint-Lader und
Formatierung. Die ausführbaren Dateien sind in den Messdaten durch
SHA-256 gekennzeichnet.

Bei der erneuten Messung ohne konkurrierenden eigenen Trainingslauf
erreichen wir das **1,619-Fache** des Durchsatzes des aktuellen
Kontrolllaufs. Jede Zeile der vier Lernkurven ist bis auf die Zeit
identisch. Die Exporte stimmen untereinander und mit der ersten
Kontrolle überein. SHA-256 lautet
`69d5fda0dd7c6f445e11feec5e7585186ac4a5b81349c6cc563152ae23e60104`.
Die GPU benötigt in den Stichproben 544 MiB zusätzlich.
Das Ergebnis gilt für den getesteten Längenmix und die verwendete
Hardware. Für andere Batchgrößen oder sehr lange Absätze kann das
Verhältnis anders ausfallen.

## Nachprüfen

~~~sh
for run in padding ordered
do
  python3 -B docs/benchmarks/tools/german_year_train.py \
    "docs/benchmarks/german-years/$run.json"
done
~~~

Die [Anleitung](../neural-dialog.md) enthält den Aufruf des
Trainings und Hinweise zur Fortsetzung älterer Zwischenstände.
Die [mathematische Prüfung](https://github.com/SirGator/NERVA_Math/blob/b5dcbac/docs/recording.md)
behandelt die Maskierung. Gleiche reelle Summen allein garantieren
keine bitgleichen Gleitkommaergebnisse.
