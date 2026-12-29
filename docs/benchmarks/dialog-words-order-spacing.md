# Geht die zeitliche Reihenfolge schon am Eingang verloren?

Bei 40 eingefrorenen Netzen aus der [Prüfung der späten Reihenfolgeübung](dialog-words-suffix-check.md)
reagieren die [Antworten empfindlich auf die Lage einer Pause](dialog-words-rhythm.md).
Hier untersuchen wir nur die beiden Endsilben in der ersten Definition.
Alle passenden Eingänge sind frei von eingehenden Kanten und während der
ersten drei Takte (`Ein`, Leerzeichen, erste Silbe) unbenutzt.
Daher liefert der isolierte Zellübergang für diese beiden Zellen die
tatsächliche Antwort nach dem sechsten Takt. Bei der späteren Frage
wären diese Annahmen verletzt.

## Messung

Jede Zelle erhält ihren Reiz früh, mittig oder spät. Von den drei
Plätzen bleibt einer leer. Allein an der mittleren Position kann
dieselbe Zelle bei beiden Reihenfolgen denselben Reiz empfangen.
Für das Paar nehmen wir den kleinsten Abstand zwischen verschiedenen
Reihenfolgen in der Maximumsnorm. Die [Lean-Rechnung](https://github.com/SirGator/NERVA_Math/blob/fe2964e/src/NERVA/Dynamics/OrderSpacing.lean)
reduziert die neun Vergleiche auf vier und liefert eine Fehlerschranke.
Der Python-Test gleicht die Formel für alle 729 Belegungen aus drei
Werten gegen vollständige Aufzählung ab. Der Abstand dient ausschließlich
der Diagnose. Die Tokenentscheidung entsteht wie zuvor aus dem Graphen.

Jede der 20 Initialisierungen je Verfahren liefert 24 Namenspaare
mit je zwei Kategorien. Dasselbe Eingangspaar kann mehrfach vorkommen.
Eine Gruppe verlangt vier richtige erste Ausgabezeichen für beide
Definitionen und beide Fragen. Die Spalten nach dem Median zählen
vollständig gelöste Gruppen von 960.

| Training | Kleinster Abstand | Median | Ohne Pause | Danach | Davor | Dazwischen | Alle drei Pausen |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reihenfolge spät | 0,002450 | 0,044028 | 251 | 170 | 0 | 100 | 0 |
| Gleiche Batches gemischt | 0,009675 | 0,034870 | 0 | 0 | 0 | 0 | 0 |

Keine Kollision in 1.920 Gruppen. Selbst bei einem Messfehler von
0,001 pro Zelle bleiben diese beiden Reihenfolgen am betrachteten
Zeitpunkt für jedes geprüfte Paar unterscheidbar. Bei Start 16771
beträgt der kleinste Abstand 0,09376. Von 48 Gruppen ohne Pause
gelingen alle, mit der Pause vor den Endsilben keine. Ein vollständiger
Informationsverlust am Eingang scheidet damit für diese Beispiele aus.
Ob die weiteren Zellen diese Unterschiede nutzen und wie lange sie
bestehen, bleibt offen. Der Abstand sagt auch nichts über andere Namen,
größere Zeitunterschiede oder Störungen während der Verarbeitung.

## Reproduktion

Die bestehende Zeitmessung und die archivierten Antworten werden mit
den unveränderten Modellprüfsummen verknüpft. Die zusätzlichen 40
CPU-Prozesse benötigten zusammen 0,194 CPU-Sekunden und 0,215 Sekunden
Laufzeit bei maximal 109.932 KiB RSS pro Prozess. Die Werte schließen
das frühere Training und die Python-Auswertung aus.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_order_spacing.py dialog-words/suffix-check.json.gz \
    dialog-words/rhythm.json.gz dialog-words/order-spacing.json.gz
~~~

Für eine erneute Messung eine freie letzte Datei wählen und
`--root VERZEICHNIS_DER_40_NETZE --binary NEURAL_DIALOG` anhängen.
