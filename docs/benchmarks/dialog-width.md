# Die Zahl hat zwei Stellen. Welche kommt zuerst?

Im [vorab festgelegten Vergleich](dialog-width-protocol.md) erhält
ein Drittel der Beispiele eine zusätzliche Ziffer. Danach zeigt der
direkte Graph in 169 von 256 Fragen eine zweistellige Zahl. Nur
**26 von 256** enthalten den richtigen Wert. Im gemeinsamen Vergleich
mit der [lokalen Referenz](dialog-programs.md) bleibt die Gesamtzahl
korrekter Ausdrücke bei 64 von 160.

| Prüfgruppe | Zuvor `varied` | Jetzt `width` | Entwicklungsziel | Jetzt auf den gemeinsamen 32 |
|---|---:|---:|---:|---:|
| Ungeübte Kombination |256|233|230|30|
| Andere Reihenfolge |256|236|230|31|
| Neuer Wortlaut |0|0|–|0|
| Unbekannter Name |0|0|–|0|
| Zweistellige Zahl |0|26|192|3|
| Gesamt |512/1280|495/1280| |64/160|

In den ersten beiden Gruppen stimmen alle Variablen und Operatoren.
Die 43 Fehler betreffen den Zahlenwert. Der Gewinn von 26 Antworten
bei längeren Zahlen geht hier mit mehr als ebenso vielen Fehlern bei
kurzen Zahlen einher. Der neue Wortlaut führt 32 Mal zum sofortigen
Stopp und 60 Mal zur Längengrenze. Alle 256 unbekannten Namen werden
durch bekannte ersetzt. Die [Aufgaben](tools/dialog_programs.py)
überprüfen einen sehr kleinen Teil von Python. Eine Bewertung freier
Programmierhilfe steht aus.

## Welche Antwort ersetzt die zweistellige Zahl?

Die zusätzlichen Kategorien wurden bei der Fehleranalyse festgelegt.
Wir prüfen in dieser Reihenfolge jeweils die erste zutreffende
Beschreibung. Alle 256 generierten Antworten sind im eingeschränkten
Syntaxbaum auswertbar. Kein Ausdruck wird ausgeführt.

| Operand | Anzahl |
|---|---:|
| Richtiger Wert |26|
| Eine der zwei gegebenen Ziffern |87|
| Beide Ziffern vertauscht |26|
| Eine der gegebenen Ziffern verdoppelt |85|
| Anderer Wert |32|

Eine reine Übertragung der Ziffern als ungeordnete Menge würde hier
nicht ausreichen. Für die [gesonderte Kopierprüfung](dialog-year-copy-protocol.md)
entfallen die gleichzeitigen Entscheidungen über Namen und Operator.
Ob das Formatieren einzelner Zahlen bereits ohne diese zusätzlichen
Anforderungen versagt, lässt sich an diesem Versuch allein nicht ablesen.

## Kosten und Wiederholung

Ein Startgraph, 3.024 Updates, 3.362.688 Übergänge, 612.864 Ziele,
1.150 Zellen und 44.645 Kanten am Schluss. Das Training auf der
RTX 3060 dauerte 376,93 Sekunden, mit 368.692 KiB maximalem RSS und
330 MiB beobachtetem GPU-Prozessspeicher. Die Generierung dauerte
4,02 Sekunden bei 294.656 KiB RSS. Während des Trainings lief
kurzzeitig auch ein CUDA-Regressionslauf. Die Zeiten sind keine
isolierte Geschwindigkeitsmessung. Das letzte Verlustfenster mit
vorgegebenem Antwortanfang lag bei 0,139248 pro Ziel.

[Kurve und alle Antworten](dialog-programs/width.json.gz).
Die [Auswertung](tools/dialog_program_runs.py) prüft Datensatz,
Trainingsablauf, Fälle und Hashes. Direkter Graph und
Ausgabeentscheidung entsprechen dem [ersten Versuch](dialog-programs.md).

~~~sh
for v in varied width
do
  python3 -B docs/benchmarks/tools/dialog_program_runs.py \
    "docs/benchmarks/dialog-programs/$v.json.gz"
done
~~~
