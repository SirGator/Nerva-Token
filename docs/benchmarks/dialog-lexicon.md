# Die zweite Stelle scheitert bereits beim Einüben

**Keine der beiden Varianten löst ein einziges der 256 neuen
Namenspaare in beiden Richtungen.** Der [vorab gewählte
Vergleich](dialog-lexicon-protocol.md) verlangte 26 mehr durch
unterschiedliche Buchstaben im Training. Neue Kombinationen bekannter
Aufträge gelingen dagegen 207- bzw. 182-mal in 256 Fällen. Das
Namensproblem lässt sich hier schon an den gelernten Teilaufgaben
sehen.

## Freie Antworten

Wie im [Byteversuch](dialog-identifiers.md) sieht `twin` im
zusätzlichen Drittel der Trainingsfälle verdoppelte Buchstaben
und `pair` verschiedene Buchstaben in beiden Reihenfolgen. Die
gemeinsamen 5.376 Zeilen bestimmen das identische Vokabular aus
514 direkt adressierten Ports je Richtung. Der Graph erhält keine
Kennzeichen für Namen. In beiden Trainingsmengen haben alle 26
Kleinbuchstaben eigene positive Zielbeispiele.

| 512 Fragen mit neuen Namen | twin | pair |
|---|---:|---:|
| Formal lesbarer Ausdruck |492|406|
| Name korrekt |0|0|
| Operation korrekt |455|398|
| Zahl korrekt |482|404|
| Nur ein einzelner passender Buchstabe als Name |162|91|
| Gleiche Ausgabe für beide Richtungen von 256 |219|233|

Bei den 224 Umkehrpaaren, deren Namen in beiden Richtungen als
zwei Einzelzeichen dargestellt sind, bleiben beide bei null.
Die restlichen Paare enthalten in einer Richtung `an`, `da`, `de`
oder `du` als ein einziges Wortstück.

## Entwicklung der einzelnen Entscheidungen

Diese nachträgliche Diagnose verwendet alle 8.064 Trainingsfragen
und alle 512 Zusatzfragen je Epoche. Vor jeder Entscheidung ist
nur der bis dahin korrekte Antwortanfang gegeben. Die erste
Entscheidung stimmt in allen 512 Prüffällen am Ende mit der freien
Ausgabe überein. Die folgenden Tabellen beschränken sich auf Namen
mit zwei Zeichen und genau zwei Token. Ein richtiges zweites Zeichen
kann mit einem falschen ersten Zeichen zusammenfallen. Die Spalte
`beide` prüft dieselbe Zeile an beiden Stellen. `Rest` verlangt
sämtliche weiteren Entscheidungen einschließlich des Endsignals
mit jeweils richtigem Präfix.

| Modell | Epoche | Trainingsfälle | Erstes | Zweites | Beide | Rest | Leerstelle oder `[` an Stelle 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
|twin|6|2380|945|963|424|1315|1388|
|twin|12|2380|1159|1305|677|1746|1071|
|twin|18|2380|1177|1495|750|1866|750|
|pair|6|2455|344|78|0|1181|2278|
|pair|12|2455|462|10|0|1838|2436|
|pair|18|2455|442|76|0|2100|2216|

Bei `pair` beginnen zuletzt 442 dieser geübten Fälle mit dem richtigen
Buchstaben. In 337 davon steht danach bereits ein Leerzeichen oder
eine öffnende eckige Klammer. Der Graph wechselt häufig zu früh
zum nächsten Teil des Ausdrucks. Dass er beide Buchstaben selbst
auf den geübten Fragen nie gemeinsam trifft, schränkt die Aussage
über Generalisierung stark ein.

| Modell | Epoche | Neue Fälle | Erstes | Zweites | Beide | Rest | Leerstelle oder `[` an Stelle 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
|twin|6|480|135|15|0|314|369|
|twin|12|480|151|20|0|373|306|
|twin|18|480|168|34|0|424|239|
|pair|6|480|68|5|0|293|465|
|pair|12|480|94|0|0|402|478|
|pair|18|480|91|12|0|442|425|

## Ressourcen und Prüfung

4.536 Updates je Graph, Start 16464, 18 Epochen, am Ende
1.220 Neuronen und 47.620 Synapsen. RTX 3060, maximaler
Prozess-RSS in KiB und abgetasteter GPU-Speicher in MiB.
Die letzte Spalte summiert die drei Positionsprüfungen, ohne
Export. Beide Läufe teilen eine Initialisierung. Die Werte sind
keine Schätzung der Streuung über unabhängige Startgraphen.

| Lauf | Übergänge | Ziele | Training s / RSS / GPU | Freie Ausgabe s / RSS | Drei Zwischenstände s / RSS |
|---|---:|---:|---|---|---|
|twin|5803056|962136|[503,37 / 387404 / 650](dialog-lexicon/twin-16464.json.gz)|7,54 / 297744|[92,97 / 299028](dialog-lexicon/growth-twin.json.gz)|
|pair|5805756|963486|[501,35 / 386536 / 586](dialog-lexicon/pair-16464.json.gz)|7,53 / 297064|[94,28 / 299000](dialog-lexicon/growth-pair.json.gz)|

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-lexicon
for v in twin pair
do
  src="$d/$v-16464.json.gz"
  python3 -B "$tools/dialog_lexicon.py" "$src"
  python3 -B "$tools/dialog_prefix_growth.py" "$src" "$d/growth-$v.json.gz"
done
~~~

Für eine Wiederholung `dialog_lexicon.py` mit neuem Archivpfad und
`--train NEUER_ORDNER --variant twin` bzw. `pair` aufrufen. Bei
`dialog_prefix_growth.py` beide neuen Archivpfade und
`--root NEUER_ORDNER --device 0` verwenden. Beide Programme nutzen
denselben Build von `neural_dialog` mit `checkpoint,cuda`.

Der [Versuch mit kleinen Alphabeten](dialog-words-protocol.md)
trennt die Frage nach der Zeichenfolge von der eigentlichen
Anwendung einer Regel.

Bei [zwei Takten](dialog-lexicon-speed.md) werden frühzeitige
Wortgrenzen seltener. Die umgekehrten Namen bleiben schwierig.
