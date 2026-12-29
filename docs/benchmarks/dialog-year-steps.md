# Welche Folgen hat das letzte Update?

Beim positiven Start des [Jahreszahlversuchs](dialog-year-slow.md)
verliert der Graph **108 von 116 zuvor richtigen Folgen** bei unbekannten
Zahlen mit kurzer Frage. Fünf zuvor falsche Folgen werden richtig.
Damit bleiben 13 von 220. Beim eigenen Trainingssatz fallen 1.619
richtige Folgen weg, 123 kommen hinzu. Der letzte Schritt erklärt einen
erheblichen Teil des Einbruchs. Schon vor ihm schwankte die Leistung.

## Prüfung des Zeitpunkts

Wir haben das [vorab beschriebene Verfahren](dialog-year-intervention.md#prüfung-des-letzten-verlustfensters)
auf demselben Graphen wiederholt. Alle Messpunkte der ursprünglichen
Lernkurve stimmen einschließlich Zellparameter und Verlust bis auf
die Zeitangaben überein. Das eingefrorene Modell ist bytegleich.
Die 330 Verluste, jeweils über 160 Ziele **vor** jedem Update gemessen,
ergeben im Mittel 0,04098833. Der Verlust auf den Trainingsfragen
nach Update 5.280 war in diesem Fenster noch nicht enthalten.

| Update | Verlust des Batches davor | Änderung Retention | Änderung Eingang | Änderung Kopplung |
|---|---:|---:|---:|---:|
|5280|0,24515|−0,05000|+0,01802|−0,01769|
|5200|0,12754|+0,01514|−0,00354|+0,00347|
|5199|0,06618|−0,01438|+0,00557|−0,00546|
|5276|0,09102|−0,01110|+0,01437|−0,01410|
|5279|0,41149|+0,01266|−0,01356|+0,01327|

Das sind die fünf größten Beträge einer einzelnen Parameteränderung.
Die Retention sinkt im letzten Schritt von 0,964288 auf 0,914288.
Der Betrag 0,05 entspricht der Grenze aus Lernrate 0,005,
Fine-Tuning-Faktor 0,2 und komponentenweiser Gradientenbegrenzung 50.
Die [Schranke für gemeinsame Eingangsströme](https://github.com/SirGator/NERVA_Math/blob/fa3e172/docs/slow-drift.md)
beträgt bei diesen beiden Parametersätzen rund 0,644. Der Median
der 330 Werte liegt bei 0,0162. In 139 Fällen liegt die Schranke
über 0,02. Das sind Obergrenzen aus den protokollierten Parametern.

## Modellstände nach dem jeweiligen Update

Die Stände 5.275 und 5.278 sind nachträglich ergänzte Messpunkte.
Wir prüfen alle fünf Entscheidungen unter richtigem Antwortanfang.
Es zählen vollständige Folgen wie im [ersten Eingriff](dialog-year-intervention.md).

| Update | Verlust Training | Alle fünf von 3.520 | Ende | Punkt | Satz | Frage | Neu | Lang |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|5275|0,03555|3378|214|199|191|194|35|14|
|5278|0,22104|2388|193|196|83|96|24|7|
|5279|0,19643|2610|187|182|129|116|21|3|
|5280|0,58509|1114|116|146|17|13|11|12|

Die sechs Aufgaben rechts verwenden jeweils 220 unbekannte Zahlen.
Die Leistung auf der längsten Eingabe bleibt bei allen vier Ständen
niedrig. Die 194 auf der kurzen Frage sind explorativ.

## Gezielter Tausch im Endmodell

Für die drei gemeinsamen Größen setzen wir einzeln oder kombiniert
die Werte von unmittelbar vor dem letzten Update ein. Es bleiben
alle **anderen** Änderungen dieses Updates erhalten. Eine Eins bedeutet
Rücknahme für R (Retention), G (Eingangsverstärkung) oder C (Kopplung).

| RGC | Verlust Training | Vollständig | Ende | Punkt | Satz | Frage | Neu | Lang |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|000|0,58509|1114|116|146|17|13|11|12|
|001|0,47481|1372|134|152|27|24|14|8|
|010|0,47001|1388|136|154|26|24|14|8|
|011|0,38002|1685|169|170|47|36|16|11|
|100|0,14431|2710|183|187|131|136|40|7|
|101|0,10197|2970|178|196|172|150|19|7|
|110|0,10179|2968|178|196|174|146|20|7|
|111|0,20239|2553|180|187|137|85|18|3|

Die Rücknahme der Retention allein bewirkt hier den größten
Einzeleffekt. Der Vergleich von `111` mit dem echten Stand 5.279
zeigt auch den Einfluss der übrigen Änderungen. Die Antwortzahl bei
kurzer Frage sinkt von 116 auf 85. Aus der Tabelle lässt sich keine
allgemeine Auswahlregel für künftige Lernschritte ableiten. Dazu
dient der [neue Trainingsversuch](dialog-year-drift-protocol.md).

## Welche Antworten kehren zurück?

Diese nachträgliche Auswertung ordnet jede der 220 kurzen Fragen über
ihre Jahreszahl zu. Der Stand nach Update 5.279 und das unveränderte
Endmodell nach Update 5.280 teilen die Fragen in vier Gruppen. Die
Spalten zeigen, wie viele Antworten jeder Gruppe nach dem Eingriff
vollständig richtig sind. Jede Zeile geht vom selben Endmodell aus.

| RGC | Richtig /220 | Wieder richtig /108 | Beide Male richtig /8 | Erst bei 5.280 richtig /5 | Beide Male falsch /99 |
|---|---:|---:|---:|---:|---:|
|000|13|0|8|5|0|
|001|24|9|8|4|3|
|010|24|10|7|4|3|
|011|36|16|7|4|9|
|100|136|75|6|3|52|
|101|150|83|8|3|56|
|110|146|81|8|3|54|
|111|85|69|3|0|13|

Die Rücknahme von R allein stellt **75 von 108 verlorenen Antworten**
wieder her (69,4 %). Von den 13 Treffern des Endmodells bleiben neun
erhalten. Weitere 52 Fragen gelingen nach dem Eingriff erstmals in
diesem Dreiervergleich. Damit übersteigt die Summe von 136 den alten
Wert von 116, obwohl 33 verlorene Antworten weiterhin fehlen.

Das zeigt für diesen Graphen, wie stark die aktuelle Dynamik den Abruf
beeinflusst. Der Eingriff nutzt einen früheren Parameterwert. Ob das
Netz ohne diese Information selbst zum alten Verhalten zurückfindet
oder eine übertragbare Regel erhalten hat, bleibt offen. Der letzte
Befehl unten reproduziert alle vier Gruppen aus den vorhandenen Archiven.

## Dateien und Ressourcen

Die [Wiederholung](dialog-year-copy/interventions/tail.json.gz)
benötigte 329,35 s, maximal 318.080 KiB Prozess-RSS und abgetastete
394 MiB GPU-Speicher. Das Archiv enthält die Kurve, 330 Updates und
331 Datei-Prüfsummen. Die [drei Zwischenstände](dialog-year-copy/interventions/steps.json.gz)
wurden in 75,69 s gleichzeitig auf der CPU ausgewertet, je Prozess
38.212 KiB. Der [Faktorenvergleich](dialog-year-copy/interventions/last.json.gz)
benötigte mit vier gleichzeitigen CPU-Prozessen 151,40 s, bei
37.220 bis 45.044 KiB pro Prozess.

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-year-copy
a="$d/slow-positive-16461.json.gz"
p="$d/interventions"
python3 -B "$tools/dialog_year_tail.py" "$a" "$p/tail.json.gz"
python3 -B "$tools/dialog_year_intervention.py" "$a" "$d/final/positive.json.gz" \
  "$p/last.json.gz" --tail "$p/tail.json.gz"
python3 -B "$tools/dialog_year_steps.py" "$p/tail.json.gz" "$p/epoch45.json.gz" \
  "$p/steps.json.gz" --last "$p/last.json.gz"
~~~

Der [Versuch mit einer Schrittgrenze ab Trainingsbeginn](dialog-year-drift.md)
prüft die Wirkung auf beide Initialisierungen.
