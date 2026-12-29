# Welche Zellparameter erklären den Leistungseinbruch?

Im [Kopierversuch mit positivem Start](dialog-year-slow.md) gelingt
nach einer kurzen Frage die Übernahme der Jahreszahl nur in 13 von
220 Fällen. Ersetzen wir im eingefrorenen Endmodell nur die gemeinsame
Retention durch den Messwert aus Epoche 45, steigt die Zahl auf **117**.
Bei zwei zusätzlichen Sätzen sinkt sie von 12 auf 10.

## Eingriff im Endmodell

Die drei globalen Koeffizienten stehen für Retention R,
Eingangsverstärkung G und Kopplung C. Eine Eins bedeutet den Wert
aus Epoche 45, eine Null den des Endstands aus Epoche 48. Die
Verbindungsgewichte, übrigen Zellparameter, Token-Ports und Eingaben
sind in allen acht Versuchen identisch. Jede Frage beginnt in Ruhe.
Der Beobachter gibt vor jeder Entscheidung die vorherigen richtigen
Zeichen vor. Die Spalten zählen Fälle mit allen vier richtigen
Ziffern und Stopp jeweils an erster Stelle. Bei deterministischer
Ausgabe ist diese Bedingung äquivalent zur vollständig korrekten
freien Folge. Einzeltreffer nach einem Fehler zählen nicht.

Diese explorative Diagnose entstand **nach** dem negativen Ergebnis.
Der Netzzustand aus Epoche 45 selbst wurde bei diesem Vergleich
nicht eingesetzt. Die drei Werte entstammen dem damaligen Protokoll.

| RGC | NLL Training | Alle fünf von 3.520 | Neu gewonnen | Verloren | Ende | Punkt | Satz | Frage | Neu | Lang |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|000|0,58509|1114|0|0|116|146|17|13|11|12|
|001|0,46870|1391|320|43|138|154|28|25|14|8|
|010|0,46562|1403|329|40|138|155|27|27|14|8|
|011|0,37204|1723|677|68|172|168|48|37|15|10|
|100|0,17268|2595|1548|67|186|186|118|117|37|10|
|101|0,10343|2944|1894|64|183|196|171|162|28|7|
|110|0,10154|2949|1899|64|182|196|172|159|28|8|
|111|0,09095|3017|1973|70|181|192|178|154|16|14|

Gewinne und Verluste beziehen sich auf die Trainingsfragen im
Vergleich zu `000`. Die letzten sechs Spalten zählen je 220 unbekannte
Zahlen. Der Originalzweig reproduziert alle 17.600 Zielpositionen der
CPU-Nachmessung im kompakten Archiv und alle 1.320 Entscheidungen
über vollständige Antworten der freien GPU-Auswertung. Der Verlust
misst den negativen natürlichen Logarithmus der Wahrscheinlichkeit
am Zieltoken, gemittelt über alle 17.600 Trainingspositionen.

Die beiden Änderungen G und C allein wirken ähnlich. Bei gleichen
Strömen zählt für den Beitrag zum Kandidaten ab Ruhestart
[ihr Produkt](https://github.com/SirGator/NERVA_Math/blob/fa3e172/docs/slow-drift.md).
Beide wirken zusammen mit R. Alle drei alten Werte maximieren hier
die Zahl vollständiger Trainingsantworten. Dieselbe Kombination
erreicht bei neuen Formulierungen nur 16 von 220, bei den langen
Aufgaben 14. Eine nachträgliche Auswahl aus diesen acht Zeilen wäre
keine unabhängige Bestätigung.

## Messdaten und Reproduktion

Das [Archiv](dialog-year-copy/interventions/epoch45.json.gz)
enthält je Frage deren Eingabelänge, fünf Gewinner-IDs und die Summe
der fünf Verluste. Vier CPU-Prozesse arbeiteten parallel. Insgesamt
148,00 Sekunden Wandzeit, je Eingriff 71,97 bis 74,83 Sekunden und
36.412 bis 43.984 KiB maximaler Prozess-RSS.

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-year-copy
a="$d/slow-positive-16461.json.gz"
python3 -B "$tools/dialog_year_intervention.py" "$a" "$d/final/positive.json.gz" \
  "$d/interventions/epoch45.json.gz"
~~~

## Prüfung des letzten Verlustfensters

Wir wiederholen die exakt gleiche Lernfolge des positiven Starts
mit `--inspect-tail 330` und prüfen auf identische Enddatei, identische
Lernkurve bis auf Zeitangaben und übereinstimmenden gewichteten
mittleren Verlust. Vorab festgelegt sind die fünf größten Änderungen
gemessen am größten Einzelbetrag der drei Parameteränderungen sowie
der direkte Vergleich vor und nach dem letzten Update. Der letzte
Schritt ist besonders interessant, da der Endstand selbst in keinen
Trainingsverlust mehr eingeht. Die gleiche Auswertung über alle acht
Kombinationen wird für den unmittelbar vorangehenden Stand wiederholt.
Die Untersuchung erklärt einzelne Modelländerungen und ist keine
Auswahl eines Modells für die endgültige Qualitätsmessung.

~~~sh
python3 -B "$tools/dialog_year_tail.py" "$a" /tmp/tail.json.gz --train /tmp/slow-tail
python3 -B "$tools/dialog_year_intervention.py" "$a" "$d/final/positive.json.gz" \
  /tmp/last.json.gz --tail /tmp/tail.json.gz --checkpoint /tmp/slow-tail/48*.nvt
~~~

Die [Messung einzelner Schritte](dialog-year-steps.md) enthält den
Vergleich vor und nach dem letzten Update und die vollständige Tabelle
der acht Eingriffe.
