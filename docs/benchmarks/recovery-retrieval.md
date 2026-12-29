# Welche Antworten kommen ohne Zieltraining zurück?

[Entwicklungslauf](recovery-acquisition.md) 18001, beide Welten, nur
Validierung. Von 896 direkten Regelfragen auf neuen Namen gelingen vor
B 865, danach 529. 508 bleiben richtig, **357 gehen verloren**, 21
gelingen erstmals und zehn bleiben falsch. Die 41 zuvor vollständigen
Gruppen gehen alle verloren.

Der Graph bleibt bei jeder Auswertung eingefroren. Jede Hilfe beginnt mit
einer eigenen Kopie. Die Tabelle zählt die anfangs richtigen und später
verlorenen Antworten, die sich zurückholen lassen. Der Schaden bezieht sich
auf alle 529 an B richtigen A-Fragen, einschließlich der 21 neuen Erfolge.
Das letzte Feld kontrolliert den Transfer der zweiten Aufgabe.

| Eingriff ab AB | Zurück von 357 | Ausfall von 529 | A richtig von 896 | A Gruppen von 56 | B Gruppen von 56 |
|---|---:|---:|---:|---:|---:|
| Unverändert oder Scheineingriff | 0 | 0 | 529 | 0 | 43 |
| Voraussetzungen vorher noch einmal einspielen | 55 | 87 | 504 | 0 | 0 |
| Gleiche Namen mit anderen Kategorien | 52 | 214 | 374 | 0 | 0 |
| Gleich viele Trennzeichen | 3 | 183 | 350 | 0 | 18 |
| Ein Takt Pause vor der Frage | 57 | 115 | 475 | 0 | 2 |
| Aktivität zurücksetzen | 102 | 190 | 448 | 0 | 0 |
| Synapsenspuren löschen | 0 | 1 | 528 | 0 | 43 |
| Lesen sperren oder Schreiben abschalten | 3 | 1 | 531 | 0 | 42 |
| Gewichte aus A | 238 | 175 | 596 | 0 | 0 |
| Gedächtniswerte aus A | 40 | 61 | 512 | 0 | 6 |
| Biaswerte aus A | 81 | 30 | 586 | 0 | 0 |
| Drei Koeffizienten des Update-Gates aus A | 58 | 8 | 580 | 0 | 45 |
| Alle drei Zellparametergruppen aus A | 146 | 61 | 621 | 0 | 0 |
| Alle Parameter aus A einschließlich Gewichten | 357 | 21 | 865 | 41 | 0 |

Nur die vollständige Rückübertragung liefert hier wieder ganze Gruppen
für A. Der alte Graph enthält zusätzliche Information. Unter den geprüften
Bedingungen reicht keine der Hilfen ohne diese Information zum Nachweis
erhaltenen Transfers. Beim Austausch des Gates kehren 58 Einzelfälle
zurück. Auch eine Verschiebung der Antwortpräferenz könnte das bewirken.

Bei verschiedenen Hinweisen fordert die Rekonstruktionsprüfung zusätzlich
die entgegengesetzte Antwort nach Wechsel des Verweises. Von 181 zuvor
direkt verlorenen Fällen dieser Art gelingen drei indirekt einschließlich
Wechsel. Entfernen des Verweises, Ersetzen durch einen irrelevanten Namen
oder Einspielen beider widersprüchlicher Verweise ergibt jeweils null.
Wo beide Zielwerte nun dieselbe Eingabe haben, kann eine deterministische
Antwort den Wechsel prinzipiell nicht erfüllen.

## Funktionskontrollen und Reproduktion

Ein zweiter Durchgang ohne Lernupdates führt alle 49.152 B-Beispiele mit
Prompt, zwei Leertakten und erstem Zielzeichen bis zur zweiten Entscheidung
durch, insgesamt 712.704 Takte. Nach Neustart der Sitzung liefert A alle
vorherigen Antworten erneut. Ein Austausch gegen eigene Werte, das
unveränderte Einlesen der Fragen in zwei Teilen und die Rücknahme der
Intervention stimmen auf A und B mit der jeweiligen nativen Referenz
überein. Das gilt auch für die vollständige Transplantation relativ zum
jeweils anderen Ausgangsgraphen in beiden Richtungen.

[Archiv](recovery/retrieval-development.json.gz) · [Auswertung](tools/recovery_review.py)
· [CPU-Instrument](../neural-dialog.md#abruf-an-eingefrorenen-graphen-prüfen)

~~~sh
tools=docs/benchmarks/tools
p=docs/benchmarks/recovery/retrieval-development.json.gz
python3 -B "$tools/recovery_review.py" "$p"
python3 -B "$tools/recovery_review.py" "$p" --task B-new-rule
python3 -B "$tools/recovery_review.py" "$p" --all > alle-eingriffe.jsonl
~~~

Zur Neuerzeugung nach der [ersten Lernfolge](recovery-acquisition.md)
die Kontrollgraphen am gleichen Ausgangsstand ergänzen. Das Instrument
zum Einlesen der Graphen verwendet [Token f1eb83e][instrument].

~~~sh
python3 -B "$tools/recovery_study.py" "$root/history" --fixed-ports --seeds 18001 \
  --arms onlyB prior priorB --output condition.json.gz
python3 -B "$tools/recovery_diagnostics.py" "$root/history" --seeds 18001
~~~

[instrument]: https://github.com/SirGator/Nerva-Token/tree/f1eb83e7ab11d5d199c23de4d46db008e28be27e
