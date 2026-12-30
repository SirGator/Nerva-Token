# Wo wirkt die Regel nach 15 identischen Antworten?

**Vor dem letzten Buchstabenpaar bestimmen in 1.280 von 1.440
erfolgreichen Fällen die Eingabezellen allein, welcher Buchstabe
gewählt wird.** Unmittelbar nach dem Fragezeichen und vor dem
letzten stillen Takt ist das in keinem der 1.440 Fälle mehr so.
Diese Aussage gilt für die getesteten Gruppen und genau zwei
Vorgeschichten pro Fall.

## Löschen vor der letzten Frage

Wir verwenden die eingefrorenen Netze der [unabhängigen Prüfung](dialog-words-standing-rule-check.md).
Beim Löschen werden zuerst die 15 Antworten unter beiden Anweisungen
frei erzeugt. Die Messung stellt sicher, dass sie vor dem Eingriff
mit den unbeeinflussten Antworten übereinstimmen. Dann wird die
jeweilige Komponente vor dem ersten Zeichen der letzten Aufgabe
geleert. Die letzte Antwort einschließlich Punkt muss wieder in beiden
Durchgängen stimmen. Jede Spalte zählt Erfolge von 1.440.

| Training über vier Fragen | Intakt | Spuren gelöscht | Zellaktivität zurückgesetzt | Beides |
|---|---:|---:|---:|---:|
| Entwicklung | 1.440 | 1.440 | 54 | 0 |
| Feste Struktur ohne Oja | 1.437 | 1.437 | 13 | 0 |
| Entwicklung ohne Schreiben | 1.439 | 1.439 | 0 | 0 |

Die kurzfristigen Spuren sind zu diesem Zeitpunkt für diese Tests
entbehrlich. Der Versuch schließt einen Beitrag früher im Verlauf
nicht aus. Beim Zurücksetzen der Zellaktivität bleiben die Spuren
erhalten. Die 54 bzw. 13 erfolgreichen Paare zeigen, dass in einigen
Netzen der verbliebene Zustand zur Unterscheidung ausreicht.

## Zustandstausch im selben Netz

Die intakten Zwischenantworten stimmen für alle untersuchten Paare
mit den gemeinsamen Sollantworten überein. Für die Diagnose spielen
wir diese Reize einschließlich der 15 Antwortpausen erneut ein.
Die beiden unangetasteten Verläufe müssen exakt die frei erzeugten
Buchstaben ergeben. Bei jedem Eingriff werden Eingabezellen, innere
Zellen, Ausgabeneuronen und übriger Zustand einschließlich der
Synapsen unabhängig aus einem der beiden Durchgänge übernommen.
Wir prüfen alle 16 Kombinationen und beobachten die Wahl des
ersten Zeichens. Ein Gruppenbefund erfordert, dass **jede** Wahl
der Herkunft dieser Gruppe folgt, unabhängig von allen anderen.
„Gemischt“ bedeutet nur, dass keine Gruppe diese strenge Bedingung
erfüllt. Der [Satz über Gruppenübertragung](https://github.com/SirGator/NERVA_Math/blob/main/src/NERVA/Dynamics/BranchTransfer.lean)
beschreibt die Bedingungen des Tests.

| Hauptmodell, Zeitpunkt des Tauschs | Eingabe | Kern | Ausgabe | Übriger Zustand | Gemischt |
|---|---:|---:|---:|---:|---:|
| Vor dem ersten Buchstaben | 1.280 | 0 | 0 | 0 | 160 |
| Nach dem ersten Buchstaben | 438 | 0 | 0 | 0 | 1.002 |
| Nach beiden Buchstaben und Fragezeichen | 0 | 103 | 5 | 0 | 1.332 |

Vor dem letzten Paar ergibt der reine Tausch der Eingabezellen in
beiden Richtungen 1.291 Wechsel, elf mehr als beim strengen Test.
Bei fester Struktur folgen 1.255 von 1.437 Entscheidungen streng den
Eingabezellen, ohne Schreiben 1.385 von 1.439. Der Test lokalisiert
einen wirksamen Unterschied zwischen beiden Verläufen. Er zeigt
keine allgemeine Aufteilung von Speicher und Berechnung.

## Nachprüfung

60 Graphen, je 72 Paare, drei Zeitpunkte mit 16 Zustandskombinationen,
zusätzlich drei Löschversuche. Insgesamt 207.360 Einzelentscheidungen
beim Tausch, 115,61 CPU-s einschließlich Löschversuchen und maximal
39.532 KiB RSS je Prozess.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_rule_transfer.py dialog-words/rule-transfer.json.gz
~~~

[Programm](tools/dialog_word_rule_transfer.py) · [Messdaten](dialog-words/rule-transfer.json.gz)
