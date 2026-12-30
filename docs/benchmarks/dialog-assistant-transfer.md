# 1.888 deutsche Fragen an NERVA und die lokale Qwen-Referenz

NERVA löst mit dem dreiphasig trainierten Graphen `all` **eine von
192 Gruppen in allen acht Varianten**. Die lokale Qwen3.8-27B-Referenz
in Q4_K_M löst **64 von 192**. Sobald eine Frage anders formuliert
wird, gehen bei NERVA viele der zuvor richtigen Antworten verloren.
Auch bei kurzen Textstellen bleibt der Abstand groß.

Beide Modelle erzeugen die Antworten frei. Sie sehen nur die Frage.
Pro Antwort sind höchstens 32 Tokens des jeweiligen Modells möglich.
Die Aufgaben, die Gruppierung, die Auswertung und die Zielwerte
wurden [vor der Messung festgelegt](dialog-assistant-transfer-protocol.md).
Der Versuch ist eine begrenzte Entwicklungsprüfung zur deutschen
Sprache. Er deckt keine allgemeinen Assistenzaufgaben über längere
Gespräche ab.

## Strenge Auswertung

| Netz | Neue Paarung / 768 | Neu formuliert / 768 | Beide Fassungen / 768 | Alle acht / 192 | Neue Namen / 288 | Davon vollständig / 72 | Lesen / 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed` | 365 | 140 | 90 | 0 | 49 | 0 | 0 |
| `oja` | 427 | 143 | 94 | 0 | 48 | 0 | 0 |
| `structure` | 365 | 131 | 101 | 1 | 48 | 0 | 0 |
| `all` | 374 | 141 | 94 | 1 | 40 | 0 | 0 |
| Qwen Q4_K_M | 353 | 624 | 314 | 64 | 144 | 36 | 33 |

Mit neuen Namen erzielt NERVA sämtliche Punkte bei der Frage, ob
eine Zahl belegt ist. Für das [Schreiben des neuen Namens selbst](dialog-assistant-new-names.md)
gelingt allen vier NERVA-Graphen keine der 192 Antworten. Auch
die Referenz hat damit Schwierigkeiten. Sie löst 48 der 192.

Die erste Spalte allein würde die Reihenfolge der Modelle irreführend
darstellen. Beispielsweise beantwortet Qwen alle 96 Zahlenvergleiche
in geübten Satzformen inhaltlich richtig und verliert diese Punkte
durch den Großbuchstaben am Anfang. Wenn wir nachträglich beiden
Systemen [dieselbe begrenzte Formattoleranz](dialog-assistant-format.md)
gewähren, steigt die Referenz bei den Paarungen von 353 auf 556 und
bei den vollständigen Achtergruppen von 64 auf 102. `all` bleibt bei
374 und einer vollständigen Gruppe. Diese Zusatzwertung verändert
die vorab festgelegte Entscheidung nicht.

## Welche Fähigkeiten bleiben nach einer Umformulierung erhalten?

Jede Achtergruppe verlangt vier inhaltliche Varianten eines Problems
in zwei Formulierungen. Die beiden Spalten mit 96 Fragen verlangen
beide Formulierungen *derselben* Variante. Die letzte Hürde verlangt
dies für alle vier Varianten zugleich.

| Gebiet | `all` beide / 96 | Qwen beide / 96 | `all` alle acht / 24 | Qwen alle acht / 24 |
|---|---:|---:|---:|---:|
| Wortauswahl | 4 | 32 | 0 | 6 |
| Korrektur eines Namens | 0 | 24 | 0 | 6 |
| Beleg einer Nummer | 37 | 94 | 0 | 23 |
| Zahlenvergleich | 29 | 0 | 0 | 0 |
| Python lesen | 24 | 96 | 1 | 24 |
| JSON erzeugen | 0 | 12 | 0 | 0 |
| Python-Ausdruck | 0 | 22 | 0 | 2 |
| Zusammengesetzter Name | 0 | 34 | 0 | 3 |

Bei 63 der 768 Fragen bestehen beide Modelle beide Formulierungen.
Bei 31 gelingt dies nur `all`, bei 251 nur Qwen und bei 423 keinem
der beiden. Den gemeinsamen Maßstab von 96 vollständigen Gruppen,
mindestens sechs je Gebiet, 24 vollständigen Gruppen mit neuen
Namen und acht Textstellen verfehlen beide.

## Antworten auf kurze deutsche Textstellen

Die 64 Entwicklungsfragen stammen aus dem Trainingsanteil von
[GermanQuAD](https://huggingface.co/datasets/deepset/germanquad/tree/16aa458eef26a021a3ad072f0acce63b129d355a)
von [Möller, Risch und Pietsch](https://arxiv.org/abs/2104.12741)
unter CC BY 4.0. Der [Zuschnitt und die Auswahl](tools/dialog_assistant_reading.py)
trennen Artikel, Sätze, Fragen und Zieltexte von den 256 für das
NERVA-Training verwendeten Übungen. Die Testdatei bleibt reserviert.

| Netz | Exakt / 64 | Irgendeine nichtleere Textstelle mit Stopp / 64 | Längenlimit | Ungültig |
|---|---:|---:|---:|---:|
| `fixed` | 0 | 0 | 64 | 0 |
| `oja` | 0 | 3 | 45 | 1 |
| `structure` | 0 | 0 | 56 | 6 |
| `all` | 0 | 1 | 55 | 0 |
| Qwen Q4_K_M | 33 | 56 | 1 | 0 |

Schon das Erzeugen einer endlichen, zum Satz passenden Zeichenfolge
gelingt NERVA hier selten. Die Referenz nennt in 23 weiteren Fällen
eine andere zusammenhängende Textstelle als die verlangte. Für eine
Fehleranalyse sind das Finden einer passenden Stelle, das Schreiben
und der Abschluss der Antwort getrennt zu untersuchen.

## Ressourcen und Nachprüfung

Die [festgelegte Referenz](assistant-reference.md) läuft lokal mit
zehn CPU-Threads und zwei parallelen Anfragen. Jeder Teilversuch
startet den Server neu. Die folgenden Werte schließen seinen Start
ein. Die [NERVA-Kosten](dialog-assistant-joint.md#ressourcen)
enthalten die vier Messpunkte pro Netz. Unterschiedliche
Tokenisierung, Vorbildung, Beschleunigung und konkurrierende Arbeit
erlauben keine Aussage über Kosten bei gleicher Qualität.

| Referenzlauf und Antworten | Laufzeit s | CPU s | Maximaler Prozessspeicher KiB |
|---|---:|---:|---:|
| [Neue Paarungen](dialog-assistant/qwen-pair.json.gz) | 4.392,16 | 40.966,82 | 29.618.776 |
| [Neuer Wortlaut](dialog-assistant/qwen-phrase.json.gz) | 3.194,78 | 30.664,03 | 29.582.776 |
| [Neue Namen](dialog-assistant/qwen-new.json.gz) | 2.506,81 | 21.749,11 | 29.639.212 |
| [Textstellen](dialog-assistant/qwen-read.json.gz) | 1.162,03 | 8.557,10 | 29.511.640 |

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_assistant_joint.py" "$d/dialog-assistant" \
    --data "$GERMANQUAD" --reference "$d/dialog-assistant"
python3 -B "$d/tools/dialog_assistant_format.py" "$d/dialog-assistant" \
    --data "$GERMANQUAD" --arms all fixed oja structure
~~~

Die Prüfungen verwenden den Originaldatensatz lokal mit `duckdb`.
Sie kontrollieren die Fragenfolge und die Referenzkonfiguration und
berechnen die Wertungen aus den archivierten Antworten. Die
Modellgewichte werden dafür nicht benötigt.
