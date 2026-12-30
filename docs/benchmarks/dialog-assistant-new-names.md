# Einen neuen Namen benutzen und ihn selbst schreiben

**Alle vier NERVA-Graphen erreichen ihre Treffer mit neuen Kunstwörtern
ausschließlich bei Fragen nach einer Zahl oder der Auskunft
`unbekannt`.** Kein Netz erzeugt einen der verlangten Namen vollständig.
Für die ursprüngliche Auswertung bleiben nur freie, abgeschlossene
und korrekte Antworten gültig.

Die 16 erfundenen Namen wie `Zaluko` haben keine vorher erklärte
Bedeutung. Auch ihre Bedeutung wird nicht abgefragt. Je 96 Fragen
verlangen das erste oder zweite Wort, den früheren oder jetzigen Namen
und die für eine Person angegebene Zahl. Der letzte Bereich enthält
48 Fälle mit Angabe und 48 ohne Angabe.

| Graph | Wort /96 | Name /96 | Zahl /48 | `unbekannt` /48 | Gesamt /288 | Alle vier /72 |
|---|---:|---:|---:|---:|---:|---:|
| all | 0 | 0 | 11 | 29 | 40 | 0 |
| fixed | 0 | 0 | 14 | 35 | 49 | 0 |
| oja | 0 | 0 | 13 | 35 | 48 | 0 |
| structure | 0 | 0 | 19 | 29 | 48 | 0 |
| Qwen3.8-27B Q4_K_M | 24 | 24 | 48 | 48 | 144 | 36 |

Eine konstante Antwort `unbekannt` erreicht in der Zahlaufgabe
48 von 96. In keiner der vier NERVA-Bedingungen löst der Graph
eine vollständige Vierergruppe dieser Aufgabe. Die gefundenen
Einzeltreffer lassen daher keine belastbare Aussage über flexible
Rollenbindung an unbekannte Wörter zu.

## Fehlen die benötigten Ausgabeneuronen?

Die 16 Wörter fehlen als Ganzes in der geprüften Trainingsdatei mit
12.544 Fragen. Die [festen Tokenzuordnungen](dialog-assistant/ports.json.gz)
ergeben vier bis sechs Teile pro Wort. In 15 Fällen war jeder Teil
in seiner gewöhnlichen Zerlegung bereits ein positives Ausgabeziel.
Bei `Difeno` gilt das für den ersten Teil `Di` nicht. Es gibt aber
auch für dieses Wort eine Zerlegung mit fünf bereits geübten Teilen.
Diese rechnerische Möglichkeit ist keine vom Modell erzeugte Antwort.

Bei `Zaluko` liefert die Eingabe `Z`, `al`, `u`, `k` und `o`.
Diese Teile stehen pro Epoche 4-, 9-, 25-, 306- und 43-mal als
Ziel im Korpus. Ein einzelner bekannter Gegenstand der Wortwahl
belegt dagegen üblicherweise einen Port. Das [Training für
zweiteilige Namen](dialog-assistant-name-learning-protocol.md)
untersucht die erste Zwischenstufe.

## Was die strenge Wertung übersieht

In einer nachträglichen Diagnose suchen wir jeweils die genaue
Zeichenfolge des Zielnamens irgendwo in der Antwort. Auch eine
irrtümliche Wiederholung der Frage könnte dafür ausreichen.
Das ist deshalb kein zusätzliches Erfolgskriterium.

* `all` antwortet in der Wortwahl 41-mal und bei Änderungen
  74-mal mit einem der vertrauten Namen oder Gegenstände.
  Kein untersuchter NERVA-Graph erwähnt den verlangten neuen Namen
  auch nur als Teil einer längeren Antwort.
* Die [Qwen-Referenz](assistant-reference.md) enthält den verlangten
  Namen in 96 Wortantworten und 94 Änderungsantworten. 84 und 34
  Antworten enden regulär und enthalten von den 16 Kunstwörtern
  ausschließlich den gesuchten Namen. Elf und 61 Antworten erreichen
  die Grenze von 32 Ausgabetokens des eigenen Tokenizers. Mehrere
  erwähnte Namen oder zusätzliche Behauptungen erlauben keine
  Gleichsetzung von Erwähnung und richtiger Auswahl.

Die [288 lokalen Referenzantworten](dialog-assistant/qwen-new.json.gz)
benötigten 2.506,81 Sekunden, 21.749,11 CPU-Sekunden und maximal
29.639.212 KiB RSS. Für NERVA verwenden wir die bereits
[gemessenen Ausgaben](dialog-assistant-joint.md). Die neue
Auswertung erfordert kein weiteres Training.

~~~sh
python3 -B docs/benchmarks/tools/dialog_assistant_new_names.py \
    docs/benchmarks/dialog-assistant
~~~
