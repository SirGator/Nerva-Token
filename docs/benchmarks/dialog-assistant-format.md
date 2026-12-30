# Wie stark hängt der Vergleich vom verlangten Ausgabeformat ab?

Bei den 768 Fragen mit neuen Kombinationen in geübten Satzmustern
hat die strenge Einzelwertung eine irreführende Eigenschaft. Alle
96 Zahlenvergleiche der [lokalen Qwen-Referenz](assistant-reference.md)
sind sachlich richtig. Alle sind nach der ursprünglichen Regel falsch,
weil die Antworten `Ja` oder `Nein` anstelle von `ja` oder `nein`
lauten. Schon das ändert die Rangfolge der Einzelwerte.

## Ein unveränderter Test und eine zusätzliche Diagnose

Die [ursprüngliche Auswertung](dialog-assistant-transfer-protocol.md)
bleibt erhalten. In der nachträglichen Diagnose lassen wir für beide
Modelle dieselben zwei Abweichungen zu.

- Die Einzelwörter `ja`, `nein` und `unbekannt` dürfen in den entsprechenden
  Fragen auch groß beginnen oder ganz in Großbuchstaben stehen. Bei Namen
  und Programmcode bleibt die Großschreibung verbindlich.
- Um den **gesamten** Antworttext darf genau eine Hervorhebung, ein
  Inline-Codepaar oder ein Markdown-Codeblock stehen.

Weitere Erläuterungen, unpassende JSON-Strukturen und abgebrochene
Antworten bleiben Fehler. Auch „Das erste Wort ist **Berg**.“ erhält
für die Zielantwort „Berg“ weiterhin keinen Treffer. Diese Diagnose
ist keine umfassende semantische Bewertung. Bei der Auswahl der
Erleichterungen lagen uns bereits Antworten der ersten Serie vor.

| 96 Fragen je Bereich | NERVA `all` streng | NERVA mit Formattoleranz | Qwen streng | Qwen mit Formattoleranz |
| --- | ---: | ---: | ---: | ---: |
| Wort | 65 | 65 | 32 | 32 |
| Änderung | 48 | 48 | 24 | 24 |
| Beleg | 46 | 46 | 94 | 94 |
| Zahlenvergleich | 50 | 50 | 0 | 96 |
| Python lesen | 43 | 43 | 96 | 96 |
| JSON | 20 | 20 | 14 | 50 |
| Ausdruck | 94 | 94 | 39 | 86 |
| Zusammengesetzter Name | 8 | 8 | 54 | 78 |
| **Einzelfragen /768** | **374** | **374** | **353** | **556** |
| **Vollständige Vierergruppen /192** | **30** | **30** | **67** | **116** |

Die beiden Diagnosewerte schließen die strengen Treffer ein. Zu Qwen
kommen 96 Treffer durch die Schreibweise und weitere 107 durch Markdown.
NERVA erreicht bei gleicher Regel keinen zusätzlichen Treffer.
20 Ausgaben von NERVA und 68 von Qwen erreichen die Grenze von
32 modellspezifischen Tokens. Für NERVA waren die Satzmuster Teil der
Übungen. Auch die 374 gegenüber 353 strengen Treffern belegen daher
keine Gleichwertigkeit als Assistent. In der strengeren gemeinsamen
Wertung aus vier geänderten Anfragen führt die Referenz bereits
vor jeder Erleichterung.

## Nachprüfung

Die [CPU-Messung mit Qwen3.8-27B Q4_K_M](dialog-assistant/qwen-pair.json.gz)
verwendet 4.392,16 s einschließlich Laden, 40.966,82 CPU-Sekunden
und maximal 29.618.776 KiB Prozessspeicher. Die
[NERVA-Antworten](dialog-assistant/all-17034.json.gz) stammen aus dem
[gemeinsamen Dialogtraining](dialog-assistant-choice.md) auf der GPU.
Die Laufzeiten bei verschiedener Hardware und gleichzeitiger Nutzung
dienen der Dokumentation. Aus ihnen lässt sich kein Trainings- oder
Inferenzvorteil bei gleicher Leistung ableiten.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_assistant_format.py" "$d/dialog-assistant" \
  --arms all --panels pair --data "$GERMANQUAD"
~~~

[Bewertung](tools/dialog_assistant_format.py) · [Grenzfälle](tools/test_dialog_assistant_format.py)
