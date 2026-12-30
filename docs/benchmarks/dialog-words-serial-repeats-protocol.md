# Welche Wiederholungen helfen bei der mittleren Stelle?

[Beim ersten Versuch](dialog-words-serial.md) kam im gemischten Plan bei
allen 71 falschen Mitten das letzte Eingabezeichen zum Zug. Die richtige
Mitte war gegenüber der anderen möglichen Mitte vollständig
unterscheidbar. Wir verändern jetzt gezielt, ob ein früheres Zeichen
die richtige Antwort an zweiter Stelle vorhersagen kann.

## Vergleich vor dem neuen Training

Die sechs Startwerte, das Alphabet, der direkte Graph, die Optimierung
und die Prüfung bleiben wie bei `mixed`. Von den 900 Gruppen mit
Dreierfolgen ersetzen wir 300 an denselben Stellen des Zeitplans.
Dafür nutzen wir die 30 geordneten Paare von verschiedenen Zeichen
`A, B`. Jede einzelne Position enthält jedes Zeichen gleich häufig.
Pro Netz bleiben 36.000 Aufgaben, 216.000 Übergänge und 126.000 Ziele.
Die 60 Prüftripel aus drei verschiedenen Zeichen bleiben in allen
Plänen samt jeder Umstellung ausgeschlossen.

| Plan | Zusätzliche Dreier | Zahl der Übungen je zusätzlichem Wort | Vorhersage der Mitte bei diesen Übungen |
| --- | --- | ---: | --- |
| `front` | AAB | 240 | Erstes Zeichen wiederholt sich |
| `outer` | ABA | 240 | Beide äußeren Zeichen stimmen überein, Mitte weicht ab |
| `back` | ABB | 240 | Letztes Zeichen trifft auch die Mitte |
| `balanced` | alle drei | 80 | Jede Art der Wiederholung gleich häufig |

Bei den drei Einzelplänen behalten die beiden Zeichen und ihre Reihenfolge
in jedem ersetzten Beispiel dieselbe Identität. Der gemischte Zusatzplan
hat mehr verschiedene Beispiele. Die Paare und Einzelzeichen des ursprünglichen
Plans bleiben vollständig erhalten. Die Antworten entstehen wie zuvor durch
freie Rückkopplung, ohne erneute Eingabe eines Teilwortes durch das Prüfprogramm.

## Entscheidung

Wir erwarten, dass die Mitte bei unterschiedlichen äußeren Zeichen besser
erhalten bleibt, wenn sie bei gleichen äußeren Zeichen eigenständig gelernt
werden musste. Primär vergleichen wir `outer` mit `back` in den 60
Sechsergruppen. Ein erster Hinweis verlangt mindestens sechs zusätzliche
vollständig richtige Gruppen und einen Vorteil bei mindestens vier der
sechs Starts. Das ist eine gerichtete Vermutung.

Für die Übernahme eines beliebigen Plans zur unabhängigen Bestätigung
gelten alle drei [ursprünglichen Kriterien](dialog-words-serial-protocol.md).
Zusätzlich dürfen höchstens 35 der 360 neuen Antworten an zweiter Stelle
das letzte Zeichen wiederholen. Die Aufschlüsselung nach den drei
Wiederholungsarten ist eine Diagnose. Geübte Wiederholungen und die
Übertragung auf ungeübte Wörter werden getrennt ausgewiesen.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_repeats.py repeats.json.gz \
  --binary target/release/examples/neural_dialog --train repeats --jobs 2
~~~

[Ausführung](tools/dialog_word_serial_repeats.py) · [Prüfung der Übungspläne](tools/test_dialog_word_serial_repeats.py)
