# Können kurze Kopieraufgaben beim Lesen ganzer Absätze helfen?

Der [direkte Graph](german-years.md) soll nach dem vollständigen Absatz
und der unveränderten Frage eine passende vierstellige Jahreszahl
erzeugen und selbst stoppen. Frühere Läufe auf ganzen Absätzen lösten
mit SGD für den Zellversatz keine der 104 Entwicklungsfragen, mit
AdamW eine. Das kurze [Kopierexperiment](dialog-year-copy.md) zeigt
eine starke Abhängigkeit von der Entfernung. Wir prüfen den Transfer
unter identischer Gesamtzahl von Präsentationen jeder Trainingszeile.

## Daten und Pläne

Nur die 421 [Trainingsfragen](german-years-protocol.md) aus
[GermanQuAD](https://huggingface.co/datasets/deepset/germanquad)
von [Möller, Risch und Pietsch](https://arxiv.org/abs/2104.12741),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
gehen in das Training ein. Dazu kommen die 3.520 einfachen
Kopieraufgaben der gemischten Variante. Die 220 dort reservierten
Zahlen können jetzt als Jahreszahl in echten Texten erscheinen.
Sie sind in diesem Versuch kein unabhängiger Zahlentest mehr.

| Stufe | Zeilen | Nutzung je Zeile |
|---|---:|---:|
| A, vier kurze Kopierformen je Jahr |3520|16|
| B, Originalfrage mit einzelnem Jahr in einem Satz |421|16|
| C, Originalfrage mit einem gekürzten Textausschnitt |421|16|
| D, Originalfrage und ganzer Absatz |421|8|

B und C dienen ausschließlich als Trainingshilfen. B zeigt „Das Jahr
war …“. C enthält bis zu 64 Zeichen links und rechts der annotierten
Fundstelle, jeweils abgeschnitten vor der nächsten Jahresangabe.
Eine doppelt gestellte Frage führt in B zweimal zum selben Paar mit
derselben Antwort. Beide Kopien bleiben im Training. Damit ergeben
sich 4.783 Zeilen und 4.782 verschiedene Eingaben. Kein vollständiger
Entwicklungs- oder Testprompt kommt darunter vor.

* `mixed` mischt in allen 16 Epochen A, B, C und abwechselnd die
  ersten 210 oder die restlichen 211 Beispiele aus D.
* `staged` sieht acht Epochen A, vier Epochen A mit je zweimal B
  und C, vier Epochen A mit je zweimal B, C und D.

Das Training lernt die Tokenzerlegung vor dem ersten Update aus
derselben Datei. Tokenports, Initialisierung 16462, drei interne
Schritte, AdamW für den Zellversatz und die dreiphasige Entwicklung
bleiben gleich. Beide Pläne haben 73.160 Präsentationen, 365.800
Zielübergänge und 4.576 Updates. Die Zahl ungepolsterter Übergänge
und die Endstruktur werden mitgemessen. Die Wiederholungen im
Batch, die Zusammensetzung nach Länge und der Zeitpunkt der
Strukturänderungen relativ zu den Aufgaben können sich ändern.

## Entscheidung vor dem Lauf

Primär zählen auf der unveränderten Entwicklungsmenge genau passende
und selbst beendete Antworten nach Epoche 16. Ein Hinweis auf
Transfer durch die Stufung erfordert mindestens sechs zusätzliche
Treffer gegenüber `mixed` und in mindestens einem Absatz mit
unterschiedlichen Zielen zwei verschiedene richtige Antworten.
Zusätzlich berichten wir Format, Fundstellen, die elf Fragen mit
nur einem möglichen Jahr und die fünf Einzelentscheidungen bei
richtigem Antwortpräfix. Die erste Jahreszahl des Absatzes träfe
47-mal. Ein Vorsprung gegenüber dem bisherigen Graphen allein
kann auch auf mehr Training, andere Zerlegung oder Initialisierung
zurückgehen. Für eine belastbare Aussage wären weitere
Initialisierungen und eine getrennte Endprüfung erforderlich.

~~~sh
py="$GERMANQUAD/.venv/bin/python"
tools=docs/benchmarks/tools
for order in mixed staged
do
  dir="/tmp/lessons-$order"
  "$py" -B "$tools/german_year_lessons.py" "$dir.json" \
    --train "$dir" --data "$GERMANQUAD" --order "$order"
  "$py" -B "$tools/german_years.py" "$dir-dev.json.gz" direct \
    "lessons-$order-dev" "$dir"/16*.nvt "$GERMANQUAD" "$dir-dev.json" dev --device 0
  "$py" -B "$tools/german_year_teacher.py" "$dir-teacher.json" \
    --data "$GERMANQUAD" --checkpoint "$dir"/16*.nvt --device 0 --signals
done
~~~
