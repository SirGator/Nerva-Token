# Deutsche Assistentenaufgaben für NERVA Token

Dieses Protokoll legt die erste praktische Prüfung vor der Erzeugung
von Antworten fest. Das langfristige Ziel ist die Nutzbarkeit eines
großen Sprachmodells. Ein hoher Wert in dieser kleinen Sammlung reicht
für diesen Nachweis nicht aus.

## Datentrennung

Die [66 selbst formulierten Eingaben](tools/assistant_cases.py) sind
öffentlich. Sie und die zugehörigen Lösungen und Referenzantworten
bleiben von Trainingsdaten, Tokenizertraining und der Auswahl der
Parameter getrennt. Das gilt auch für das jeweilige Modell als
Antwortgeber. Weitere Entwicklung nutzt eigene Übungs- und
Validierungsaufgaben. Nach Sichtung der Ergebnisse sind Folgeläufe
auf dieser Sammlung Regressionstests. Für weitergehende
Generalisierungsaussagen sind neue Aufgaben nötig.

Die Prüfsumme über Texte, Lösungen, Beispieldaten, Gruppen und
Prüfarten ist `02e7c760ea0ef2cb1b3010484efdc68ffbe1ce584563ed8266b2594dade6455a`.
Die Auswahl der Aufgaben ist klein und bewusst gemischt. Eine
Überschneidung mit Vorwissen großer vortrainierter Modelle lässt
sich nicht ausschließen.

## Ausführung

Jede Aufgabe beginnt mit einem frischen Zustand. Ein Modell sieht
jeweils nur die unveränderte Frage in seinem Eingabeformat und
generiert ohne Werkzeug, Nachschlagen, vorgegebene Auswahl, externes
Sprachmodell, erneuten Versuch oder nachträgliche Korrektur. Es
läuft gierig bis zum Modellende oder zur Grenze von 96 eigenen Tokens
bei Prüfaufgaben und 256 bei freien Antworten. Die Grenzen sind eine
Abbruchbedingung. Verschiedene Tokenizer können sehr unterschiedliche
Textmengen pro Token darstellen.

* Ausgangspunkt ist die erste vorab festgelegte Initialisierung 16443
  der [bestätigten Zelleinstellung](direct-local-cell.md) mit 135
  Ein- und 135 Ausgängen. Der Prosatext erhält die Frage als direktes
  Präfix. Dieser Stand hat keinen Dialogtrenner und kein Endesymbol.
* Neu trainierte direkte Graphen dürfen ihre während des Trainings
  festgelegten Grenzsymbole für Frage, Antwort und Ende verwenden.
  Pro Token bleiben die Rezeptoren und Ausgabeneuronen fest zugeordnet.
  Keine zusätzliche trainierbare Projektion. Neu gelernte Parameter
  bleiben bei der Auswertung eingefroren.
* Als lokal messbare Referenz zum [H96-Ziel](h96-reference.md) dient
  [Qwen3.8-27B in Q4_K_M](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/tree/04022f64f79dd60cc01a1916a0021683f6bf5a06).
  Wir verwenden das mitgelieferte Chatformat mit einer Nutzernachricht,
  ohne zusätzlichen Systemtext und mit ausgeschalteter Denkphase.
  Dies misst die quantisierte Fassung unter dieser Einstellung.
  Ein Vergleich mit dem ursprünglichen Modell sowie mit Claude
  bleibt gesondert vorzunehmen.

## Bewertung

Der [Auswerter](tools/assistant_eval.py) zählt eine richtige Antwort
als einen Punkt. Die sechs gleich großen Gruppen prüfen Textanweisungen,
JSON, Kontext, Logik und Rechnen, das Lesen von Python und das Schreiben
von Python-Ausdrücken. Zusätzlich zählen wir die fünf Kontextpaare,
bei denen beide Antworten stimmen müssen. Die letzten zwei
Kontextfragen enthalten jeweils 20 irrelevante Einträge. Wer eine
Eingabe nicht kodieren kann oder ungültigen Text erzeugt, erhält für
sie null Punkte. Alle 60 Aufgaben bleiben im Nenner. Eine beim
Tokenlimit abgeschnittene Antwort wird so beurteilt, wie sie ankommt.

* Text erfordert die genaue Zeichenfolge, nur äußerer Leerraum entfällt.
* JSON erlaubt andere Leerzeichen und Schlüsselreihenfolgen und prüft
  rekursiv die Typen. Zusätzliche oder doppelte Schlüssel scheitern.
* Bei Code prüfen wir alle vorab festgelegten Beispiele mit einem
  begrenzten Interpreter für Ausdrücke über einer Variablen. Wir führen
  keine Modellantwort als Programm aus. Die Grammatik in
  `assistant_eval.py` begrenzt das Ergebnis. Weitere korrekte Python-
  Formulierungen außerhalb dieser Teilmenge können Punkte verlieren.
* Die sechs längeren Antworten werden vollständig getrennt gezeigt.
  Bei der Sichtung zählen Erfüllung der Bitte, sachliche Korrektheit
  und praktische Brauchbarkeit. Sie fließen in keine Punktzahl ein.

Wir berichten die Werte je Gruppe sowie Eingabeabdeckung, Abbrüche,
Ressourcenverbrauch und Laufumgebung. Die Trainingsdaten, Größe und
Laufzeitumgebungen der Modelle unterscheiden sich. Der Vergleich
erfasst den praktischen Abstand der getesteten Systeme. Er isoliert
weder einen Architekturvorteil noch die Dateneffizienz.
