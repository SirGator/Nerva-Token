# Zwei Orte und zwei kontextabhängige Fortsetzungen

Bei keinem der vier Trainingsläufe konnte der direkte Graph **beide
Nachfragen für dieselbe Szene vollständig richtig beantworten**.
Die [einfachere Geschichte mit einem Tier](direct-stories.md)
überschätzt also, wie weit die Fähigkeit zur Kontextverarbeitung
schon reicht.

Für jede von 96 Szenen muss der Graph zwei verschiedene Fortsetzungen
erzeugen, je nachdem, ob die Nachfrage zuerst das Tor oder den Bach
nennt. Das erste Verb muss unmittelbar folgen, das zweite nach sechs
weiteren Übergängen. Jeder Durchgang beginnt mit einem frischen
Zustand. Während einer Geschichte läuft der Graph durchgehend weiter.
Im freien Teil bestimmt das jeweils aktivste aller 109 Ausgabeneuronen
die nächste Eingabe. Wir werten auch die Ortsangabe der zweiten
Nachfrage, Satzzeichen und das Endsymbol aus.

## Ergebnis mit unbekannten Tierpaaren und Satzrahmen

| Mini-Batch | Verbgewicht | NLL alle | NLL Verben | Erstes Verb /192 | Zweites Verb /192 | Vollständig /192 | Beide Nachfragen /96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemischt | 1 | 0,6420 | 2,6016 | 21 | 21 | 4 | 0 |
| Gemischt | 8 | 0,6397 | 2,5159 | 24 | 29 | 3 | 0 |
| Vier Beispiele mit gleichem Rahmen | 1 | 0,5313 | 2,5815 | 19 | 16 | 0 | 0 |
| Vier Beispiele mit gleichem Rahmen | 8 | 0,5484 | 2,5560 | 16 | 21 | 0 | 0 |

Die Verluste in Nats beruhen auf vorgegebenen bisherigen Tokens.
Die Treffer stammen aus der freien Ausgabe. Eine Gleichverteilung
nur über die zwölf passenden Tierverben ergäbe im Mittel 16 richtige
Einzelentscheidungen pro 192 Antworten und eine Verb-NLL von ln(12)
≈ 2,485. Das ist eine diagnostische Orientierung mit Kenntnis der
Wortart. Der Graph selbst muss über alle Wörter entscheiden.

Das nach Gesamtverlust beste Training beginnt 160 von 192 Antworten
mit „quakt“. Beim gemischten Training mit Verbgewicht 8 treffen dagegen
50 erste und 57 zweite Verben auf **bekannten Tierpaaren mit neuen
Satzrahmen**. Es entstehen dort zehn vollständig richtige Antworten
und weiterhin kein beidseitig gelöstes Paar. Die ersten Daten
unterscheiden unzureichende Speicherung, eine falsche Ortszuordnung
und eine unausgewogene Ausgabe noch nicht eindeutig.

Die [vorab gewählte Schwelle](direct-binding-protocol.md) von
mindestens 68 richtigen Paaren blieb unerreicht. Die Testpaare
blieben unbenutzt. Die [nächste Kontrolle](direct-binding-cross-protocol.md)
löst die Korrelation von Tiergruppen und Satzrahmen und variiert
die Reihenfolge sowie den Abstand zur Antwort.

## Reproduktion

Die vier Prozesse benötigten zusammen 938,36 s verstrichene Zeit
bei teilweise paralleler Ausführung. Das größte gemessene RSS betrug
27.772 KiB. Alle verwenden Start 14701 sowie je 190.464 Vorhersageziele.
Die Aussage gilt für diesen einzelnen Entwicklungsstart.

~~~bash
python3 -B docs/benchmarks/tools/direct_binding.py --jobs 2
python3 -B docs/benchmarks/tools/direct_binding.py --report docs/benchmarks/direct-binding
~~~

[Auswertungen und Ressourcen](direct-binding/results.tsv) ·
[Alle 2.304 freien Antworten](direct-binding/free.tsv) ·
[Versuchsaufbau](direct-binding-protocol.md)
