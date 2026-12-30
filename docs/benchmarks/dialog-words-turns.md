# Zweite Frage nach einer frei erzeugten Antwort

**In einem der drei Netze mit langsamem Zellzustand gelingen alle
3.456 Dialoge mit zwei aufeinanderfolgenden Fragen.** Über drei Starts
beherrschen 19 von 36 neuen Namen alle Vergleiche sowohl zu Beginn als
auch nach jeder der 24 Vorgeschichten. Die drei Einzelwerte sind
0, 7 und 12. Das ist ein Pilot mit 24 Konfigurationen und hoher
Streuung. Eine Fortsetzung über viele Runden ist noch ungeprüft.

## Was wird gelernt?

Ein Vergleich fragt nach Gleichheit, beispielsweise `AB?AB` oder
`AB?BA`. Die Antwort muss `1.` oder `2.` lauten. Die Vorgängeraufgabe
endete bei den [eingefrorenen Netzen](dialog-words-intervening.md)
stets mit zwei weiteren Punkten als zweiter Antwort.
Hier trainiert dieselbe neuronale Laufzeit ganze Paare von Fragen.
Die letzte Antwort wird zur Eingabe, der Übergang zur nächsten Frage
erhält Gewicht null. Der Zustand läuft durch beide Runden.
Die korrekten Antwortzeichen werden beim Training vorgegeben. Bei
der Prüfung erzeugt das Netz alle vier Zeichen selbst.

Im früheren Übungsplan folgte auf eine gleiche Schreibweise jeweils
eine ungleiche. Das hätte beim Verbinden der Zeilen die zweite Antwort
verraten. Jetzt enthält **jeder** Schritt zwölf Zweiergruppen mit allen
vier Antwortkombinationen je dreimal. Die Reihenfolge ist bei
getrenntem und verbundenem Training identisch. Jede Frage bleibt im
ursprünglichen Schritt. Die Reihenfolge innerhalb des Schritts ändert
sich. Von 88.128 Übungspaaren über die drei Startwerte verwenden zwei
denselben Ausgangsnamen in beiden Runden. Sie bleiben im Versuch.

## Wie wird geprüft?

Die erste Frage verwendet jeden der zwölf neuen Namen mit identischer
oder umgekehrter Schreibweise. Nach jeder dieser 24 Vorgeschichten
folgen einzeln alle 144 Vergleiche zwischen neuen Namen. Die erste
Antwort wird gegen dieselbe Frage ab frischem Start kontrolliert.
Eine falsche erste Antwort führt zum Fortsetzen mit dem tatsächlichen
Fehler. Bei jeder der 3.456 Wiederholungen beginnt die erste Runde
frisch. Die Zahl der vollständigen Dialoge zählt beide Antworten.
Wer stets `2.` antwortet, löst schon 11 von 12 zweiten Fragen. Deshalb
zählt der strenge Wert alle zwölf Antworten zu einem Namen, einschließlich
der Gleichheit und der Umkehrung.

| Konfiguration | Takte je Token | Frisch /36 | Zweite Antwort /10.368 | Beide Antworten /10.368 | Name bei allen Vorgeschichten und frisch /36 |
|---|---:|---:|---:|---:|---:|
| Standard | 1 | 23 | 5.772 | 5.772 | 0 |
| Standard | 2 | 3 | 8.586 | 8.586 | 0 |
| Schwacher rekurrenter Koeffizient | 1 | 0 | 2.689 | 2.653 | 0 |
| Schwacher rekurrenter Koeffizient | 2 | 5 | 9.820 | 9.820 | 0 |
| Langsamer Zustand | 1 | **27** | **9.887** | 8.638 | **19** |
| Langsamer Zustand | 2 | 1 | 4.752 | 4.752 | 0 |
| Acht Rückwege | 1 | 5 | 8.524 | 8.187 | 0 |
| Acht Rückwege | 2 | 3 | 8.334 | 7.767 | 1 |
| Beide Mechanismen | 1 | 9 | 9.670 | 7.251 | 4 |
| Beide Mechanismen | 2 | 11 | 8.698 | 8.051 | 4 |
| Stark negativer Koeffizient | 1 | 1 | 7.499 | 3.800 | 0 |
| Stark negativer Koeffizient | 2 | 0 | 8.123 | 3.943 | 0 |

Die Tabelle zeigt das gemeinsame Training. Bei getrenntem Training
erzeugten 35 der 36 Graphen als zweite Antwort ausschließlich `..`.
Keiner beherrschte die zweite Runde für einen vollständigen Namen.
Beim langsam gekoppelten Zustand mit einem Takt bestehen frisch 11
Namen nach getrenntem und 27 nach verbundenem Training. Beim Standard
mit einem Takt sinkt diese Zahl von 33 auf 23. Im verbundenen
langsamen Modell stammen 3.001, 3.430 und 3.456 richtige zweite
Antworten aus den drei Starts. Im ersten davon gelingen nur sieben
von 288 zusammengehörigen Tests aus Gleichheit und Umkehrung,
im zweiten 262, im dritten 288.

## Reproduktion und Ressourcen

Drei Starts 16530–16532, je 18 Trainingsnamen und zwölf neue Namen
aus sechs bekannten Zeichen. Anfangskoeffizient −4, schwach −1 oder
stark −10. Der langsame Zustand verwendet 0,95, 0,05, −0,75, die
Rückwege ersetzen 88 Kernkontakte. Ein Takt pro Token und zwei stille
Takte vor der Entscheidung oder zwei Takte und ein stiller Takt.
Je Graph 54 Neuronen, 945 Synapsen, vier Epochen, 2.448 Updates und
117.504 Zielzeichen. 352.512 Übergänge bei getrennter Übung oder
381.888 beim Verbinden. 72 Graphen, 754,82 CPU-s Training, 13,40 CPU-s
für die Zwischenmessungen und 0,62 CPU-s zum Einfrieren.
Die Dialogprüfung benötigte weitere 43,85 CPU-s. Maximal 40.632 KiB RSS.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_turns.py dialog-words/turns.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_turns.py'
~~~

[Programm](tools/dialog_word_turns.py) · [Antworten und Aufwand](dialog-words/turns.json.gz)
· [Training und Inferenz ohne Unterbrechung](../neural-dialog.md#mehrere-dialogrunden-ohne-neustart)
