# Wann wirkt der erste Buchstabe auf den zweiten zurück?

Bei den [gewöhnlichen Python-Aufträgen](dialog-lexicon-speed.md)
mit zwei Takten löst das Modell kein Umkehrpaar vollständig.
Der Fehler lässt sich schon an der **ersten** Stelle messen.
Nur bei 19 von 224 Paaren ändert der Tausch der Buchstaben die
relative Bevorzugung beider Buchstaben in die richtige Richtung.
Bei keinem dieser Paare reicht die Verschiebung, um beim ersten
Buchstaben für beide Schreibweisen den jeweils anderen zu schlagen.

Beim [direkt vor der Antwort genannten Namen](dialog-identifier-distance.md)
liegt die Richtung in 224 von 224 Fällen richtig. Die beiden
Versuchsreihen verwenden unterschiedlich formulierte Aufträge und
jeweils dafür trainierte Graphen. Diese Differenz isoliert daher
keinen einzelnen kausalen Faktor.

## Experiment am eingefrorenen Netz

Die Zeitunterschiede zwischen erregenden und hemmenden Signalen
in [Aufnahmen aus dem Hörkortex der Ratte](https://www.nature.com/articles/nature01796)
regen die Frage nach dem frühesten wirksamen Zeitpunkt eines Reizes an.
Hier untersuchen wir nur die Laufzeit im trainierten Graphen. Eine
positive oder negative Wirkung beweist keine bestimmte Verschaltung.

Aus den 256 Paaren gleicher Rechenaufgaben bleiben 224 mit je zwei
getrennten Buchstaben in beiden Schreibweisen. Bei den übrigen
32 ist eine der Schreibweisen ein einziges Token. Für jeden Auftrag
halten wir unmittelbar vor der ersten Ausgabe den kompletten Zustand
fest. Von dort laufen zwei Kopien mit jeweils einem der beiden
Buchstaben weiter. Beide Zweige erhalten einen Reiz der regulären
Dauer, danach Stille bis einschließlich Takt sechs. Jeder Takt
umfasst die kurzfristige synaptische Dynamik.

Wir vergleichen alle 514 Ausgangslogits pro Entscheidung. In
**1.792 von 1.792 Vergleichen ist die größte absolute Änderung
nach einem und nach zwei Takten null**. Bei Takt drei ändert sich
in jedem Vergleich mindestens ein Logit. Die Entscheidung für
den stärksten Ausgang ändert sich deutlich seltener.

| Graph | Takte je Token | Wechsel des Gewinners bei Takt drei /448 | Erster Buchstabe richtig /448 | Zweiter richtig nach korrektem ersten /448 | Beide richtig /448 |
|---|---:|---:|---:|---:|---:|
| Gewöhnlicher Auftrag | 2 | 21 | 203 | 231 | 34 |
| Name zuletzt | 2 | 106 | 403 | 392 | 354 |
| Name zuletzt mit Punkt | 2 | 19 | 381 | 331 | 264 |
| Gewöhnlicher Auftrag | 3 | 64 | 84 | 11 | 0 |

Die letzten drei Spalten verwenden den regulären Beobachtungszeitpunkt.
Die zweite Stelle wird in der vorletzten Spalte für alle 448 Fragen
mit korrekt eingespeistem ersten Buchstaben beobachtet. Beide richtig
verlangt zusätzlich, dass die erste tatsächliche Entscheidung richtig
war. Zu den vollständigen Ausdrücken gehören weitere Zeichen, Syntax,
Operation, Zahl und Ende.

[Die Ausbreitungsschranke in Lean](https://github.com/SirGator/NERVA_Math/blob/33154c4/Token/Memory/SignalDelay.lean)
erklärt die ersten zwei Takte unter den Voraussetzungen eines
synchronen lokalen Graphen mit getrennten Ports und ohne direkte
Eingabe-Ausgabe-Kante. Takt eins bringt den Reiz in die Eingabezelle,
Takt zwei in die nächste Zelle und frühestens Takt drei in den
Ausgang. Das Modell kann beide Stellen über den bereits vorhandenen
Zustand richtig erzeugen. Das erste ausgegebene Token wird bei zwei
Takten erst für spätere Entscheidungen wirksam.

## Kontext und Rückwirkung trennen

Die Texte A und B verlangen `ab` beziehungsweise `ba`. An jedem
Ausgangsvektor bilden wir die Differenz `d = Logit(a) − Logit(b)`.
Für die erste Stelle soll `(d_A−d_B)/2` positiv sein. Es müssen
außerdem der Betrag der gemeinsamen Bevorzugung `(d_A+d_B)/2`
und alle anderen Ausgänge überwunden werden.

| Graph | Richtung richtig /224 | Beide schlagen Gegenbuchstaben | Beide gewinnen insgesamt | Median der Verschiebung | Median der absoluten gemeinsamen Vorliebe |
|---|---:|---:|---:|---:|---:|
| Gewöhnlich, T2 | 19 | 0 | 0 | −0,133 | 0,787 |
| Name zuletzt, T2 | 224 | 187 | 179 | 4,047 | 1,376 |
| Zuletzt mit Punkt, T2 | 224 | 157 | 157 | 1,629 | 1,021 |
| Gewöhnlich, T3 | 96 | 0 | 0 | −0,00015 | 1,023 |

Für die zweite Stelle bezeichnet `d_Aa` den Abstand bei Text A nach
Rückführung von `a`. Die drei anderen Werte sind entsprechend definiert.

~~~
C = (d_Ba + d_Bb − d_Aa − d_Ab) / 4
R = (d_Aa − d_Ab + d_Ba − d_Bb) / 4
B = (d_Aa + d_Bb) / 2
~~~

`C` misst den gerichteten Einfluss des Textes und `R` die relative
Begünstigung einer Wiederholung durch die Rückführung. Zwei richtige
Entscheidungen im Vergleich der beiden Buchstaben erfordern genau
`C−R > |B|`. Das folgt aus der
[Zerlegung in Lean](https://github.com/SirGator/NERVA_Math/blob/33154c4/docs/token-return.md)
und wird bei jedem Messwert zusätzlich mit dem direkten Vergleich
beider Logitpaare geprüft.

| Graph | Beobachtungstakt | C positiv /224 | R positiv | C größer als R | Beide schlagen Gegenbuchstaben | Beide gewinnen insgesamt |
|---|---:|---:|---:|---:|---:|---:|
| Gewöhnlich, T2 | 2 | 207 | 0 | 207 | 18 | 18 |
| Gewöhnlich, T2 | 3 | 207 | 224 | 11 | 0 | 0 |
| Name zuletzt, T2 | 2 | 224 | 0 | 224 | 183 | 175 |
| Name zuletzt, T2 | 3 | 224 | 224 | 102 | 15 | 0 |
| Zuletzt mit Punkt, T2 | 2 | 193 | 0 | 193 | 107 | 107 |
| Zuletzt mit Punkt, T2 | 3 | 224 | 224 | 88 | 13 | 0 |
| Gewöhnlich, T3 | 3 | 138 | 177 | 48 | 10 | 0 |

Beim gewöhnlichen T2-Modell wirkt der Kontextwechsel in 204 von 224
Paaren an beiden Stellen relativ zugunsten des jeweils zuletzt
gelesenen Buchstabens. Bei Takt drei kommt eine Wirkung zugunsten
der Wiederholung hinzu. Einen zusätzlichen Takt bei unveränderten
Gewichten einzuschieben reicht hier bei keinem der vier Modelle
für zwei richtige zweite Zeichen über das ganze Vokabular.
Ein anderes Training könnte die Richtung und Stärke der Wirkung ändern.

## Reproduktion

Vier bestehende Graphen mit Entwicklungsstart 16464, jeweils
1.220 Neuronen und 47.620 Synapsen. Auf der CPU stimmen alle 1.792
ersten Vorhersagen mit den ursprünglichen CUDA-Ausgaben überein.
Bei 1.497 ersten Ausgaben aus den beiden untersuchten Buchstaben
stimmt auch jede zweite mit der freien Antwort überein. 64,79 CPU-s,
75,71 s Laufzeit insgesamt, maximal 47.812 KiB RSS.

~~~sh
python3 -B docs/benchmarks/tools/dialog_identifier_feedback.py \
    docs/benchmarks/dialog-lexicon/feedback.json.gz
~~~

[Archiv](dialog-lexicon/feedback.json.gz) und
[Auswertung](tools/dialog_identifier_feedback.py). Für eine
Neumessung im selben Verzeichnis einen neuen Archivnamen und
`--root TRAININGSORDNER --binary PROGRAMM` angeben. Die Verzeichnisse
entsprechen den vier Namen in `CASES`. Die Variante `feedback-dialog`
beobachtet zwei kontrollierte Zweige. Die reguläre Generierung verwendet
immer nur einen Graphzustand.
