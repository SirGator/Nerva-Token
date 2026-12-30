# Prüfplan für Behalten und Korrigieren im selben Netz

Die bisherigen drei Entwicklungsstarts reichen zur Auswahl einer
Übung, aber die Ergebnisse streuen stark. Auf 20 neuen Starts von
16948 bis einschließlich 16967 testen wir die gewählte Kombination.
Die [Wechselaufgabe](dialog-words-changing-rule.md) und die
[Aufgabe mit einer Anweisung](dialog-words-standing-rule-check.md)
bleiben gleich. Der folgende Plan legt die Bewertung vor dem Training
auf den neuen Starts fest.

## Gemeinsame Prüfung

Eine Gruppe besteht aus einem untrainierten geordneten Paar und einem
von sechs Anfängen der neutralen Vorgeschichte. Dieselbe Gruppe
muss in **22 vollständig frei erzeugten Verläufen** bestehen.

* Bei einer Ziffer zu Beginn mit 15 neutralen Zwischenfragen gelten
  beide möglichen Anweisungen.
* Bei zwei Ziffern mit drei neutralen Fragen vor der zweiten gelten
  alle vier Ziffernfolgen. Geprüft werden jeweils 0, 1, 3, 7 und 15
  neutrale Fragen nach der zweiten Ziffer.

Jeder falsche Buchstabe und jeder falsche Punkt kostet die ganze
Gruppe. Jeder Start liefert 72 Gruppen. Zur Kontrolle einer
möglichen Spezialisierung auf gleiche Zwischenantworten werden
zusätzlich die 144 Folgenpaare mit 16 wechselnden Paaren und einer
Anweisung und die 36 Achtergruppen mit drei Anweisungen auf neun
Fragen gemessen. Die zwölf neuen Paare pro Start tauchen in keiner
Richtung im Training auf. Die Trainingszuweisung der Buchstaben
wird pro Start permutiert.

## Wahl vor der Messung

Das Hauptnetz ist `back4-mid-x2`. Von den 945 anfänglichen
Verbindungen gehen 44 aus dem Kern zu den elf Eingängen, je vier
unterschiedliche Vorgänger. Die 32 internen Zellen beginnen mit
Gedächtniskoeffizient 0,65, alle Ports mit 0,3. Zwei Takte pro
Zeichen, ein weiterer Takt vor der Antwort. Initiales Zellgate
`-1 8 -0.5`. Entwicklung, Stabilisierung und Feinabstimmung über
ein Viertel, ein Viertel und die Hälfte der Updates. Kurze
Synapsenspuren bleiben in der Inferenz aktiv.

Pro Durchgang gibt es 2.160 Updates zu je zwei komplementären
Verläufen aus zwölf Paaren. Auf ein Viertel der Paare entfallen
gleiche Buchstaben. Die Anweisungszahl beträgt 1 bis 4.
Die vollständigen Blöcke der [Abstandsübung](tools/dialog_word_rule_spacing.py)
werden gemischt. Der zweite und gegebenenfalls dritte Durchgang
verwenden dieselben Blöcke erneut in anderer Reihenfolge.

| Bedingung | Änderung gegenüber dem Hauptnetz |
|---|---|
| `back4-mid-x1` | Ein Durchgang, Phasen proportional kürzer |
| `growth-mid-x2` | Ausgangsbudget der Rückverbindungen bleibt im Kern |
| `back4-mid-fixed-x2` | Feste Struktur und keine lokale Oja-Regel |
| `back4-mid-static-x2` | Kurzfristiges Schreiben schon beim Training aus |
| `back4-mid-x3` | Dritter Durchgang, Phasen proportional länger |

## Vorab festgelegte Kriterien

1. **Hauptziel** für `back4-mid-x2` sind mindestens 1.080 der
   1.440 gemeinsamen Gruppen und mindestens 14 Starts mit je 54/72.
2. **Übertragung** auf wechselnde Paare erfordert insgesamt
   mindestens 2.304/2.880 Verlaufspaare mit einer Anweisung und
   mindestens 576/720 Achtergruppen mit drei Anweisungen.
3. **Vorteil durch Wiederholung** gegenüber `back4-mid-x1`
   erfordert mindestens 216 zusätzliche gemeinsame Gruppen und
   einen strikten Gewinn auf mindestens 14 Starts.
4. **Rückkopplung** gegenüber `growth-mid-x2` erfordert
   mindestens 144 zusätzliche gemeinsame Gruppen und einen
   strikten Gewinn auf mindestens 14 Starts.

Die Bedingungen mit fester Struktur, ohne kurzzeitiges Schreiben
und mit drei Durchgängen sind explorativ. Ein Erfolg dort kann ein
verfehltes Hauptziel nicht ersetzen. Die Wiederholungen kosten
weitere Übergänge und verändern die Länge der drei Phasen.
Einzelentscheidungen desselben Netzes sind keine unabhängigen
Stichproben. Das Experiment erfasst eine binäre Anweisung in
einer künstlichen Sprache.
