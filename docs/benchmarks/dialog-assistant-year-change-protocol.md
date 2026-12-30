# Verändert eine einzige Ziffer im Satz die gewählte Jahreszahl?

Alle neun Jahreszahlen im deutschen [Entwicklungsteil](dialog-assistant-reading-steps.md)
beginnen mit `1`. Damit ist eine richtige erste Ziffer allein schwer
interpretierbar. Der folgende Eingriff verwendet dieselben
eingefrorenen Netze. Die veränderten Sätze sind künstliche Reize
und keine überprüften Tatsachen.

## Ein einzelnes Eingabeneuron austauschen

Wir verwenden alle 26 vierstelligen Zahlen aus den 256 geübten
Fragen und alle neun aus den 64 zurückgehaltenen Textfragen.
Zu jeder unveränderten Aufgabe bilden wir vier Varianten, die
jeweils eine Ziffer an einer anderen Stelle ersetzen. Die erste
Ziffer wechselt zwischen `1` und `2`. Weitere Ziffern verschieben wir
um fünf modulo zehn. Es bleibt bei demselben Satz, Fragetext,
Antwortauftrag, gleichem Zeitverlauf und je vier Ausgabetokens
vor dem Ende. Die Prüfung der Tokenisierung vor der Messung ergibt
bei allen 140 Vergleichen genau einen veränderten Eingabeport.

Die beiden geforderten Antworten sind bis zur geänderten Position
gleich. Wir geben diesen gemeinsamen Anfang vor und vergleichen
die zwei verlangten Ausgabeneuronen vor der nächsten Eingabe.
An Position eins gibt es keine Vorgabe. Parallel prüfen wir die
vollständige freie Antwort auf beide Fragen.

## Festgelegtes Kriterium

Primär muss `all` an der ersten Stelle bei mindestens sechs der
neun zurückgehaltenen Paare in beiden Fassungen das richtige
Neuron unter allen 642 gewinnen lassen. Zusätzlich untersuchen
wir die Richtung des Effekts. Mit `u` als Vorsprung der ursprünglichen
Ziffer über die veränderte im Original und `v` als umgekehrtem
Vorsprung nach dem Eingriff zählen wir getrennt:

* Bewegt sich die Präferenz in der richtigen Richtung, also `u + v > 0,00001`?
* Gewinnt in beiden Varianten die geforderte Ziffer gegen ihre
  Alternative, also `min(u,v) > 0,00001`?
* Gewinnen beide gegen sämtliche anderen Ausgabeneuronen?
* Werden beide vollständigen Antworten mit Endsignal frei erzeugt?

Die drei weiteren Positionen, die geübten Fragen und die anderen
drei Lernverfahren dienen zur Diagnose. Bei allen Vergleichen
desselben Originalsatzes handelt es sich um verbundene Messungen.
