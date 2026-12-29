# Übertragung der Zellparameter auf zweistellige Python-Namen

In der [Bindungsaufgabe](dialog-words-binding.md) reagiert die
Zelle anfänglich stark auf die aktuelle Aktivität und auf den
vorherigen Zustand. Wir testen jetzt zwei Startparameter und ihr
Zusammenspiel bei den [deutschen Python-Aufträgen](dialog-lexicon-speed.md).
Alle vier Varianten haben denselben Datensatz `pair`, dieselben
514 Ports pro Richtung, dieselbe Startzahl 16464, zwei Takte und
4.536 Updates. Es werden ausschließlich die Startwerte geändert.
Die Parameter werden gemeinsam mit dem Graphen gelernt.

| Kennung | Gedächtnisfaktor der inneren Zellen | Koeffizienten des Zellupdates |
|---|---:|---|
| base |0,65|−1, 4, −0,5|
| memory |0,30|−1, 4, −0,5|
| gate |0,65|−4, 8, −0,5|
| both |0,30|−4, 8, −0,5|

Der Referenzlauf ist bereits vorhanden. In der Entwicklung prüfen
wir zuerst `both` gegen `base`, danach die beiden einzelnen Änderungen.
Wie zuvor sollen mindestens 26 zusätzliche Umkehrpaare und mindestens
160 von 256 Kombinationen vertrauter Begriffe gelingen. Wir prüfen
die vollständige freie Ausgabe. Getrennt betrachten wir das
Verdoppeln und Vertauschen der Buchstaben. Der Versuch dient der
Übertragung einer Hypothese aus dem kleinen Netz, die Startwerte
gelten nicht als ermittelte Optima.
