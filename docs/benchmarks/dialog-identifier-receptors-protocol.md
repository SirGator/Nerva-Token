# Prüfplan für Rückwege zu den Eingabezellen

Der [Versuch mit zwei Satzenden](dialog-identifier-endings.md)
löste bei `mix` nach 18 Epochen kein vertauschtes Paar in beiden
Formulierungen vollständig. Wir prüfen, ob sich das Ergebnis durch
Rückverbindungen aus dem Kern zu den Eingabezellen verbessert. Die
Idee einer Rückkopplung zu einer frühen Verarbeitungsstufe ist durch
[Arbeiten zur visuellen Verarbeitung](https://elifesciences.org/articles/70469)
angeregt. Hier werden gewöhnliche NERVA-Synapsen umverteilt.

Der Hauptvergleich verwendet **zwei** Rückverbindungen pro
Eingabezelle gegen null bei Startwert 16464. 514 feste Eingangsports,
514 Ausgangsports und 160 interne Zellen zu Beginn. Von 3.200
Verbindungen innerhalb des Kerns wechseln 1.028 das Zielgebiet.
Alle anderen Projektionen und die Gesamtzahl von 46.890 Kontakten
bleiben beim Start gleich. Dieselbe dreiphasige Entwicklung, zwei
Takte pro Reiz, 18 Epochen zu 8.064 Dialogen, 6.109.254 Übergänge
und 963.486 Zielereignisse. Freie Antworten ohne externe Matrix.

Ein Paar verlangt in beiden Endformen mit und ohne Schlusspunkt
für beide Buchstabenreihenfolgen einen korrekten Ausdruck mit
Variablennamen, Operator und Zahl. Ziel sind nach 18 Epochen
mindestens **26 zusätzliche Paare von 256** und höchstens **41
verlorene Antworten von 2.048** auf dem gemeinsamen Panel.
Die Einzelmessung ist ein Pilot. Derselbe Start wurde bereits
in früheren Versuchen verwendet. Ein Erfolg müsste an neuen Starts
bestätigt werden. Die Stufen 1, 3, 4 und 6, Epoche 9 sowie die anderen
Formulierungen und Diagnosen dienen der Erkundung. Die Kontrolle
ohne Rückwege wird mit dem früheren Lauf abgeglichen.

[Programm](tools/dialog_identifier_receptors.py) · [Prüfungen](tools/test_dialog_identifier_receptors.py)
