# Prüfplan für die zweite Frage ohne Zustandsreset

Der [Pilot](dialog-words-turns.md) ergab nach gemeinsamer Übung
0, 7 und 12 bestandene Namen pro Start beim langsamen Zustand mit
einem Takt. Es folgen 20 neue Starts 16888–16907. Alle vier Bedingungen
verwenden je Start dieselben geordneten 58.752 Beispiele in 2.448
Schritten zu 24, 117.504 Zielzeichen, 54 Neuronen und 945 Synapsen.
Eine Änderung an der Architektur erfolgt während dieses Tests nicht.

Wir kreuzen getrennte oder gemeinsame Übung zweier Runden mit dem
Wegfall oder der Verwendung des langsamen Zustands mit 0,95, 0,05,
−0,75. Ein Takt pro Zeichen und zwei vor der ersten Antwort jeder
Runde. Jeder Übungsschritt enthält alle vier Antwortkombinationen
je dreimal. Bei gemeinsamer Übung gelangen zusätzlich die 29.376
abschließenden Punkte der ersten Runde ins Netz. Die Übergänge zur
nächsten Frage sind unbewertet.

Gemessen wird am Ende der vierten Epoche. Ein neuer Name muss alle
zwölf Vergleiche sowohl frisch als auch nach jeder von 24 vorherigen
Fragen bestehen. Die vorherige Antwort erzeugt das Netz selbst. Eine
falsche erste Antwort kann die zweite beeinflussen. Sie wird bei diesem
Messwert weder als korrekt gewertet noch als Ausschlussgrund verwendet.
Beide Antworten müssen beim separaten Dialogerfolg stimmen.

- Hauptkriterium für gemeinsame gegenüber getrennter Übung mit
  langsamem Zustand sind mindestens 72 zusätzliche vollständige
  Namen von 240 und ein Vorteil in mindestens 14 von 20 Starts.
- Zusatzkriterium für den langsamen Zustand bei gemeinsamer Übung
  sind mindestens 48 zusätzliche Namen und mindestens zwölf Siege.
- Zuverlässigkeit verlangt bei mindestens 16 Starts je sechs Namen
  unter gemeinsamer Übung mit langsamem Zustand.

Weitere Diagnosen sind die Antworten auf Gleichheit und Umkehrung,
die vollständigen Dialoge, das Verhalten am ersten Frageplatz und
die Zahl vollständig fehlerfreier Netze. Es wird kein Ergebnis
zwischendurch ausgewählt.

[Prüfprogramm](tools/dialog_word_turns_check.py)
