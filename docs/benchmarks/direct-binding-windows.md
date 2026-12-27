# Wann braucht die Ortszuordnung neue synaptische Spuren?

In der zweiten Ortsbeschreibung macht eine Unterbrechung der
Schreibvorgänge am meisten aus. Sie kostet **16, 16 und 12 vollständige
Fragepaare** bei den drei eingefrorenen gate27-Netzen. Nur dieser Abschnitt
erreicht die [vorab festgelegte Schwelle](direct-binding-windows-protocol.md)
in jedem Netz.

| Start | Alle Fenster aktiv | Keine | Ohne ersten Ort | Ohne zweiten Ort | Ohne Frage | Ohne Rückführung | Nur zweiter Ort |
|---|---:|---:|---:|---:|---:|---:|---:|
| 14701 | 40 | 3 | 31 | 24 | 36 | 40 | 21 |
| 14702 | 39 | 1 | 38 | 23 | 39 | 35 | 21 |
| 14703 | 40 | 7 | 35 | 28 | 39 | 38 | 30 |

Jede Zahl zählt vollständige [Fragepaare](direct-binding-blocks.md)
von 48 in der **Validierung**. „Ohne“ bezieht sich ausschließlich auf
das Anlegen neuer Spuren im betreffenden Zeitfenster. Alle Wörter werden
verarbeitet. Beim Abruf bleiben die zuvor angelegten Spuren in der
Dynamik. Keine der 15 echten Teilmengen erreicht durchgehend mindestens
34 Paare und höchstens zwei verlorene Paare gegenüber der vollen Dynamik.

## Mittlerer Beitrag bei wechselnden Kombinationen

Wir ermitteln für jedes Fenster den Zugewinn über alle 24 möglichen
Reihenfolgen, in denen wir die vier Fenster in getrennten Messläufen
hinzunehmen. Der Text bleibt in seiner natürlichen Reihenfolge.
Die vier Beiträge summieren sich zur Differenz zwischen allen und
keinen Schreibvorgängen. [Lean](https://github.com/SirGator/NERVA_Math/blob/main/src/NERVA/Dynamics/WriteWindows.lean)
beweist die zugrunde liegende Summenidentität und die Unabhängigkeit
früherer Entscheidungen von späteren Eingriffen.

| Start | Erster Ort | Zweiter Ort | Frage | Rückführung | Gesamtdifferenz |
|---|---:|---:|---:|---:|---:|
| 14701 | 7,67 | 20,00 | 6,67 | 2,67 | 37 |
| 14702 | 4,75 | 20,25 | 6,75 | 6,25 | 38 |
| 14703 | 5,92 | 17,75 | 4,25 | 5,08 | 33 |

Die Zahlen sind einzeln gerundet. Das zweite Zeitfenster kann auch
Auswirkungen des ersten Satzes bewahren. Welches Wort tatsächlich für
eine spätere Entscheidung relevant ist, untersuchen wir separat mit
[einem einzelnen ausgetauschten Tierwort](direct-binding-second.md).

Ohne neue Spuren scheitern 200 von 288 Fortsetzungen, 149 davon erstmals
am zweiten Verb. Mit allen Fenstern scheitern 26, davon vier am zweiten
Verb. Dass bei festem Anfang die Rückführung die erste Entscheidung
unverändert lässt, wurde für alle Maskenpaare mit sonst gleichen Fenstern
kontrolliert. Die beiden Randbedingungen reproduzieren die vollständigen
Ausgaben des ursprünglichen Versuchs einschließlich der Schreibkontrolle.

## Daten und Prüfung

Alle elf Modelle aus Auswahl und Wiederholung durchliefen 16 Bedingungen
und 96 Szenen. Die CPU-Prozesse benötigten zusammen 195,51 s bei bis zu
30.028 KiB RSS je Prozess.

[14701](direct-binding-windows) · [14702](direct-binding-windows/14702) ·
[14703](direct-binding-windows/14703)

~~~bash
python3 -B docs/benchmarks/tools/direct_windows.py --combined docs/benchmarks/direct-binding-windows
~~~

Für eine erneute Messung verwendet `--models` das Verzeichnis mit den
Graphen des jeweiligen Starts. `--reference` verweist auf dessen Ordner
unter `direct-binding-blocks-replay`.
