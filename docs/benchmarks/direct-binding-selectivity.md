# Welche Zellen verbinden die Tierzuordnung mit der Ortsfrage?

Eine einzelne innere Zelle kann in den trainierten Netzen gelegentlich
das verlangte Verb an allen vier Ecken trennen. Die ersten
Wortentscheidungen hängen jedoch vor allem von der Kombination anderer
Signale ab. Das ist eine Diagnose an sechs schon ausgewerteten Graphen.
Die [Messregeln](direct-binding-selectivity-protocol.md) lagen vor der
Aufzeichnung ihrer inneren Zustände fest.

## Aufgabe und Kontrollen

Bei „Am Tor steht ein Hund. Am Bach steht ein Wolf. Vom Tor her“ wechseln
wir unabhängig die Zuordnung der beiden Tiere und das erfragte Ortswort.
Die vier Antworten müssen bellt, heult, heult, bellt lauten. Dieselben
vier Fragen nach umgekehrter Beschreibungsreihenfolge testen, ob die
Schwelle einer Zelle übertragbar ist. Es gibt zwölf Tierpaare, zwei
Reihenfolgen und drei Netzstarts je Trainingsplan. Das ergibt 72
Vierergruppen oder 288 erste Verben. Die Zahlen für die ganze Fortsetzung
stehen im [ursprünglichen Versuch](direct-binding-blocks.md).

Alle 1.152 Entscheidungen über das vollständige Vokabular stimmen mit
den archivierten freien Antworten überein. Bis zum ersten abweichenden
Ortswort sind die jeweils gleichen Vorgeschichten zellweise identisch.
Wir erfassen zehn Zeitpunkte und 1.000 Zellen je Fall. Die Rekonstruktion
der letzten 109 tanh-Antworten aus der tatsächlich anliegenden Aktivität,
den 5.400 eingehenden Synapsen, ihren Spuren, der Eigenaktivität und dem
Bias weicht maximal um 2,42 × 10⁻⁷ ab. Sämtliche Gewinner stimmen.

## Wie viele Zellen trennen mit einer Schwelle?

Die Tabelle zählt eine Zelle je Vierergruppe, sobald die beiden Werte
eines Verbs um mindestens 0,001 vollständig über den beiden anderen
liegen. Ein Neuron kann mehrfach vorkommen. Für die gemeinsame Schwelle
über acht Fälle zählen wir pro Tierpaar und Zelle nur einmal. Die
Übertragung der Mitte eines Trennintervalls auf die andere Reihenfolge
prüfen wir in beiden Richtungen. Die Schwellen beeinflussen das Netz
an keiner Stelle.

| Netz | Schritt ab Beginn der Frage | Innere Zellen | Davon übertragbare Mitte | Gemeinsame Schwelle | Ausgänge mit gemeinsamer Schwelle |
|---|---:|---:|---:|---:|---:|
| mixed | 8 | 65 | 0 | 0 | 5 |
| gate27 | 8 | 131 | 2 | 1 | 21 |
| mixed | 9 | 169 | 0 | 1 | 14 |
| gate27 | 9 | 326 | 6 | 4 | 42 |

Die Werte für eine Reihenfolge beziehen sich auf 56.304 Vergleiche an
inneren Zellen. Bei gemeinsamer Schwelle sind es 28.152 innere Vergleiche
und 3.924 an den Ausgängen. Vor Schritt sechs trennt keine Zelle eine
Vierergruppe bei dieser Lücke. Die Eingangsneuronen trennen zu keinem
Zeitpunkt. In den gate27-Netzen finden sich bei Schritt neun 263 Fälle
an erregenden, 63 an hemmenden inneren Zellen. Auch bei einer Mindestlücke
von 0,0001 oder 0,01 bleiben genau vier innere Fälle mit gemeinsamer
Schwelle bestehen. Kein internes Neuron trennt auf diese Weise mehr
als ein Tierpaar. Die Lücken wurden auf bekannten Vierergruppen gemessen.
Das liefert keine generalisierende Wortklassifikation.

## Was ändert die letzte Entscheidung?

Wir entfernen aus der angegebenen Komponente nur die Wechselwirkung
zwischen Tierzuordnung und Frage. Die Zeilen- und Spaltenmittel bleiben vor tanh
erhalten. Jede Zeile beginnt beim ursprünglichen Lauf, überlappende
Zeilen dürfen nicht addiert werden.

| Entfernter Anteil in gate27 | Treffer / 288 | Vierergruppen / 72 | NLL | Mittlerer Abstand vor tanh |
|---|---:|---:|---:|---:|
| Keiner | 259 | 47 | 0,2832 | 0,44155 |
| Eigenaktivität der Ausgänge | 228 | 23 | 0,6199 | 0,22794 |
| Gesamter ankommender Strom | 224 | 21 | 0,6697 | 0,21362 |
| Übertragung ohne Spurenanteil | 228 | 23 | 0,6222 | 0,23250 |
| Nur Verstärkung durch die letzte Spur | 258 | 47 | 0,3025 | 0,42267 |
| Erregende Quellen | 230 | 24 | 0,6202 | 0,23450 |
| Hemmende Quellen | 257 | 45 | 0,3060 | 0,42067 |
| Bereits trennende innere Quellen | 259 | 47 | 0,2828 | 0,44196 |
| Übrige innere Quellen | 224 | 21 | 0,6708 | 0,21321 |
| Alle Komponenten | 152 | 0 | 1,5163 | 0 |

Ohne gemischten Anteil vor der monotonen Aktivierung kann kein
Verbpaar alle vier Rangfolgen strikt erfüllen. Beide Pläne zeigen
dieses Ergebnis. In mixed sinkt die Zahl vollständiger Gruppen von
17 auf null. Auch dort kostet die Entfernung des gemischten Anteils
der bereits trennenden Quellen allein keinen Treffer.

## Zusatzanalyse der Verbindungen

Von den 131 trennenden Fällen bei Schritt acht in gate27 haben 19 eine
direkte Verbindung zu mindestens einem der beiden passenden Ausgänge.
Wir bestimmen je Quelle ihren Beitrag zum gemischten Anteil der Differenz
beider Verbeingänge. Bei Kontakten zu beiden Verben bilden wir zuerst
die Differenz. Der Anteil der trennenden Zellen an der Summe der Beträge
ist 0,213 %. Bei den Lücken 0,0001 und 0,01 sind es 0,213 % und 0,206 %.
Bei mixed erreichen fünf von 65 Fällen die Kandidaten, ihr Anteil beträgt
0,448 %. Diese zusätzliche Auswertung entstand nach der Beobachtung,
dass ihre Entfernung keine Entscheidung ändert.

In beiden Plänen haben im Median 96 innere Quellen einen direkten Kontakt
zu mindestens einem der beiden Kandidaten. Im Median genügen die zwei
größten Beiträge für die Hälfte der Summe der Beträge. Die Identität
dieser Quellen kann je Frage wechseln. Ein großer Beitrag zur Differenz
der beiden Verben impliziert keine alleinige Schwellentrennung und keine
Aussage über die gesamte vorherige Trajektorie.

## Kurzzeitplastizität und Grenzen

Wird die Bildung von Spuren während der gesamten Geschichte tatsächlich
abgeschaltet, erreicht gate27 247 erste Verben und 41 vollständige
Vierergruppen. Die NLL steigt auf 0,5680. Der letzte Schritt allein
unterschätzt den Beitrag der Spuren über die Zeit. Auch Fehler bei der
zweiten Antwort werden durch diese Messung nicht erfasst. Eine
analytische Projektion über vier Geschichten ist kein Lauf mit
entfernten Synapsen. Die Versuche rechtfertigen weder eine neue
Dendritenfunktion noch einen Verzicht auf Hemmung.

## Reproduktion

Die sechs Aufzeichnungen liefen zusammen 7,62 Sekunden
und benötigten je höchstens 70.036 KiB RSS. Auf
der Platte belegen die sechs Rohdateien zusammen 96.119.592 Bytes.
Der Speicher dient der nachträglichen Analyse. In der Generierung
wird er nicht benötigt. Python benötigt NumPy. Der erste Aufruf
erwartet die [sechs Graphen](direct-binding-blocks-test/results.tsv)
in Unterordnern nach Startnummer und legt einen neuen Ausgabeordner an.

```bash
python3 -B docs/benchmarks/tools/direct_cell_recording.py --models ../../Messungen/NERVA-Token-Orte-14701 --output /tmp/nv-recordings
python3 -B docs/benchmarks/tools/direct_selectivity.py --recordings /tmp/nv-recordings
python3 -B docs/benchmarks/tools/direct_selectivity.py --report docs/benchmarks/direct-binding-selectivity
```

[Zellverläufe](direct-binding-selectivity/cells.tsv) ·
[Beiträge](direct-binding-selectivity/access.tsv) ·
[Entscheidungen](direct-binding-selectivity/projection.tsv) ·
[Aufzeichnungen und Ressourcen](direct-binding-selectivity/resources.tsv)
