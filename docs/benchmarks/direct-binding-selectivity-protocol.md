# Wo entstehen gemeinsame Antworten auf Tier und Ort?

Die [Ortsaufgabe](direct-binding-blocks.md) hat sechs trainierte Netze
und bereits bekannte freie Antworten. Diese Studie erklärt bestehende
Resultate. Die Fragen und Kennzahlen stehen vor der Aufzeichnung der
Zellverläufe fest. Es gibt keine neue Modellauswahl oder Anpassung.

## Gekreuzte Reize

Für jedes der zwölf zurückgehaltenen Tierpaare kreuzen wir die Zuordnung
der Tiere zu den Orten mit dem zuerst erfragten Ort. Bei sonst gleicher
Geschichte fordern die vier Ecken nacheinander Verb A, B, B, A.
Wir wiederholen die vier Fragen für die umgekehrte Reihenfolge der beiden
Beschreibungen. Wir prüfen die 96 Präfixe je Netz mit aktiver
Kurzzeitplastizität und mit Schreibstärke null, jeweils aus Ruhe. Die
erste Entscheidung muss in allen Fällen mit dem archivierten freien
Lauf über alle 109 Ausgabeneuronen übereinstimmen.

Für jede Zelle nehmen wir den Zustand nach den beiden Beschreibungen
sowie nach jedem der neun Schritte von „Vom Tor/Bach her“ auf. Vor dem
abweichenden Ortswort müssen die zwei Fragen zur selben Beschreibung
identische Aktivitäten haben. Der gemischte Anteil einer Antwort ist

    d = (h00 − h10 − h01 + h11) / 4.

Ein großes |d| allein genügt nicht. Wir zählen auch, wie viele Zellen
mit einer einzigen Schwelle die beiden Verbgruppen trennen können.
Dazu muss der kleinere Wert der einen Gruppe den größeren der anderen
um mindestens 0,001 Aktivitätseinheiten übertreffen. Beide Richtungen
sind möglich. Wir berichten zusätzlich 0,0001 und 0,01. Pro Tierpaar
messen wir die Trennung je Reihenfolge und mit derselben Richtung und
Schwelle für alle acht Fälle. Für den Übertrag nehmen wir den Mittelpunkt
der Lücke in der ersten Reihenfolge und testen ihn unverändert in der
zweiten, dann umgekehrt. Die Schwellen dienen ausschließlich der Analyse.
Wir zählen die Rezeptoren, erregenden und hemmenden inneren Zellen sowie
Ausgänge gesondert. Eine Trennung für ein Tierpaar impliziert keine
universelle Kodierung.

## Beitrag zur ersten Wortentscheidung

Wir rekonstruieren die 109 Eingänge der Ausgabeneuronen im letzten
Schritt aus Eigenaktivität, Bias und tatsächlich anliegenden
Synapsensignalen. Wir prüfen die tanh-Antworten gegen den Lauf mit
maximal 0,00002 absoluter Abweichung und identischem Top 1. Die
Quellpolarität beschreibt das Vorzeichen des Grundgewichts. Bei negativem
Quellzustand kann sich das Vorzeichen des Signals umkehren.

Für jede Vierergruppe entfernen wir aus einer Komponente des Eingangs
nur den gemischten Anteil, also den Vektor (d, −d, −d, d). Dadurch
bleiben die Mittelwerte beider Hauptfaktoren erhalten. Wir messen die
erste Wortentscheidung über das volle Vokabular, NLL, die Zahl vollständig
gelöster Vierergruppen und den mittleren Abstand der beiden korrekten
Verbkandidaten vor tanh. Wir unterscheiden dabei folgende Beiträge.

- Die Eigenaktivität des Ausgangs und alle ankommenden Signale.
- Grundübertragung und zusätzliche Modulation durch die letzte Spur.
- Erregende und hemmende Quellen, nach Zelltyp und nach Portrolle.
- Innere Quellen, die schon einen Schritt vorher die vier Antworten mit
  mindestens 0,001 Abstand trennen, und die übrigen inneren Quellen.
- Alle Komponenten zusammen als additive Kontrolle. Ohne gemischten
  Anteil kann kein Paar von Ausgängen alle vier Rangfolgen strikt erfüllen.

Die Teilgruppen verschiedener Zerlegungen überschneiden sich. Die
Entfernung betrifft ausschließlich den letzten Schritt und setzt Kenntnis
der vier Kontexte voraus. Das ist eine rechnerische Diagnose. Das
Abschalten der Spur über das ganze Präfix ist ein gesonderter Eingriff
in die tatsächliche Dynamik. Ein lokaler Zusammenhang belegt weder die
Ursache der vorherigen Entwicklung noch biologisch realistische Dendriten.

Wir berichten alle drei Starts 14701 bis 14703, beide Trainingspläne
mixed und gate27, Laufzeiten, Prozessspeicher, Prüfsummen und die
negativen Kontrollen. Kein Hilfsdecoder entscheidet über ein Token.
