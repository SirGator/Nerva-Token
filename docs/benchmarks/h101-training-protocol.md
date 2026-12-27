# H101 · Direkte Ein- und Ausgabe über drei Trainingsphasen

Wir prüfen, ob der direkte Pfad auf demselben anfänglichen
Framework-Graphen kontextabhängige Tokenvorhersagen lernt und
welchen Beitrag Strukturänderungen leisten. Die Versuche starten
jeweils bei null Training. Die Auswertung ist auf die beiden
festgelegten Aufgaben beschränkt.

## Vergleich

Je Seed 13501–13503 starten drei Modelle mit identischen 1.000 Zellen,
16.000 gerichteten Kanten und je 135 fest zugeordneten Eingabe- und
Ausgabezellen aus `NeuralTokenModel::seed_graph`. Der Ausgangsgraph
unterscheidet sich vom [H100-Ring](h100-protocol.md).

| Arm | Eingabe und Ausgabe | Strukturänderungen |
|---|---|---|
| Matrix | Lernbare Einbettung, kalibrierte Merkmale, lernbarer linearer Kopf samt Bias | Ja |
| Direct | Ein Impuls pro Token-ID, direkter Wert der Ausgabezelle mit Temperatur 0,125 | Ja |
| Fixed | Wie Direct | Nein |

Die Eingabeamplitude ist auf 0,9 je Kanal begrenzt. Direct und Fixed
aktivieren einen Kanal, Matrix kombiniert viele. Die tatsächlich
eingespeiste Gesamtnorm, die Kalibrierung und die Anzahl lernbarer
Parameter unterscheiden sich. Wir zählen jede plastische Kante und
zwei gemeinsame Zellparameter. Matrix lernt zusätzlich
$135^2+135^2+135=36.585$ Werte. Der Vergleich prüft das gesamte
Schnittstellenpaar. Fixed isoliert den Effekt der Strukturregeln
im direkten Modell bei gleicher übriger Lernregel.

## Daten und Budget

- **Stories** verwendet die [H94-Geschichten](h94-corpus.md) und die
  [H97-Paarreihenfolge](h97-pair-order.md). Jedes der 32 Testpaare
  verlangt zwei passende Vorhersagen des Verbs nach vorgegebenem Präfix.
- **Books** trennt drei lokale englische Prosatexte von Project Gutenberg
  nach Werk. [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11)
  dient zum Training, [Through the Looking-Glass](https://www.gutenberg.org/ebooks/12)
  zur Validierung und [The Wonderful Wizard of Oz](https://www.gutenberg.org/ebooks/55)
  zum Test. Wir verwenden vorhandene Dateien mit [Lizenzhinweis](https://www.gutenberg.org/policy/license.html)
  und veröffentlichen nur Auswertung und Programm. Nach Entfernung
  des Vorspanns, Kleinschreibung und Beschränkung auf ASCII-Buchstaben,
  ausgewählte Satzzeichen und einfache Leerzeichen überspringen wir je
  8.192 Zeichen. Die [BPE-Regeln](../../src/tokenizer.rs) für das
  Vokabular aus 135 Symbolen entstehen allein aus den nächsten 8.192
  Trainingszeichen. Ab demselben Startpunkt verwenden wir fortlaufende
  disjunkte Blöcke von 23 Tokens pro Werk. Wir prüfen, dass der gesamte
  Tokenizer-Fit im Trainingsabschnitt liegt und keine identischen Blöcke
  in mehreren Splits vorkommen.

Jeder Datensatz hat 256 Trainings-, 64 Validierungs- und 64 Testfolgen.
Pro Folge werden 22 nächste Tokens vorhergesagt, mit je vier Fast-Ticks.
Jede Folge beginnt aus Ruhe mit leeren Spuren. Ein Viererbatch umfasst
88 reguläre Ziele mit gleichem Gewicht. Der Fisher-Yates-Zufallsstrom
startet bei 94100. Die synthetische Paarbildung erfolgt jeweils nach
dem Mischen. Bücher bleiben in der gemischten Reihenfolge.
16 Durchläufe ergeben 1.024 Updates und 90.112 Zielübergänge.
Die beiden Datensätze erhalten getrennt initialisierte Modelle.

## Entwicklung, Stabilisierung und Feinabstimmung

Alle drei Arme verwenden dieselben [Phasen](h96-phases-protocol.md).
Die Basislernrate für den Graphen beträgt 0,001, für die beiden
Tabellen von Matrix einschließlich Ausgabebias 0,003. Die Fast-Spur
bleibt mit Schreibstärke 0,65 aktiv. Die zusätzliche lokale Oja-Regel
wirkt in allen Armen nach derselben Phasensteuerung.

| Updates | Globaler Faktor | Oja-Rate | Eingriffe bei Matrix und Direct |
|---|---:|---:|---|
| 1–256 | 1 | 0,0005 | Wachstum bis 1.064 Zellen, höchstens eine Kante entfernen je Batch |
| 257–512 | 0,5 | 0,00025 | Höchstens zwei Kanten entfernen je Batch |
| 513–1.024 | 0,2 | 0 | Keine |

Wachstum erlaubt bei positivem vorhergesagtem Nutzen je Update ein
Relais mit zwei Kanten der Stärke 0,02. Pruning erfordert in Entwicklung
Gewicht bis 0,01 und Betrag von Gewicht mal Gradient bis $10^{-5}$.
In Stabilisierung gelten 0,07 und $10^{-4}$. Der Scheduler erhält die
negative Validierungs-NLL nach 256 und 512 Updates. Seine festen
Fenstergrenzen bestimmen die Übergänge. Wir messen vor dem ersten
Update und nach jeder Phase auf derselben Validierung.

## Auswertung

Primär vergleichen wir die NLL in Nats je Testziel nach 1.024 Updates
und die Zahl vollständiger synthetischer Verbpaare. Für Books ergänzen
wir Treffer über das ganze Vokabular und Bits je vorhergesagtem
normiertem Textzeichen. Alle drei Seed-Ergebnisse bleiben sichtbar.
Als praktischen Gleichstand beim Sprachverlust werten wir je Datensatz
höchstens 0,03 Nats Mehrverlust von Direct gegenüber Matrix in jedem
Seed. Für einen Vorteil bei der Kontextwahl verlangen wir zusätzlich
mindestens vier vollständige Paare mehr je Seed. Für den Beitrag von
Strukturänderungen berichten wir Direct gegen Fixed getrennt. Effekte
auf den Testverlust von mindestens 0,03 Nats in derselben Richtung
bei allen drei Seeds gelten als konsistent. Die Schwellen sind
Pilotkriterien. Die Seeds verwenden dieselben Testtexte.

Zusätzlich messen wir den Testverlust mit deaktivierter Fast-Schreibung
und die freie Fortsetzung ab Tokenindex 10. Das Abschalten erfolgt erst
bei der Auswertung. Der vorab festgelegte Endpunkt vermeidet eine
Auswahl der Lernphase nach Testdaten.

## Explorative Ergänzung nach dem Hauptlauf

Die identischen Top-1-Trefferzahlen über die drei Direct-Seeds
motivieren eine Häufigkeitskontrolle. Beim erneuten Durchlauf zählen
wir je Messpunkt die verschiedenen vorhergesagten Tokens und den
häufigsten Gewinner. Wir vergleichen auf den unveränderten Testblöcken
auch mit Unigrammen und Bigrammen der Trainingsziele. Jedes Unigramm
erhält einen Pseudozählwert. Jedes Bigramm erhält zehn Pseudozählwerte
pro Vorgängertoken, verteilt nach dieser Unigrammverteilung.

Vor der Zusatzmessung legen wir **Bias** als einzigen weiteren Arm
fest. Er stimmt mit Direct in Graph, Fast-Spur, Lernrate, Phasen,
Daten und Budget überein. Neu sind pro lebender Zelle trainierbare
additive Werte vor der Zellaktivierung. Der gemeinsame Bias bleibt
fest, der gemeinsame Gedächtnisparameter lernt weiter. Damit zählt
der Arm pro plastischer Kante und pro lebender Zelle je einen
Parameter sowie einen weiteren für das gemeinsame Gedächtnis.

Wir berichten Bias separat für alle drei Seeds und beide Datensätze.
Als Hinweis auf einen Nutzen werten wir je Datensatz gegenüber Direct
mindestens 0,03 Nats niedrigeren Testverlust bei allen drei Seeds.
Zusätzlich berichten wir die Zahl unterschiedlicher Top-1-Ausgaben
und vollständiger Verbpaare. Die Grenzen des Hauptvergleichs bleiben
unverändert.
