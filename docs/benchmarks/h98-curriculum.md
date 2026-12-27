# H98 · Erst die Verben lernen?

[Versuchsplan](h98-curriculum-protocol.md) ·
[Trainingslauf](../../examples/context_curriculum.rs) ·
[Auswertung](tools/h98_curriculum.py) · [Rohdaten](h98-curriculum.tsv)

## Gleiches Gewicht über 16 Epochen

Wir trainieren den nativen Fast-Kopf auf dem [H94-Korpus](h94-corpus.md).
Jede Geschichte enthält 22 Zielpositionen. Beim 19. Zielschritt
muss das Modell das Verb zu einem Tier vorhersagen, das acht
Zwischentokens zuvor genannt wurde. Der Kopf bewertet immer alle 135 Tokens.
Auch während der auf das Verb beschränkten Phase trainieren wir die
Einbettungen und den Graphen mit der Ableitung des Verbverlusts.

| Lehrplan | Updates 1–512 | Updates 513–1.024 |
|---|---|---|
| Constant | Verb 32, übrige je 1 | Verb 32, übrige je 1 |
| Early | Verb 53, übrige je 0 | Verb 11, übrige je 2 |
| Late | Verb 11, übrige je 2 | Verb 53, übrige je 0 |

Jede Geschichte erhält pro Durchlauf 53 Gewichtseinheiten. Beide
Hälften umfassen je acht Durchläufe. Das Verb erhält also je Geschichte
$16\cdot32=8\cdot53+8\cdot11=512$ Einheiten. Für jede andere Position sind es
$16\cdot1=8\cdot0+8\cdot2=16$. Die Reihenfolge der 256 Geschichten bleibt zwischen
den Lehrplänen identisch. Jeder der neun Läufe verarbeitet
90.112 Ziele. Davon tragen bei Early und Late jeweils 47.104 direkt
zum Verlust bei und bei Constant alle 90.112. Auch bei Gewicht null
bleiben die Eingaben und Zustandsübergänge erhalten. Die Optimierung
läuft ohne Unterbrechung über den Wechsel der Gewichte hinweg.

## Der richtige Zeitpunkt allein reicht hier nicht aus

Kein Lehrplan löste ein vollständiges Testpaar. Alle drei
Initialisierungen verfehlten die vorab festgelegte Verbesserung von
vier Paaren durch Early gegenüber Constant. Das Ergebnis gilt für den
festen Endpunkt nach 1.024 Updates und den gemeinsam trainierten
nativen Kopf.

Wir vergleichen die Verben in jeweils zwei Geschichten, deren
vorgegebene Präfixe sich nur im Tier unterscheiden. Die 32 Paare
bestehen aus neuen Satzkombinationen. Alle drei Initialisierungen
erhalten dieselben Testfälle. Der Testverlust gewichtet alle
Zielübergänge gleich. Für die Spalte „Nats je Verb“
werten wir dieselbe Kreuzentropie nur an der Verbposition aus.

| Lehrplan | Nats je Ziel | Nats je Verb | Richtige Verben | Richtige Paare | Antwort wechselt |
|---|---:|---:|---:|---:|---:|
| Constant | 0,77666 | 2,16638 | 23/192 | 0/96 | 0/96 |
| Early | 0,80422 | 2,16651 | 24/192 | 0/96 | 5/96 |
| Late | 0,88710 | 2,16995 | 24/192 | 0/96 | 0/96 |

Bei Early entfallen die fünf Wechsel auf 1, 0 und 4 Paare in der
Reihenfolge der Seeds 13501–13503. Bei ausgeschalteter Schreibung
und identischen Gewichten wechselt keine Antwort. Dann trifft Early
21/192 Verben. Die Einzeltreffer bei Constant und Late bleiben gleich.
Auch mit Auswahl unter nur acht Tierverben bleiben die regulären
Einzeltreffer in allen drei Bedingungen unverändert.

Der frühe Verbabschnitt erreicht nach 512 Updates einen
Validierungsverlust von 2,06754 Nats am Verb und 5,20032 über alle
Ziele. Constant liegt bei 2,07067 und 0,98866. Early trifft zu diesem
Zeitpunkt 33 der 192 Validierungsverben und kein vollständiges Paar.
Das Fehlen korrekter Testpaare lässt sich daher auch mit diesen
Zwischenmessungen nicht einfach als Vergessen einer bereits zuverlässig
beherrschten Zuordnung erklären.

## Explorative Zuordnung

Im Wiederholungslauf protokolliert die [gemeinsame Paarmessung](../../examples/fast_language/pair_scores.rs)
zusätzlich, wie oft die Summe der beiden richtigen Logits größer ist
als die Summe der Logits bei vertauschter Zuordnung. Für die Präfixe
A und B mit den zugehörigen Verben a und b prüft sie

$$
z_A(a)+z_B(b)>z_A(b)+z_B(a).
$$

Diese Diagnose setzt die zwei Kandidaten voraus. Bereits ein kleiner
Unterschied der Scores kann genügen. Für die reguläre Ausgabe muss
dagegen jedes Verb einzeln unter allen 135 Tokens gewinnen.

| Lehrplan | Zuordnung im Test | Zuordnung bei ausgeschalteter Schreibung |
|---|---:|---:|
| Constant | 86/96 | 6/96 |
| Early | 86/96 | 7/96 |
| Late | 89/96 | 5/96 |

Das Wortpaar lässt sich also in den meisten Fällen gemeinsam korrekt
zuordnen. Dagegen bevorzugt das Modell bei keiner einzigen der 96
Paaraufgaben eines Lehrplans in beiden Einzelentscheidungen das
jeweils passende Verb gegenüber dem Gegenverb. Die summierte
Zuordnung kann einen für beide Fälle gleichen Vorzug für eines der
Verben rechnerisch aufheben. Gleichstände zählen bei der Zuordnung
nicht als Erfolg und wurden nicht getrennt erfasst. Gerade bei
ausgeschalteter Schreibung lassen sich die übrigen Fälle deshalb
nicht als umgekehrte Zuordnungen interpretieren.

## Reproduktion

Der Kontrollarm reproduziert an allen 24 Prüfpunkten die Verluste
und Trefferzahlen der [H95-Referenz](h95-weighted.tsv) samt
[Paarzahlen](h95-pairs.tsv) für 1.000 Neuronen und Gewicht 32.
Der Wiederholungslauf mit dem gemeinsamen Auswerter stimmt in allen
13 bereits erhobenen Feldern an allen 72 Messpunkten byteweise mit
dem ersten Lauf überein. Das Archiv enthält zusätzlich die neu
erfasste Zuordnung als 14. Feld.

```bash
python3 -B docs/benchmarks/tools/h98_curriculum.py docs/benchmarks/h98-curriculum.tsv
python3 -B -m unittest discover -s docs/benchmarks/tools -p test_h98_curriculum.py
JOBS=9 bash docs/benchmarks/tools/h98_curriculum_reproduce.sh
```

Der letzte Befehl überprüft die Korpusaufteilung und das Gewicht
jeder Position jeder Geschichte, trainiert die neun Modelle und
vergleicht die Messdatei byteweise mit dem Archiv.
