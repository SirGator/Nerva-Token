# H70-J · Was bleibt nach 64 störenden Tokens lesbar?

**Die Schreibvorgänge während der Ablenkung verschieben, wie sich die
Zuordnungen auslesen lassen.** Bei offenem Lesen sinkt der Anteil
vollständig richtiger Vierergruppen von 98,29 % auf 53,26 %. Wenn das
Netz während der Ablenkung weiterrechnet und die Spur dabei nur altert,
bleiben 96,51 % richtig. Das Ersetzen der Spur unmittelbar vor dem
Schlussmarker erreicht fast denselben Wert mit 96,45 %.

Ein ergänzender Test erklärt, warum sich aus den 53,26 % kein
entsprechender Informationsverlust ableiten lässt. Ein linearer
Lesekopf, der die genaue Störfolge beim Training sieht, liest nach
normalem Schreiben 98,75 % der **neuen** Vierergruppen korrekt aus.
Bei Wechsel der Störfolge gelingt es nur in 22,91 % der Fälle.
Das Netz hat dabei jeweils dieselben vier Symbole gleich oft gesehen.

[Versuchsplan](h70-continuous-protocol.md) ·
[Durchgehender Abruf](h70-continuous.tsv) ·
[Zwischenmessungen](h70-timeline.tsv) ·
[Explorativer Transfer](h70-cross.tsv)

![Links sinkt der Abruf bei regulärem Schreiben besonders ab 16 Fülltokens. Rechts gelingt das Auslesen vor allem bei identischer Füllfolge im Training und Test.](h70-continuous.png)

Beide Grafiken zeigen offenes Lesen ohne zusätzliche Dynamik. Links
steht jede dünne Linie für einen Graphen, die dicke Linie für das Mittel
über alle zehn. Rechts kennzeichnen die Zahlen an den Achsen die vier
Füllfolgen. Jede Zelle enthält den Anteil vollständiger Vierergruppen
in Prozent. Die beiden Grafiken verwenden unterschiedlich trainierte
Leseköpfe.

## 1. Hilft durchgehende Dynamik bei einer Änderung?

[H70-I](h70-dynamics.md) nutzte Hemmung und Rezeptordynamik erst
während des Abrufs. Jetzt wirken beide mit den dort ausgewählten
Stärken auch während des Schreibens. Der Graph mit 128 Neuronen und
2.048 Kanten verarbeitet vier Zuordnungen, eine Füllfolge und einen
Schlussmarker. Jede Vierergruppe von Fülltokens ist eine Permutation
der vier Schlüssel. Die lokale Schreibregel aus [H70-F](h70-joint.md)
arbeitet mit festem Erhalt von 0,9995 pro Token.

Für einen **vollständigen Änderungsfall** müssen alle vier Zuordnungen
vor einer Änderung stimmen. Danach testen wir für einen Schlüssel
beide alternativen Werte in getrennten Fortsetzungen. Beide neuen
Werte und alle unveränderten Zuordnungen müssen stimmen. Das sind
zwölf richtige Antworten pro Fall. Mit zehn Graphen, vier Füllfolgen,
15 Testbelegungen, 16 Präsentationsreihenfolgen und vier möglichen
Schlüsseln ergeben sich 38.400 Fälle je Arm und Länge. Bei Länge null
sind die vier Füllbedingungen identisch. Wir entscheiden die Kriterien
pro Graph nach Mittelung über die Füllfolgen.

| Verarbeitung | 0 Fülltokens | 16 | 64 | Treffer bei 64 |
|---|---:|---:|---:|---:|
| Open · Abruf aus Ruhe | 62,14 % | 51,77 % | 25,78 % | 9.899 |
| Query · Dynamik nur beim Abruf | 63,02 % | 52,68 % | 25,64 % | 9.845 |
| Prefix · Dynamik bis zum Marker | 63,33 % | 52,52 % | 24,63 % | 9.459 |
| Both · Dynamik vor und nach dem Neustart | 64,43 % | 53,31 % | 24,44 % | 9.386 |
| LiveOpen · durchgehend ohne Zusatzdynamik | 72,41 % | 57,74 % | 25,70 % | 9.870 |
| Live · durchgehend mit Zusatzdynamik | 75,77 % | 59,62 % | 24,73 % | 9.496 |
| LiveInstant · momentane Zustände | 74,11 % | 59,08 % | 25,18 % | 9.670 |
| LiveReset · Übertragungsverlauf vor Abruf gelöscht | 74,69 % | 59,17 % | 25,17 % | 9.666 |
| LiveErased · nur die Spur vor Abruf gelöscht | 0,00 % | 0,00 % | 0,04 % | 14 |

**Von den vier vorab festgelegten Kriterien erreicht nur der
Spurenbeitrag die Schwelle von acht Graphen.** Bei neun von zehn
Graphen liegt Live mindestens zehn Prozentpunkte vor LiveErased. Beide
benutzen exakt denselben trainierten Lesekopf. Neuronale Aktivität
und Übertragungsverlauf bleiben beim Löschen erhalten. Das belegt einen
Beitrag der Spur zum aktuellen Abruf. Wie viel ein separat trainierter
Kopf aus der verbliebenen Aktivität lesen könnte, bleibt offen.

Die anderen Arme verwenden jeweils einen passend trainierten Kopf.
Der geforderte durchgehende Nutzen gegenüber LiveOpen gelingt bei
einem Graphen, der Nutzen im Präfix bei keinem und der Vorteil
gegenüber beiden zeitlichen Kontrollen bei einem. Bei kurzen Folgen
erzielt Live im Mittel die meisten Treffer. Bei 64 Fülltokens liegt
Live 374 Treffer hinter LiveOpen. Die Zusatzdynamik bleibt optional.

## 2. Wann gehen die Treffer verloren?

Hier fragen wir **vor jeder Änderung** die vier ursprünglichen Werte ab.
Ein vollständiger Treffer verlangt vier richtige Antworten. Wir verwenden
je Graph immer denselben eingefrorenen Open-Kopf aus Teil 1, auch für
Prefix. Alle Fragen starten aus Ruhe mit der jeweiligen Spur. Die
Zwischenmessungen laufen auf Kopien. Die weiterlaufenden Zustände
sehen weder die Fragen noch die Marker dieser Messungen.

| Fülltokens | Open regulär | Open Schreibpause | Open Spur ersetzt | Prefix regulär | Prefix Schreibpause | Prefix Spur ersetzt |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 98,29 % | 98,29 % | 98,29 % | 98,42 % | 98,42 % | 98,42 % |
| 1 | 97,31 % | 97,27 % | 97,27 % | 96,56 % | 96,94 % | 96,94 % |
| 2 | 97,27 % | 97,56 % | 97,56 % | 96,27 % | 97,20 % | 97,20 % |
| 4 | 96,88 % | 97,05 % | 97,02 % | 95,71 % | 96,77 % | 96,75 % |
| 8 | 96,44 % | 97,17 % | 97,19 % | 95,14 % | 97,19 % | 97,20 % |
| 16 | 93,97 % | 97,11 % | 97,10 % | 91,55 % | 96,77 % | 96,68 % |
| 24 | 87,90 % | 96,99 % | 97,03 % | 85,06 % | 96,58 % | 96,49 % |
| 32 | 75,78 % | 97,19 % | 97,18 % | 71,92 % | 96,98 % | 96,90 % |
| 48 | 61,12 % | 96,94 % | 96,96 % | 54,39 % | 96,58 % | 96,49 % |
| 64 | 53,26 % | 96,51 % | 96,45 % | 41,45 % | 95,83 % | 95,75 % |

- **Schreibpause** lässt die bisherige Spur weiter auf die Berechnung
  wirken. Bei jedem Fülltoken entfällt nur der neue Schreibbeitrag.
- **Spur ersetzt** lässt den regulären Ablauf bis unmittelbar vor den
  Marker unverändert. Erst dann setzen wir die Spur aus der Pause ein.
  Aktivität und Übertragungsverlauf stammen aus dem regulären Lauf.
  Der Marker darf in beiden Kontrollen regulär schreiben.

Beide Eingriffe gewinnen bei beiden Präfixvarianten in **zehn von zehn
Graphen** jeweils mindestens zehn Prozentpunkte nach 64 Fülltokens.
Open fällt zwischen 16 und 32 Fülltokens um 18,19 Prozentpunkte.
Von 9.436 anfangs richtigen Gruppen bleiben bei 64 noch 5.065 richtig.
Weitere 48 sind erst bei der späteren Messung richtig. Einzelne Antworten
stimmen weiterhin zu 84,16 %.

Auch ohne Schreibbeitrag des Markers erreicht Open nach regulärem
Füllen nur 55,28 %. Bei reinem Zerfall über dieselbe Zeit sind es
98,33 %. Für Prefix sind es 44,82 % und 98,75 %. Damit erklären
weder Zerfall noch der letzte Marker allein den Rückgang. Die
41,45 % für Prefix mit dem festen Open-Kopf steigen mit dem eigenen
Kopf aus Teil 1 auf 52,72 % vor der Änderung. Das zeigt, wie stark
die Wahl des Lesekopfs den Vergleich beeinflusst.

## 3. Lässt sich die Information noch auslesen?

Dieser **explorative Zusatztest** entstand nach Sichtung der ersten
beiden Messreihen. Wir trainieren je Graph und Präfix fünf lineare
Köpfe auf denselben 54 Trainingsbelegungen in je vier Reihenfolgen.
Ein Kopf sieht keine Fülltokens, die vier anderen jeweils genau eine
der vier 64-Token-Folgen. Jeder Kopf erhält 864 Beispiele und lernt
nur den Abruf vor einer Änderung. Im Test erhalten alle fünf Köpfe
exakt dieselben neuronalen Antworten auf bisher ungenutzte Belegungen
und Präsentationsreihenfolgen. Als Merkmale dienen nur diese Antworten.

| Training des Kopfes | Open vollständig | Prefix vollständig |
|---|---:|---:|
| Ohne Fülltokens | 144 / 9.600 (1,50 %) | 129 / 9.600 (1,34 %) |
| Identische Füllfolge | 9.480 / 9.600 (98,75 %) | 9.478 / 9.600 (98,73 %) |
| Andere Füllfolge | 6.599 / 28.800 (22,91 %) | 5.805 / 28.800 (20,16 %) |

Der Vergleich umfasst pro Testfolge einen passenden und drei andere
Köpfe. Bei allen zehn Graphen und beiden Präfixen ist die mittlere
Trefferquote mit derselben Füllfolge höher. Der passend trainierte
Kopf kennt die Störfolge vorab. Das Ergebnis belegt die lineare
Auslesbarkeit unter dieser Bedingung. Es liefert keine automatisch
einsetzbare Lösung für beliebige Kontexte. Die Köpfe in Teil 1 und 2
wurden auf mehreren Längen, anderen Füllfolgen und Änderungen trainiert.
Ihre Trefferquoten haben daher eine andere Bezugsbedingung.

## Mathematische Einordnung

Für zwei Spuren mit realisierten Schreibbeiträgen $u_k$ und $v_k$
und derselben Erhaltung $0\leq\rho\leq1$ gilt bei Begrenzung auf
$[-0{,}9,0{,}9]$ die in
[NERVA_Math geprüfte Schranke](https://github.com/SirGator/NERVA_Math/blob/8e4f044/Token/Memory/SynapticTrace.lean)

$$
|s_n-t_n| \leq \rho^n |s_0-t_0| + d_n,\qquad
d_0=0,\qquad d_{k+1}=\rho d_k+|u_k-v_k|.
$$

Bei gleichen tatsächlichen Beiträgen schrumpft der Abstand mindestens
so schnell wie der reine Zerfall. Bei einer Schreibpause gilt $v_k=0$.
Gleiche Tokenfolgen können wegen unterschiedlicher Zellzustände
verschiedene Beiträge erzeugen. Die Schranke betrifft eine Synapse
in reeller Arithmetik. Eine Garantie für die Stabilität des Gesamtnetzes
oder für die Trefferquote folgt daraus nicht.

## Konsequenz und Grenzen

Der nächste aussagekräftige Test ist ein **gemeinsamer Lesekopf für
unbekannte Füllfolgen**. Dazu sollten wir die Vielfalt der Störfolgen
im Training bei gleicher Zahl von Beispielen variieren. Die Prüfung
muss auch echte Ersetzungen verlangen. Sonst könnte eine pauschale
Schreibsperre gut abschneiden, obwohl sie neue Informationen blockiert.

[H70-K](h70-diversity.md) prüft diese Frage mit bis zu 216 verschiedenen
Trainingsfolgen und untersucht den Abruf bei periodischer Ablenkung.

Alle Ergebnisse betreffen eine synthetische Aufgabe mit vier Schlüsseln
und drei Werten. Geänderte Endbelegungen können mit Trainingsbelegungen
überlappen. Schreibpause und Spurersatz sind kontrollierte Eingriffe
im Experiment. Sie setzen Wissen über die Ablenkungsphase voraus.
Die regulären Arme nutzen die lokale Schreibregel. Jede Frage setzt
auf einem Zustand nach dem Schlussmarker auf. Es gibt keine freie
autoregressive Textgenerierung in dieser Messung.

## Reproduktion

Token `43dde21`, NERVA `fbe3172`, NERVA_Math `8e4f044`, CPU,
Rust 1.101.0 und Python 3.14.10. Die Wiederholung lieferte alle
5.480 Messzeilen bytegleich. Die Auswertung prüft unter anderem die
Übereinstimmung von Open vor der Änderung in Teil 1 und 2 an allen
120 gemeinsamen Messpunkten.

Bash im Token-Repository mit NERVA als Nachbarverzeichnis.

```bash
set -eo pipefail
out=$(mktemp -d)
mkdir -p "$out"/{continuous,timeline,cross}
tools=docs/benchmarks/tools
bin=target/release/examples/key_value_recall
cargo build --locked --release --example key_value_recall
for seed in {2001..2010}
do
  for arm in Open Query Prefix Both LiveOpen Live LiveInstant LiveReset
  do
    "$bin" --h70-continuous "$seed" "$arm" > "$out/continuous/$seed-$arm.tsv"
  done
  for arm in Open Prefix
  do
    "$bin" --h70-timeline "$seed" "$arm" > "$out/timeline/$seed-$arm.tsv"
    "$bin" --h70-cross "$seed" "$arm" > "$out/cross/$seed-$arm.tsv"
  done
done
for name in continuous timeline cross
do
  tool="$tools/h70_${name}_report.py"
  options=()
  if [[ "$name" == timeline ]]; then
    options=(--reference "$out/continuous.tsv")
  fi
  python3 -B "$tool" "${options[@]}" --combine "$out/$name/"*.tsv > "$out/$name.tsv"
  cmp "$out/$name.tsv" "docs/benchmarks/h70-$name.tsv"
  python3 -B "$tool" "${options[@]}" "$out/$name.tsv"
done
cargo test --locked --release --features checkpoint --all-targets
python3 -B -m unittest discover -s "$tools" -p 'test_h70*.py'
```

Die [Grafik](tools/h70_continuous_plot.py) lässt sich optional mit
Matplotlib 3.11.2 über `python3 -B docs/benchmarks/tools/h70_continuous_plot.py`
aus den archivierten Daten neu erzeugen.
