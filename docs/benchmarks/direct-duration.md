# Längeres Training auf derselben Prosa

Durch spätere Phasenwechsel und viermal so viele Updates sinkt der
mittlere Testverlust des direkten Graphen von 3,7562 auf 3,6224 Nats.
Alle drei neuen Starts profitieren, die Verbesserung überschreitet
die vorab festgelegten 0,020 Nats. Bei der freien Fortsetzung bleiben
Wiederholungen und Wortfragmente ein Problem.

[Versuchsplan](direct-duration-protocol.md) · [Validierung](direct-duration-validation.tsv) ·
[Testdaten der Modelle](direct-duration-test.tsv) · [Häufigkeitsmodelle](direct-duration-frequencies.tsv) ·
[Freie Fortsetzungen](direct-duration-free.tsv)

## Bestätigung an neuen Passagen

Die [Auswahl](direct-duration-protocol.md) verwendet nur das
Validierungsbuch pg12. Für beide Lernpläne verwenden wir dieselben
2.048 Trainingsblöcke aus pg11, dieselben Startgraphen und dieselbe
anfängliche Lernrate von 0,008. Die Referenz verarbeitet zwei Durchgänge
und senkt die Rate nach 256 und 512 Updates. Die ausgewählte Variante
verarbeitet acht Durchgänge mit Wechseln bei 1.024 und 2.048. Die drei
Lernratenfaktoren betragen 1, 0,5 und 0,2. Die Graphstruktur bleibt
für diesen Vergleich gleich. Die 512 Blöcke von pg55 ab Block 1.344
liefern 11.264 Vorhersagen des jeweils nächsten Tokens je Start.

| Modell | NLL 14304 | NLL 14305 | NLL 14306 | Mittel | Treffer |
|---|---:|---:|---:|---:|---:|
| 1.024 Updates | 3,7431 | 3,7454 | 3,7801 | 3,7562 | 14,03 % |
| 4.096 Updates | 3,6299 | 3,6174 | 3,6199 | 3,6224 | 15,73 % |
| Geglättetes Bigramm | — | — | — | 3,5347 | 13,19 % |
| Unigramm | — | — | — | 4,5448 | 3,22 % |

Beim Bigramm liegt die NLL um 0,0877 Nats unter dem längeren Training.
Die neuronale Variante trifft mit der wahrscheinlichsten Ausgabe öfter
das beobachtete Token. Die NLL bewertet zusätzlich, wie viel
Wahrscheinlichkeit auf das tatsächliche Ziel entfällt. Aus den
Trefferquoten allein folgt daher keine bessere Verteilung. Das Abschalten
neuer Kurzzeitspuren verändert die mittlere NLL des langen Laufs von
3,622422 auf 3,622149. Die 23-Token-Folgen belegen hier keinen
nennenswerten Gewinn aus den Schreibvorgängen.

## Explorative freie Ausgabe

Die zusätzliche Prüfung entstand nach der Beobachtung einer Schleife
auf dem Prompt „alice was “. Sie verwendet 16 andere, deterministisch
bestimmte Satzfragmente aus pg12 mit mindestens 24 Zeichen, die im
normalisierten Trainingsbuch nicht vorkommen. Für jeden Prompt und
jeden der drei Starts werden die ersten 256 Zeichen nach dem Prompt
ausgewertet. Die 256 generierten BPE-Tokens reichen in jedem Fall
dafür aus. Der laufende Graph erhält ausschließlich seine eigenen
Entscheidungen zurück. Es gibt keine Wiederholungsstrafe.

| Updates und Auswahl | Wiederholte Vierergruppen | Bekannte Wortvorkommen | Verschiedene bekannte Wörter je Text |
|---|---:|---:|---:|
| 1.024, Maximum | 75,35 % | 74,22 % | 8,38 |
| 4.096, Maximum | 73,38 % | 68,64 % | 9,10 |
| 1.024, native Verteilung | 5,65 % | 44,56 % | 16,58 |
| 4.096, native Verteilung | 6,12 % | 42,85 % | 15,54 |
| 1.024, Top-p 0,90 | 7,45 % | 48,50 % | 17,10 |
| 4.096, Top-p 0,90 | 6,88 % | 48,18 % | 17,85 |
| Fortsetzung aus dem Buch | 12,13 % | 95,44 % | 37,56 |

Wir zählen überlappende Vierergruppen von Zeichen ab ihrem zweiten
Auftreten im jeweiligen Text. Ein Wort ist eine auf beiden Seiten
abgegrenzte Folge von a bis z. Als bekannt gilt jedes Wort im
normalisierten pg11 nach dem anfänglichen Versatz, einschließlich
der Teile außerhalb der 2.048 Trainingsblöcke. Der Abgleich erfolgt
erst nach der Generierung. Er kann gültige neue Wörter übersehen
und zufällige Treffer mitzählen. Die 16 Buchfortsetzungen dienen als
Vergleich. Pro Modell und Auswahl gibt es 48 Fortsetzungen, deren
Prompts sich über die Starts wiederholen. Die native Auswahl und
Top-p verwenden je Prompt denselben Startwert für beide Trainingspläne.

Die häufigste Auswahl erzeugt nach beiden Trainingsplänen starke
Wiederholungen. Bei der nativen Ausgabe sind mehr als die Hälfte der
Wortvorkommen im Vergleichsbuch unbekannt. Sehr geringe Wiederholung
kann auch durch unverständliche Zeichenfolgen entstehen. Der Gewinn
bei der Vorhersage unter vorgegebenem Verlauf reicht für gute freie
Texte noch nicht aus.

## Ressourcen und Wiederholung

Für die Suche summieren sich die Trainingszeiten auf 10.032,59 s
und die Prozesslaufzeiten auf 10.639,75 s. Für die Bestätigung sind
es 1.460,88 s bzw. 1.629,53 s. Maximaler RSS pro Prozess beträgt
28.508 bzw. 28.492 KiB. Die 288 freien Ausgaben der CPU benötigten
zusammen 46,82 s und bis zu 26.444 KiB. Die Trainingsläufe verwendeten
den bisherigen CPU-Pfad mit Neuaufbau des Graphen. Der optimierte
[Pfad für feste Graphen](direct-device.md) reproduzierte das eingefrorene
Modell für 14304 nach 1.024 Updates bytegenau. Zeiten sind abhängig
von Implementierung und Rechnerlast.

~~~bash
d=docs/benchmarks
python3 -B "$d/tools/direct_duration.py" --jobs 6 --archive "$d/direct-duration-validation.tsv"
python3 -B "$d/tools/direct_duration.py" --confirm "$d/direct-duration-validation.tsv" \
  --jobs 6 --archive "$d/direct-duration-test.tsv" --export-dir /tmp/prose-direct
python3 -B "$d/tools/direct_freerun.py" --models /tmp/prose-direct
python3 -B "$d/tools/direct_freerun.py" --report "$d/direct-duration-free.tsv"
cargo run --release --locked --example train_neural --features checkpoint -- \
  generate /tmp/prose-direct/prose-14304-0.008-1024-4096.nvt "alice was " 48 1 0.95 16002
~~~
