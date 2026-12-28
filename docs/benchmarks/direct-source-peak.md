# Ein vorgegebenes Übertragungsmaximum hilft dem direkten Textmodell bisher nicht

Der [neutrale Versuch mit zwei Reizen](https://github.com/SirGator/NERVA/blob/b203518/docs/research/local-amplitude.md)
arbeitete mit nichtnegativen Zellaktivitäten und einer auf ihren
Wertebereich abgestimmten Übertragung. Im direkten Buchmodell haben
Zellen auch negative Aktivität. Das [Protokoll](direct-source-peak-protocol.md)
prüft neun feste Formen von F(u) = u σ(b + g u) im bestehenden
Netzwerk. Die 27 CUDA-Läufe umfassen je 360.448 Zielübergänge.
Jede Zeile mittelt drei Graphen 16426 bis 16428 und die drei
Validierungsbücher pg12, pg45 und pg36. NLL in Nats pro Token.
Die Spalten für den Verlauf zählen Trainingsfenster.

| b | g | Start | 256 | 512 | 1.024 | Top 1 | Mittlere Trainingszeit |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0,5 | 5,5471 | 3,5027 | 3,3737 | 3,2860 | 17,04 % | 40,23 s |
| 0 | 0 | 5,3385 | 3,4969 | 3,3708 | 3,2778 | 17,46 % | 42,06 s |
| 0 | −0,5 | 5,1786 | 3,5141 | 3,3911 | 3,2885 | 17,37 % | 40,22 s |
| 0 | −1,6 | 4,9875 | 3,7881 | 3,5615 | 3,4138 | 15,74 % | 40,30 s |
| 0 | 1,6 | 5,5479 | 4,9044 | 4,7871 | 4,2295 | 7,56 % | 38,95 s |
| 2 | 0 | 5,0649 | 4,8889 | 4,8746 | 4,7773 | 0,95 % | 38,66 s |
| 2 | −0,5 | 5,0669 | 4,8915 | 4,8838 | 4,8566 | 0,57 % | 38,27 s |
| 2 | −2,5 | 5,2677 | 4,6615 | 4,3370 | 3,7689 | 11,67 % | 39,95 s |
| 2 | 2,5 | 5,0694 | 4,9431 | 4,9150 | 4,8993 | 0,74 % | 37,52 s |

Der beste Kandidat mit negativer Steigung im logistischen Faktor
ist b = 0, g = −0,5. Sein Verlust liegt um 0,00247 Nats über
der Referenz und um 0,01065 über der konstanten Übertragung beim
gleichen Bias. Die verlangte Verbesserung um mindestens 0,02
wird in beiden Vergleichen verfehlt. Entsprechend entfällt die
Bestätigungsreihe. Auch der kleine Vorteil der konstanten Variante
ist hier eine Beobachtung auf den Auswahldaten.

Mit b = 2 kann ein Maximum bei 0,8 den hohen Verlust der konstanten
Variante mit diesem Bias abmildern. Die Referenz bleibt deutlich
besser. Das Ändern der Übertragung aller Neuronen gleichzeitig
verändert sowohl die positive als auch die negative Weiterleitung
und deren Rückkopplung. Eine Anpassung allein an den Eingängen
oder die lokal erlernte Abstimmung auf die Signalstärke wurde
hier nicht getestet.

## Reproduktion

~~~sh
python3 -B docs/benchmarks/tools/direct_source_peak.py
python3 -B docs/benchmarks/tools/direct_source_peak.py --export-dir NEU --books BUCHVERZEICHNIS
~~~

Die erste Zeile prüft [Verläufe, Modellprüfsummen und Ressourcen](direct-source-peak/selection).
Die zweite erfordert die [Textsammlung](direct-passes.md) und CUDA.
Die 27 Messprozesse liefen zusammen 1.129,53 s. Maximaler einzelner
RSS 291.788 KiB, größte beobachtete GPU-Belegung pro Prozess 234 MiB
bei 500 ms Abtastabstand. Kurze Spitzen können fehlen.
