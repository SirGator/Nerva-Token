# Welche Stelle des neuen Namens entscheidet?

Bei den [ersten Nachbarn](dialog-words-neighbors.md) reichte die Menge
der Silben hinter dem Wortanfang für eine scheinbar gute Leistung.
Jetzt enthalten die Übungen auch verschiedene Anordnungen genau
derselben Silben. **Keiner der 24 Graphen löst eine einzige der
geprüften Kombinationen aus Zustimmung und Zurückweisung bei
vertauschten Endsilben.** Das betrifft bekannte und neue Namen.

## Was muss das Netz können?

Nach `Ein Zaluko ist ein Wolf. Wie viele Beine hat ein Zaluko?`
soll es `4.` ausgeben. Nach `Ein Zakolu ist ein Wolf.` und derselben
Frage ist `?.` richtig. Die Definition wechselt auch zu Rabe mit `2.`.
Ohne Definition ist `?.` die geübte Konvention. Diese Aufgabe prüft
den Bezug zwischen Namen und Eigenschaft im gegebenen Text. Sie
verlangt kein Vorwissen über eine erfundene Tierart.

Aus sechs Silben ohne Wiederholung entstehen 120 Namen. Je 72 im
Training und 48 im Test, wobei alle sechs Anordnungen einer Dreiermenge
im selben Teil liegen. Jeder Testname hat drei Nachbarn mit genau einer
ausgetauschten Silbe und fünf Umstellungen. Alle 48 Anfragen werden mit
jeder Definition einzeln kombiniert. Ein vollständiger Name erfordert
alle 96 Antworten einschließlich Punkt. Für die strengere Wertung
kommt die Frage ohne Definition hinzu. Drei Entwicklungsstarts
16530–16532 dienen zur Fehlersuche. Die Testfragen sind innerhalb jedes
Starts abhängig.

Die Unterscheidung von Austausch und Vertauschung ist durch
[Johnson, Perea und Rayner](https://www.uv.es/~mperea/JohnsonPereaRayner.pdf#page=1)
angeregt. Hier sind ganze Silben die Reize. Die erste Silbe nutzt einen
großgeschriebenen Port. Ein Tausch mit der ersten Silbe verändert daher
auch die Menge der angesteuerten Ports. Nur bei der Vertauschung der
letzten beiden bleibt sie unverändert. Die spezifische Prüfung dieser
Vertauschung ist entscheidend.

## Gleiche Häufigkeiten, andere Vergleiche

Pro Hälfte und Ankername gibt es 61 andere Namen mit mindestens zwei
Änderungen und anderer Silbenmenge, dazu neunmal dieselben fünf
schwierigen Vergleiche. In A ändert sich genau eine Silbe, in B nur
die Reihenfolge. Die sechs Beispiele je Kontrast enthalten für Wolf
und Rabe je zwei passende und eine unpassende Frage. Ein Achtel der
negativen Beispiele hat keine Definition. Alle Varianten haben die
gleiche Exposition je Eingabe- und Zielport. Bei den Varianten mit
einer Hälfte A und einer Hälfte B werden die identischen Batches
umgeordnet. Die Entwicklung und der Verzicht auf Spuren verwenden
die abwechselnde Folge.

| Übung | Passend /288 | Andere korrekt /13.536 | Austausch korrekt /864 | Vertauschung hinten korrekt /288 | Vollständig /144 |
|---|---:|---:|---:|---:|---:|
| A + A | 288 | 12.656 | 663 | 0 | 0 |
| B + B | 286 | 11.259 | 550 | 2 | 0 |
| B vor A | 283 | 12.468 | 671 | 5 | 0 |
| A vor B | 288 | 12.595 | 635 | 0 | 0 |
| A und B abwechselnd | 285 | 11.793 | 602 | 3 | 0 |
| A und B gemischt | 288 | 12.135 | 536 | 0 | 0 |
| Abwechselnd mit Strukturentwicklung | 288 | 11.919 | 687 | 0 | 0 |
| Abwechselnd ohne Spuren | 288 | 11.901 | 520 | 0 | 0 |

Alle 1.152 Fragen ohne Definition enden mit `?.`. Die einzelnen
richtigen Zurückweisungen hinten fallen durchweg auf Vergleiche, bei
denen das Netz auch die zugehörige passende Aussage verfehlt. Bei
bekannten Namen beantwortet es 3.456/3.456 passende Fragen richtig und
weist 0/3.456 Vertauschungen hinten zurück. Bekannte Namen bedeuten
hier Vertrautheit mit den Wörtern. Die Übung A enthält diese
Vertauschungen als negativen Vergleich gar nicht.

## Wo verschwindet die Wirkung der Reihenfolge?

Der zweite Durchlauf prüft jede eingefrorene Endfassung auf genau
denselben Anfragen. Zwischen den beiden Geschichten ändert sich nur
der Name der Definition. Die Tabelle zeigt für B + B den Median der
quadratischen Mittelwurzel der Zustandsdifferenzen über 288 Paare.

| Beobachtung | Eingänge | Inneres Netz | Ausgänge | Spuren |
|---|---:|---:|---:|---:|
| Nach dem Namen | 0,00566 | 0,05050 | 0 | 0 |
| Nach dem Satz | 0,00956 | 0,01112 | 0,00186 | 0,00069 |
| Vor dem erfragten Namen | 0,00804 | 0,00955 | 0,00191 | 0,00106 |
| Vor der ersten Antwort | 0,00385 | 0,00709 | 0,00141 | 0,00141 |

Bei der Entscheidung beträgt der mediane Abstand der Ausgangsaktivität
für die genannte Eigenschaft zu `?` bei passender Frage +2,357 und bei
Vertauschung +2,388. Das Signal ist im Netz nachweisbar, die
Entscheidungsrichtung bleibt meist gleich. Ein positiver Abstand allein
garantiert noch keinen Sieg über alle anderen Ports.

Nach dem ersten Satz werden in separaten Wiederholungen Spuren, Zellen
mit lokaler Vorgeschichte oder beides gelöscht. Das Löschen nur der
Spuren verändert bei B + B keine der 1.152 ersten Entscheidungen
(Passung, Tausch vorne, Tausch hinten, Austausch am Ende). Über alle
24 Graphen ändern sich 4/9.216. Nach einem Zellreset mit erhaltenen
Spuren gelingen 0/2.304 passende und 2.304/2.304 hinten vertauschte
erste Entscheidungen. Das ist pauschale Zurückweisung in dieser
Gegenüberstellung. Die Aussage gilt für die akute Intervention nach
der Definition. Der Effekt der Spuren im Training ist eine andere Frage.

## Nachvollziehen

[Training und freie Antworten](dialog-words/word-order.json.gz) ·
[Zustände und Eingriffe](dialog-words/word-order-paths.json.gz) ·
[Mathematik der Pulsfolge](https://github.com/SirGator/NERVA_Math/blob/e5fec6e/docs/context-binding.md)

~~~sh
p=docs/benchmarks/tools
root=docs/benchmarks/dialog-words
python3 -B "$p/dialog_word_syllables.py" "$root/word-order.json.gz"
python3 -B "$p/dialog_word_order_paths.py" "$root/word-order.json.gz" "$root/word-order-paths.json.gz"

cargo build --locked --release --features checkpoint --example neural_dialog
bin=target/release/examples/neural_dialog
root=$(mktemp -d)
python3 -B "$p/dialog_word_syllables.py" "$root/word-order.json.gz" --train "$root/word-order" --binary "$bin" --jobs 6
python3 -B "$p/dialog_word_order_paths.py" "$root/word-order.json.gz" "$root/word-order-paths.json.gz" --root "$root/word-order" --binary "$bin" --jobs 2
~~~

Pro Graph 67 Eingabe-, 32 innere und 67 Ausgabeneuronen, 3.801
Startkanten, 3.816 Updates à 24 Beispiele, 2.514.744 Übergänge plus
zwei freie Schritte je Frage, 183.168 Ziele. Die Entwicklungsvariante
endet bei 198 Zellen und 4.537 Kanten. Die Vokabularbildung sieht nur
144 Trainingszeilen. Training 4.986,55 CPU-s, Antworten über vier
Messpunkte 478,68 CPU-s, Einfrieren 0,67 CPU-s, Eingriffe und bekannte
Namen 91,50 CPU-s. Höchster gemeldeter RSS eines Messprozesses
265.588 KiB. Parallele Last und Startkosten sind enthalten.
