# H75–H81 · Was geschieht an einer Tokengrenze?

Codeprüfung vor dem Umbau, Stand [Nerva-Token `8ff013981cde`][token] und
[NERVA `af5616a043c9`][runtime]. Der Befund gilt für die hier genannten
Pfade der iterativen Ausführung. Er enthält keine neue Leistungsmessung.

**Der kontinuierliche Graph trägt seine Aktivität bereits über Tokens hinweg.**
An der Grenze wechseln der Eingabereiz und das Schrittbudget. Im Pfad mit
lokaler Schreibregel wird dort außerdem die synaptische Spur aktualisiert.
Der Zeitpunkt dieser Aktualisierung ist für den Vergleich entscheidend.

## Ein Token in Referenz A

1. [`token_input`][input] wählt die skalierte Einbettung des Tokens.
   [`run_inference`][inference] legt denselben Reiz bei jedem der $K$
   internen Schritte an. Der [H70-Graph][graph] hat 128 Neuronen, 2.048
   Kanten und $K=4$. Ein Token ist hier ein über vier Schritte gehaltener Reiz.
2. [`run_gated_trace`][write] merkt sich die auf $[-1,1]$ begrenzte
   Startaktivität und schaltet das Lesen für den Lauf ein. Jeder Schritt
   verwendet die vorherigen Ausgänge und Routing-Gatter. Der [lokale
   Lesefaktor][read] kann sich pro Schritt ändern. Die gelesene Spur bleibt
   während dieser vier Schritte gleich. Optionale Übertragungszustände
   entwickeln sich bei jedem Schritt weiter.
3. Nach dem letzten Schritt stellt die Runtime den vorherigen Leseschalter
   wieder her. Jede Kante kombiniert die **Quellaktivität am Anfang**
   mit der **Zielaktivität am Ende** des Tokens. [Schreibgatter, Dämpfung,
   Zerfall und Begrenzung][write] wirken einmal. Die neue Spur kann die
   nächste neuronale Berechnung beeinflussen. Sie verändert die bereits
   berechneten Ausgänge dieses Tokens nicht mehr.
4. [`forward_with_gated_trace`][forward] projiziert die letzten Ausgänge.
   Der [Sprachmodellkopf][input] wählt die Ausleseneuronen, zentriert und
   skaliert oder normalisiert deren Aktivität und berechnet die Logits des
   nächsten Tokens. Die Projektion führt keinen weiteren Graphschritt aus.

## Welche Grenzen verändern den Zustand?

| Vorgang | Wirkung im kontinuierlichen Pfad |
|---|---|
| Neuer Lauf bei [`persistent_state=true`][config] | [`prepare_run`][prepare] startet das Haltebudget neu. [`restart_run`][restart] setzt den Schrittzähler auf null und kopiert die aktuellen in die vorherigen Ausgänge. Aktivität, langsame Zustände, Routing-Gatter, Spur, Depression, Übertragung, Simulationszeit und Zufallsstrom bleiben erhalten. |
| [`reset_state()`][reset] oder `persistent_state=false` vor einem Lauf | Aktivität und langsame Zustände gehen auf null, Gatter werden neu berechnet, die Übertragung beginnt neu. Spur und Depression bleiben erhalten. Zeit und Zufallsstrom werden nicht zurückgedreht. |
| [`clear_synaptic_trace()`][clear] | Löscht Spur und Schreibdepression. Aktivität und Übertragung laufen weiter. Erneutes Setzen der Übertragungsregel initialisiert dagegen deren eigenen Verlauf neu. |
| [`continuous_replay_point()`][replay] | Sichert den Zustand für den nächsten Lauf einschließlich Spur, Depression, Übertragung und Zufallsstrom. Beim Wiederherstellen werden Gatter rekonstruiert und das Schrittbudget neu begonnen. Für eine unabhängige Folge startet [`spawn(seed)`][spawn] mit leerer Spur und definiertem Zufallsstrom. |

Eine Besonderheit betrifft [`TokenModel::new`][construct]. Es startet mit
dem biologischen Zellmodell. Bei persistentem Zustand greift dort der
Neustart des Schrittzählers in [`prepare_run`][prepare] nicht. Nach dem
ersten Lauf mit festem Budget $K$ meldet der [Haltecontroller][halt] beim
ersten Schritt jedes Folgelaufs bereits Halt. Für A/B eignet sich der
in H70 verwendete Pfad [`from_size_with_seed`][construct] mit
kontinuierlichen Zellen. Die tatsächlich ausgeführten Schritte sind
deshalb separat zu prüfen.

## Inferenz und Training

- [`forward`][forward] ruft nur `run_inference` auf. Es gibt keinen
  automatischen Spureintrag. `forward_with_synaptic_trace` übernimmt
  Lese- und Schreibvorgaben des Aufrufers. `forward_with_intrinsic_trace`
  und `forward_with_gated_trace` bestimmen die Stärke lokal. Alle drei
  Spurvarianten schreiben einmal je Aufruf.
- [Greedy][generation] und [Sampling][sampling] setzen die Aktivität am Promptanfang
  zurück und führen jedes erzeugte Token über `forward` wieder zu.
  [`predict_context`][context] spielt bei jedem Aufruf das jüngste Fenster
  nach einem Reset erneut ein. [Deklarative Sitzungen][session] führen
  einen eigenen [Graphzustand über Replay-Punkte][mechanism] fort.
- [`train_batch`][batch] startet jede Folge mit einem Reset. Der
  [Vorwärtslauf][accumulate] reicht die Aktivität weiter und zeichnet mit
  [`run`][input] interne Schritte auf. Der Standardgradient endet am
  Tokenanfang. [Sequenz-BPTT][backward] reicht Gradienten für Aktivität
  und langsame Zustände zurück. [Trunkierung][windows] stoppt sie am
  Fenster, Checkpointing berechnet Segmente erneut. Diese Pfade trainieren
  die H70-Schreibregel nicht automatisch mit.

## Was die H70-Versuche auslesen

- [Frühe Abrufkontrollen][prefix] setzen nach dem Präfix die Aktivität
  zurück. [H70-J][live] trennt Abruf aus Ruhe und Fortsetzung aus dem
  Zustand nach dem Marker. Bei `Live` übernimmt der Abruf auch die
  Übertragung. Die vier [Schlüsselabfragen][queries] starten jeweils von
  derselben Kopie, lesen die Spur und rechnen vier Schritte ohne neuen
  Spureintrag. Der [separat angepasste lineare Kopf][ridge] klassifiziert
  alle Zellantworten. Eine solche Abfrage ist ein aktiver Reiz.
- [H70-M/N][branches] kopieren zusätzlich zur Runtime die experimentelle
  Vorgeschichte. Die [Vorhersagekoeffizienten][forecast] liegen außerhalb
  des Replay-Punkts. [H70-O][credit] verzweigt für den Eingriff am letzten
  Paar und verarbeitet danach einen Marker. Wer diese Pfade fortsetzt,
  muss die Zusatzdaten und den Marker im Vergleich gleich behandeln.
- Die [Buchtextprüfung][books] gibt echte Folgetokens vor. Pro Passage
  werden Aktivität und Spur zurückgesetzt. Nach 256 Eingaben bewertet
  sie 128 Vorhersagen. Das prüft andere Ausgaben als der H70-Abruf und
  lässt die Rückwirkung selbst erzeugter Tokens offen.

## Was A gegen B entscheiden kann

**A/B prüft, ob die Unterteilung der Schleife selbst die Berechnung
verändert.** Bei identischem Anfangszustand und identischer Folge von
Einzelschritten folgt die Gleichheit durch Induktion. Ein rein lesender
Kontrollpunkt ist die Identität auf dem fortgeführten Zustand. Der
Schreibvorgang am Tokenende gehört in beiden Varianten zum Übergang.

Für den CPU-Vergleich dieselben Eingaben, Parameter, Zufallszustände,
Rechenreihenfolgen und $K$ Schritte pro Token verwenden. Pro Grenze
Aktivitäten, langsame Zustände, Gatter, Spur, Depression, Übertragung,
Zeit, Zufallsstrom und Ausgaben vergleichen. Bei einer Abweichung den
ersten abweichenden Schritt melden. Ein globaler Schrittzähler in B
und das lokale Budget in A sind separat zu protokollieren. Wer direkt
[`step`][step] aufruft, muss das lokale Budget selbst einhalten.

Erst C ändert den Schreibtakt. Bei $K$ Schreibvorgängen mit Erhalt
$\rho$ pro Schritt bleibt ohne neue Beiträge $\rho^K$ der Spur erhalten.
Für gleichen reinen Zerfall pro Token wäre
$\rho_{\rm Schritt} = \rho_{\rm Token}^{1/K}$ nötig.
Schreibstärke, Depression und frühe
Rückkopplung bleiben eigenständige Effekte. D und E ändern Dauer und
Überlappung der Reize. Bei F sind der Zeitpunkt der Ausgabe und die
tatsächlichen Rechenschritte gemeinsam zu messen.

[token]: https://github.com/SirGator/Nerva-Token/tree/8ff013981cde
[runtime]: https://github.com/SirGator/NERVA/tree/af5616a043c9
[input]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/src/model.rs#L3710-L3779
[inference]: https://github.com/SirGator/NERVA/blob/af5616a043c9/src/runtime/iterative/execution.rs#L1521-L1539
[graph]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/examples/key_value_recall/edges.rs#L109-L128
[write]: https://github.com/SirGator/NERVA/blob/af5616a043c9/src/runtime/iterative/execution.rs#L753-L858
[read]: https://github.com/SirGator/NERVA/blob/af5616a043c9/src/runtime/iterative/execution.rs#L1374-L1404
[forward]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/src/model.rs#L1536-L1620
[config]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/src/model.rs#L4369-L4379
[prepare]: https://github.com/SirGator/NERVA/blob/af5616a043c9/src/runtime/iterative/execution.rs#L1698-L1707
[restart]: https://github.com/SirGator/NERVA/blob/af5616a043c9/src/runtime/iterative/state.rs#L67-L72
[reset]: https://github.com/SirGator/NERVA/blob/af5616a043c9/src/runtime/iterative/execution.rs#L1160-L1174
[clear]: https://github.com/SirGator/NERVA/blob/af5616a043c9/src/runtime/iterative/execution.rs#L704-L738
[replay]: https://github.com/SirGator/NERVA/blob/af5616a043c9/src/runtime/iterative/execution.rs#L620-L670
[spawn]: https://github.com/SirGator/NERVA/blob/af5616a043c9/src/runtime/iterative/execution.rs#L469-L540
[construct]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/src/model.rs#L592-L684
[halt]: https://github.com/SirGator/NERVA/blob/af5616a043c9/src/runtime/iterative/halting.rs#L153-L198
[generation]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/src/generation.rs#L5-L15
[sampling]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/src/generation.rs#L331-L350
[context]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/src/model.rs#L469-L483
[session]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/src/model/declarative.rs#L321-L392
[mechanism]: https://github.com/SirGator/NERVA/blob/af5616a043c9/src/framework/mechanism/iterative_graph.rs#L250-L278
[batch]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/src/model.rs#L1908-L1921
[accumulate]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/src/model.rs#L2883-L2936
[backward]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/src/model.rs#L3350-L3387
[windows]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/src/model.rs#L2018-L2055
[prefix]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/examples/key_value_recall/edge_stream.rs#L201-L250
[live]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/examples/key_value_recall/edge_continuous.rs#L16-L63
[queries]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/examples/key_value_recall/edges.rs#L161-L208
[ridge]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/examples/key_value_recall/edge_readout.rs#L56-L133
[branches]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/examples/key_value_recall/edge_revision.rs#L83-L134
[forecast]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/examples/key_value_recall/edge_prediction.rs#L107-L184
[credit]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/examples/key_value_recall/edge_attribution.rs#L142-L191
[books]: https://github.com/SirGator/Nerva-Token/blob/8ff013981cde/examples/train_text/intrinsic_trace.rs#L58-L110
[step]: https://github.com/SirGator/NERVA/blob/af5616a043c9/src/runtime/iterative/execution.rs#L1191-L1219
