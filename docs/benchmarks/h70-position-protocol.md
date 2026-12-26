# H70-M · Ergänzende Positionskontrolle

Diese Analyse ist **explorativ**. Sie entstand nach Sichtung der
[Rangquoten](h70-novelty.tsv) zum [ursprünglichen Plan](h70-novelty-protocol.md).
Die dortige Korrekturquote für Pattern wechselt von 1,94 % auf 83,73 %
bei 64 gemischten Fülltokens. Das spätere Werttoken kam im Korrekturfall
als zweiter Wert vor, bei Bestätigung als erster. Seine Position könnte
daher den Unterschied erklären.

Wir behalten Graphen, 144 Permutationen, Füller und die passive
Beobachtung unverändert. Das Ende ist immer $(m,z)$, Füllfolge, $(k,v)$.
Die ersten zwei Paare variieren unabhängig die Ausgangspositionen von
$k$ und $v$. Jeder Eintrag $S_{ij}$ ist der Score beim letzten Wert.

| Ausgangsposition von $k$ | $v$ zuerst | $v$ als zweiter Wert |
|---|---|---|
| Erste | $S_{11}$ mit $(k,v),(l,w)$ | $S_{12}$ mit $(k,w),(l,v)$ |
| Zweite | $S_{21}$ mit $(l,v),(k,w)$ | $S_{22}$ mit $(l,w),(k,v)$ |

Wir berichten die gepaarten Rangquoten und mittleren Differenzen
für $S_{12}-S_{11}$ (bereits gemessen), $S_{21}-S_{22}$ (vertauscht)
und den Kontrast

$$C=\tfrac12\big[(S_{12}-S_{11})+(S_{21}-S_{22})\big].$$

Additive Effekte der Zeile und Spalte fallen aus $C$ heraus. Ein
positives $C$ kann auch eine Wechselwirkung der Positionen anzeigen.
Eine Umkehrung allein durch die Position wäre ein Warnsignal für
den Einsatz der Regel. Wir wählen keine neue Schwelle und ändern
keine der zuvor festgelegten Entscheidungen.
