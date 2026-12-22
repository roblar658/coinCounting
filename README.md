# Swedish Coin Counter (v5) — Python 3 Solution & ML Training Pipeline

Selvforsynt Python 3-løsning (kun standardbiblioteket) for å beregne totalverdien av svenske mynter (1, 5 og 10 SEK) i 1000×1000 JPEG-bilder, med tilhørende offline trenings- og evalueringspipeline.

## Hurtigstart (`solution.py` — null eksterne avhengigheter)

```bash
python3 solution.py < sampleimages/group-6.in
```

For å kjøre hele offline trenings-, validerings- og evalueringspipelinen på nytt:

```bash
python3 run_pipeline.py --samples path/to/sampleimages --data ./data
```

## Image of typical scenario


<img width="1000" height="1000" alt="image" src="https://github.com/user-attachments/assets/c38fb485-866e-45f3-aff5-addd5bd78422" />

## Endringer i v5 (målrettet mot Gruppe 6 uten regresjon på Gruppe 1–5)

1. **Ren indre kjerneklassifisering først (`_CORE_OFFS`, $r \le 12.2$):**
   - På 5 SEK-mynter har ytterranden ($r \in [13, 15]$) en mørkere gul-oransje tone som ligger nær 10 SEK.
   - Steg 7 klassifiserer nå utelukkende på det rene kjerneområdet ($r \le 12.2$) utenfor overliggende naboer før den eventuelt utvider til $r \le 14.8$ eller $r \le 16.0$ for smale halvmåner.
2. **Tredje ringprofil for 5 SEK (`(15.6, 17.6)`) og tilsvarende Hough-avstemming (`r = -17.5`):**
   - Matcher 5-kronens litt strammere ytterrand sammen med eksisterende profiler for 1 SEK `(16.3, 18.3)` og 10 SEK `(15.8, 18.1)`.
3. **Krominans-kantforsterkning (`|ΔCb| + |ΔCr|`) i buescoring og z-rekkefølge-grafen:**
   - Når 5 SEK og 1/10 SEK overlapper med svakere luminanskontrast, bruker både `score_cand` og `overlap_rim_score` krominanshoppet over kanten til å avgjøre nøyaktig hvilken mynt som ligger øverst — samtidig som den strenge `claimed_rim`-markeringen fra v4 beholdes (null økning i falske positiver).
4. **Rene mal-radier i syntetisk datagenerering (`dataset_builder.py`):**
   - Bruker eksakte myntradier (`36.5 / 36.8 / 37.0 px`) i stedet for `38.0 px`, slik at hvite bakgrunns-haloer ikke limes over nabomynter under trening og validering.
5. **Beholder alle v4-forbedringene:**
   - Retningsbestemt ytterkant-markering, Hough-vektet skrellingsprioritet, adaptiv tett-overlapp-verifisering, Steg 5b leave-one-out redudans-pruning, solid-disk invariant (`fg_fill >= 0.985`) og ren Python 3 JPEG-dekoder (4:2:0, 4:2:2, 4:4:4 og DRI/RST).
