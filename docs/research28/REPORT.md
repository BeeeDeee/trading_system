# Výzkum 28 – Volume imbalance a order flow v kryptu: výsledek

2026-12-29 · pre-registrace v1.0 · 66 variant v 10 rodinách · holdout otevřen jednou (commit `13b90f2bc`, otisk
metodiky `42ca8103…`), bez pádu a bez opakování.

## Verdikt

**Zamítnuto, všech 10 rodin.** Vývojová brána vyřadila 5 rodin, holdout zamítl zbylých 5. Nejvíc splnila `XS_02`,
2 kritéria ze 7. Forward test se podle §11 nespouští.

| Kritérium (§8) | FMOM_07 | ABS_08 | XS_02 | FLOI_01 | OBI_04 |
|---|---|---|---|---|---|
| Sharpe vývoj → **holdout** | 1,26 → **−0,04** | 0,39 → **−0,60** | 1,18 → **0,32** | 1,19 → **0,10** | 1,16 → **−2,65** |
| 1. Průměrný čistý obchod, 90% CI (bps) | −0,5 [−10,9; 9,7] ✗ | −18,6 [−40,6; 4,5] ✗ | denně 2,3 [−3,6; 8,3] ✗ | 1,4 [−10,9; 14,3] ✗ | −75,2 [−107,0; −44,4] ✗ |
| 2. p proti náhodným vstupům (Holm, nejmenší p musí být ≤ 0,01) | 0,022 ✗ | 0,70 ✗ | 0,033 ✗ | 0,32 ✗ | 0,97 ✗ |
| 3. Sharpe, náklady ×2 | −0,98 ✗ | −0,86 ✗ | −0,21 ✗ | −0,58 ✗ | −3,00 ✗ |
| 4. Sharpe, zpožděné plnění | −0,05 ✗ | −0,57 ✗ | 0,06 ✓ | 0,04 ✓ | −2,70 ✗ |
| 5. Sharpe v půlkách | 0,20 / −0,30 ✗ | −0,36 / −0,88 ✗ | 0,71 / −0,13 ✗ | 0,64 / −0,38 ✗ | −2,16 / −3,24 ✗ |
| 6. Alfa proti cenovému dvojčeti, p | 0,45 ✗ | 0,94 ✗ | 0,18 ✗ | 0,66 ✗ | 1,00 ✗ |
| 7. Šířka | BTC −6 / ETH +5 bps ✗ | −1,01 bez XRP ✗ | 0,12 bez ZEC ✓ | −0,25 bez ETH ✗ | −2,51 ✗ |
| Obchodů / propad | 1 084 / 25 % | 957 / 19 % | 457 obměn / 48 % | 1 003 / 14 % | 546 / 84 % |
| **Splněno** | **0 ze 7** | **0 ze 7** | **2 ze 7** | **1 ze 7** | **0 ze 7** |

DSR (N = 66 i 146) je u všech prakticky nula. Držení BTC/ETH 50/50 mělo ve stejných oknech Sharpe 0,91 (blok A),
0,59 (B) a 1,39 (C).

## Co z toho plyne

**1. Tok nese slabou hrubou informaci, ale menší než náklady.** `FMOM_07` vydělala na holdoutu hrubě 14 bps
na nominál a `FLOI_01` 17 bps, kolo stojí 15 bps plus funding. Hrubý Sharpe má na holdoutu kladný 43 ze 66 variant, čistý 24
a při dvojnásobných nákladech 16. Stejný obraz jako arena5m a výzkumy 15, 16 a 23.

**2. Tok nepřidává nic spolehlivého nad cenu.** Cenové dvojče porazilo na holdoutu 24 ze 66 variant, méně než polovina.
U žádného z pěti pravidel není alfa proti dvojčeti průkazná a `FLOI_01` má horší Sharpe než její dvojče (0,10 proti 0,57).

**3. Nerovnováha knihy mění znaménko.** V letech 2025–26 cena šla s převahou v knize, v letech 2023–24 proti ní:
všech 7 variant OBI je na holdoutu záporných, 6 z nich pod −1,8. Data jsem zkontroloval (strany knihy sedí ve všech letech).
Obrácené pravidlo by na 2023–24 vydělalo, ale na 2025–26 ne, takže to není použitelná strategie, jen nestabilní vztah.

**4. Klasické vzory z order-flow obchodování nefungují.** Divergence CVD, stacked imbalances a vstupy s pasivní stranou při
absorpci jsou po nákladech převážně záporné ve vývoji i na holdoutu.

**5. Kratší držení je nejhorší.** `FMOM_01` a `STACK_01` (4 h) mají na holdoutu Sharpe −4,5 a −4,1.

## Hlášení, ne důkaz

Nejlepší varianty na holdoutu jsou `SPOT_05` (0,95), `SLOW_04` (0,84), `SLOW_05` (0,74), `BRK_04` (0,67) a `BRK_05` (0,65).
Jsou to nejlepší z 66 až po pohledu na holdout, `SPOT_05` a `SLOW_04` jsou jen long v rostoucím trhu a dvojčata BRK (0,85 a 0,75)
jsou lepší než samy varianty. **Nic z toho není kandidát.** SLOW a BRK jsou v podstatě trend, který už pokrývá proud TF_C
ve výzkumu 27.

Pořadí variant bloku A mezi vývojem a holdoutem koreluje 0,63. Táhnou to hlavně varianty, které konzistentně prodělávají na nákladech.

## Omezení

- **Síla testu:** pravdivý čistý Sharpe 0,5 by holdout zamítl asi ve třech čtvrtinách případů (§9). U XS_02 a FLOI_01 tedy nelze
  vyloučit malý edge, jen edge dost silný na taker obchodování.
- **B_RND se stejným měsícem je pro průrazy příliš přísná** (log 2026-12-29). BRK_05 by i bez ní neporazila své dvojče na
  holdoutu. Příští studie mají použít kruhový posun.
- **Netestováno:** maker plnění, footprint po cenových hladinách (tick data), horizonty pod 4 h, jiné burzy.

## Co dál

Blok order flow na Binance perpech s taker plněním se uzavírá. Další prahy nebo okna na stejných datech by byly jen další
pokusy na spotřebovaném holdoutu. Smysl by mělo jen něco strukturálně jiného: maker plnění s vlastním záznamem knihy.
