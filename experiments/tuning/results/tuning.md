# Hyperparameter tuning of the TIGER variants

Seed 2024, lr ∈ {0.001, 0.003} × weight decay ∈ {0.0, 0.05}; cells are best validation NDCG@10 (best epoch). **Bold** = chosen setting. The default (lr 0.003, wd 0.05) is the Table 1 TIGER configuration. † best epoch ≥ 140 of 150 (may not have converged).

## TIGER-atomic

| Dataset | lr 0.001, wd 0.0 | lr 0.001, wd 0.05 | lr 0.003, wd 0.0 | lr 0.003, wd 0.05 | chosen | Δ val vs default |
|---|---|---|---|---|---|---|
| Sports | .0131 (150†) | .0240 (66) | .0143 (100) | **.0244 (34)** | lr 0.003, wd 0.05 | .0000 |
| Beauty | .0337 (142†) | **.0504 (48)** | .0297 (108) | .0482 (46) | lr 0.001, wd 0.05 | .0022 |
| Science | .0158 (136) | **.0223 (48)** | .0174 (108) | .0221 (26) | lr 0.001, wd 0.05 | .0002 |
| Music | .0202 (140†) | **.0313 (36)** | .0244 (128) | .0306 (22) | lr 0.001, wd 0.05 | .0007 |
| Office | .0122 (136) | .0226 (24) | .0152 (140†) | **.0229 (48)** | lr 0.003, wd 0.05 | .0000 |
| Steam | .1741 (68) | **.1787 (28)** | .0778 (2) | .1742 (72) | lr 0.001, wd 0.05 | .0045 |
| Yelp | .0160 (106) | **.0264 (78)** | .0176 (120) | .0254 (72) | lr 0.001, wd 0.05 | .0010 |

## TIGER-opq

| Dataset | lr 0.001, wd 0.0 | lr 0.001, wd 0.05 | lr 0.003, wd 0.0 | lr 0.003, wd 0.05 | chosen | Δ val vs default |
|---|---|---|---|---|---|---|
| Beauty | .0363 (144†) | .0504 (62) | .0188 (14) | **.0524 (90)** | lr 0.003, wd 0.05 | .0000 |
| Sports | .0203 (140†) | .0304 (82) | .0109 (6) | **.0325 (118)** | lr 0.003, wd 0.05 | .0000 |
| Yelp | .0164 (38) | **.0253 (74)** | .0171 (98) | .0249 (122) | lr 0.001, wd 0.05 | .0003 |
| Steam | .1022 (144†) | **.1756 (70)** | .0850 (140†) | .1756 (114) | lr 0.001, wd 0.05 | .0000 |

## TIGER

| Dataset | lr 0.001, wd 0.0 | lr 0.001, wd 0.05 | lr 0.003, wd 0.0 | lr 0.003, wd 0.05 | chosen | Δ val vs default |
|---|---|---|---|---|---|---|
| Beauty | .0467 (104) | .0512 (48) | .0210 (10) | **.0528 (82)** | lr 0.003, wd 0.05 | .0000 |
| Sports | .0211 (128) | .0300 (90) | .0194 (136) | **.0316 (104)** | lr 0.003, wd 0.05 | .0000 |
| Yelp | .0197 (130) | .0256 (90) | .0182 (114) | **.0258 (108)** | lr 0.003, wd 0.05 | .0000 |
| Steam | .1033 (144†) | .1760 (78) | .0800 (150†) | **.1775 (124)** | lr 0.003, wd 0.05 | .0000 |

## TIGER-dec

| Dataset | lr 0.001, wd 0.0 | lr 0.001, wd 0.05 | lr 0.003, wd 0.0 | lr 0.003, wd 0.05 | chosen | Δ val vs default |
|---|---|---|---|---|---|---|
| Beauty | .0439 (30) | **.0447 (30)** | .0442 (30) | .0441 (30) | lr 0.001, wd 0.05 | .0006 |
| Sports | .0237 (18) | .0238 (22) | **.0240 (26)** | .0237 (36) | lr 0.003, wd 0.0 | .0003 |
| Yelp | **.0252 (30)** | .0244 (30) | .0250 (30) | .0250 (76) | lr 0.001, wd 0.0 | .0002 |
| Steam | .1694 (24) | .1695 (44) | .1699 (30) | **.1721 (76)** | lr 0.003, wd 0.05 | .0000 |

Not tuned (most frequent choice): Science → lr 0.003, wd 0.05, Music → lr 0.003, wd 0.05

## Tuned vs default setting (test, mean over the same seeds)

Default = lr 0.003, wd 0.05 (the original runs). Δ = tuned − default; wins = seeds where tuned is higher.

### TIGER-atomic

| Dataset | chosen | n | N@10 default → tuned (Δ, wins) | Mem. default → tuned | Gen. default → tuned (Δ, wins) |
|---|---|---|---|---|---|
| Sports | default kept | | unchanged | unchanged | unchanged |
| Beauty | lr 0.001, wd 0.05 | 5 | .0326 → .0357 (+.0031, 5/5) | .2199 → .2473 (+.0273) | .0168 → .0178 (+.0010, 4/5) |
| Science | lr 0.001, wd 0.05 | 5 | .0170 → .0166 (-.0004, 2/5) | .1360 → .1332 (-.0028) | .0137 → .0134 (-.0003, 2/5) |
| Music | lr 0.001, wd 0.05 | 5 | .0267 → .0261 (-.0005, 1/5) | .1591 → .1528 (-.0062) | .0175 → .0174 (-.0001, 1/5) |
| Office | default kept | | unchanged | unchanged | unchanged |
| Steam | lr 0.001, wd 0.05 | 5 | .1507 → .1571 (+.0065, 5/5) | .3804 → .3963 (+.0159) | .0134 → .0143 (+.0008, 5/5) |
| Yelp | lr 0.001, wd 0.05 | 5 | .0204 → .0217 (+.0013, 5/5) | .1266 → .1327 (+.0061) | .0163 → .0174 (+.0011, 5/5) |

### TIGER-opq

| Dataset | chosen | n | N@10 default → tuned (Δ, wins) | Mem. default → tuned | Gen. default → tuned (Δ, wins) |
|---|---|---|---|---|---|
| Beauty | default kept | | unchanged | unchanged | unchanged |
| Sports | default kept | | unchanged | unchanged | unchanged |
| Yelp | lr 0.001, wd 0.05 | 1 | .0234 → .0224 (-.0010, 0/1) | .1252 → .1166 (-.0086) | .0196 → .0189 (-.0006, 0/1) |
| Steam | lr 0.001, wd 0.05 | 1 | .1535 → .1526 (-.0009, 0/1) | .3849 → .3847 (-.0001) | .0153 → .0140 (-.0013, 0/1) |

### TIGER

| Dataset | chosen | n | N@10 default → tuned (Δ, wins) | Mem. default → tuned | Gen. default → tuned (Δ, wins) |
|---|---|---|---|---|---|
| Beauty | default kept | | unchanged | unchanged | unchanged |
| Sports | default kept | | unchanged | unchanged | unchanged |
| Yelp | default kept | | unchanged | unchanged | unchanged |
| Steam | default kept | | unchanged | unchanged | unchanged |

### TIGER-dec

| Dataset | chosen | n | N@10 default → tuned (Δ, wins) | Mem. default → tuned | Gen. default → tuned (Δ, wins) |
|---|---|---|---|---|---|
| Sports | lr 0.003, wd 0.0 | 1 | .0167 → .0178 (+.0011, 1/1) | .1101 → .1194 (+.0093) | .0130 → .0137 (+.0007, 1/1) |
| Beauty | lr 0.001, wd 0.05 | 1 | .0318 → .0311 (-.0007, 0/1) | .1943 → .2047 (+.0104) | .0185 → .0165 (-.0019, 0/1) |
| Science | default kept | | unchanged | unchanged | unchanged |
| Music | default kept | | unchanged | unchanged | unchanged |
| Steam | default kept | | unchanged | unchanged | unchanged |
| Yelp | lr 0.001, wd 0.0 | 1 | .0212 → .0224 (+.0012, 1/1) | .1151 → .1328 (+.0177) | .0177 → .0182 (+.0005, 1/1) |

## Runs still missing

16: TIGER-opq Yelp seed 2025 (lr 0.001, wd 0.05), TIGER-opq Yelp seed 2026 (lr 0.001, wd 0.05), TIGER-opq Steam seed 2025 (lr 0.001, wd 0.05), TIGER-opq Steam seed 2026 (lr 0.001, wd 0.05), TIGER-dec Sports seed 2025 (lr 0.003, wd 0.0), TIGER-dec Sports seed 2026 (lr 0.003, wd 0.0), TIGER-dec Sports seed 2027 (lr 0.003, wd 0.0), TIGER-dec Sports seed 2028 (lr 0.003, wd 0.0), TIGER-dec Beauty seed 2025 (lr 0.001, wd 0.05), TIGER-dec Beauty seed 2026 (lr 0.001, wd 0.05), TIGER-dec Beauty seed 2027 (lr 0.001, wd 0.05), TIGER-dec Beauty seed 2028 (lr 0.001, wd 0.05), TIGER-dec Yelp seed 2025 (lr 0.001, wd 0.0), TIGER-dec Yelp seed 2026 (lr 0.001, wd 0.0), TIGER-dec Yelp seed 2027 (lr 0.001, wd 0.0), TIGER-dec Yelp seed 2028 (lr 0.001, wd 0.0)

## Reports with the tuned runs

- final/TIGER-atomic/atomic.md
