# ATTRIBUTION. This estimator is our own work built on the organisers' public reference implementation
# mlp_cumulant_propagation (https://github.com/alignment-research-center/mlp_cumulant_propagation), whose factored
# K=3 cumulant propagation it extends. That code is distributed under the following licence:
#
# MIT License
#
# Copyright (c) 2026 Alignment Research Center
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# The BaseEstimator interface comes from the challenge starter kit (MIT License, Copyright (c) 2026 AIcrowd).
# Two ideas are credited to 504aldo (whest-p2-cumulant-k3, MIT, forum topic 18218), no code reused: the regenerated
# kappa4 core G_off = lambda_l C_off (their F68) and the per-network adaptive lambda (their F75).

"""wick_k3s v10t + MM: the exact core's mean outer product beta_l mu mu' (K389 fixed median table, MLPs 0-3) added to the
regen core, h-space off-diagonal; transported it is beta m m' plus -beta mu^2 folded into e; its FEED is one rank-1 CP item.
wick_k3s v8: v7 with NOAGE 3 and the layer-0 covariance as an aliased gram (C = I).
wick_k3s v7 (chunked): products capped at 10240 columns / inner width for peak memory.\nwick_k3s v7: v6 at Strassen depth 5 (depth 6 failed on the grader).
wick_k3s v6: v5 + no aging in the last NOAGE layers + aging products padded to a multiple of 32 (Strassen) with an aliased Gram.
wick_k3s v5: v4 at Strassen depth 6.
wick_k3s v4: v3 with the Winograd stacks and output quadrants written in place (_bsm2).
wick_k3s v3: v2 (kit/wick_k3s2.py: the organisers' factored K=3 AUGMENT with a
regenerated kappa4 core, flopscope only) with an optional MIDDLE tier.

Tiers: YOUNG dense birth blocks (role-major, one transport and one read matmul);
then MID blocks on a MIDDLE basis of rank MRANK (its own incremental basis: MINC new
directions per aging-in, energy tracked as a Gram, FIFO); then the OLD tier on a
rank-ORANK basis (v2's). A block leaving the middle tier re-projects into the old
basis in COEFFICIENT space (the ORANK x MRANK map U0' U1), never re-expanded, and the
old tier's incremental update absorbs it there. Each basis tier is one transport
(U <- W' U, QR) and one expand/contract read per layer. MID = 0 is exactly v2.

Pair component c: alpha Sym(a b b) + beta Sym(b a a) + delta Sym(a a a)
+ Sym(x a a) + Sym(a b y); x = columns of G @ H, y = columns of S @ K.
Numpy twin of the step: k366_aug.aug_chain(feed_mode="residual", legs_mode="absorb",
absorb_rank=4, absorb_w2_floor=0.0, absorb_probe="cos").
"""
from __future__ import annotations

import math

import flopscope as flops
import flopscope.numpy as fnp
from whestbench import BaseEstimator, SetupContext
from whestbench.domain import MLP

RRES = 3     # residual rank (k364_rres: 16 is +1.2%); +1 column carries the FEED
K972 = int(__import__('os').environ.get('K972', '2')); _K972E = K972   # K976: env value, applied only at depth <= 16   # K972 (10-14): mean-field r part of the kappa4 -> kappa3 feed added to the FEED row (k972/RESULT.md; 0 = bit-identical)
K972S = float(__import__('os').environ.get('K972S', '1.0'))   # K972: strength of the added r-part row (1.0 = first-order physics)
_K972D = None; _K972L = 3; _K972S = {}; _K972B = set(); _K972KOFF = set(); _K972FOFF = set()   # K972 research hooks (k972/run_dump.py sets them; off = bit-identical)
class _K972Stop(Exception):
    pass
YOUNG = 6     # dense birth layers kept young
ORANK = 256   # old-tier basis rank
GRADR = 192   # K669R: rank of the aged blocks older than the newest GRADK in the old-tier read (0 = off)
GRADK = 3
OLDS = 1.025  # K491: old-tier read scale (rank-256 truncation drops always-positive squared terms; held-out MSE -1.36%)
OINC = 96    # directions added per aging-in
MID = 0        # middle-tier blocks (0: no middle tier, exactly v2)
MRANK = 512    # middle-tier basis rank
MINC = 128     # middle-tier directions added per aging-in
GRAMSUB = 1    # remove a block's energy from the middle Gram when it leaves
OLDCOMB = 1    # old tier: one combined coefficient rotation per layer (v2: two)
COEFMM = 1   # K460 knob; coefficient rotations of the A/B legs through Strassen (v2: plain)
NOAGE = 4     # last layers that keep every block young (no aging)
PROJTAIL = 2  # K475: least-squares projection ageing in the first PROJTAIL no-age tail layers
_K690S = {8: 'P', 10: 'P', 13: 'N'}   # K690: ageing schedule per li+1, P projection (no basis update), N none, F full
_K690NP = {9, 11}; _LI690 = [0]   # K690: the full absorbs at these li+1 skip the power step
K690K0 = 256   # K690: new directions drawn at the FIRST absorb (OINC elsewhere)
MERGESY = 1   # K488: the covariance and kappa4-input symmetric sandwiches share one batched Morton call
FOLDRD = 1   # K486: all (2,1) read terms (young, old tier, MM) as one product
FOLDGS = 1   # K485: W^T [G S | Gm Um] folded into the young transport product
FOLDCW = 1   # K484: C W folded into the young transport product (as W^T C)
FOLDOT = 1   # K482: the old-tier transport folded into the young transport product
EARLYAGE = 1  # K475: the ageing block is projected before its transport, the basis carries it
NOQRTAIL = 1  # K475: old-tier transport without QR/rotation where no block ages in
PAD = 1        # aging: pad block width to a multiple of 32 so its products take Strassen
LEVY = 6   # K458 knob; v9: young transport and young read only (their products are 1024 x 1024 x N, N a multiple of 64)
LEV = 6   # K456b knob; Strassen depth ceiling (v7: back to 5; depth 6 FAILED on the grader, 331934)
LEAF = 6   # smallest Strassen leaf edge (K457 knob)
ARANK = 0     # rank of the extra legs kept exact as slots; the rest folds into b
W_VAR = 2.0    # He init metric E[W'W] = 2 I (dataset README): the avg metric gamma
W2TINY = 1e-30   # a neuron with w2 below this has every extra leg zero in float32
PNMET = 1   # per-neuron metric ||W[:, i]||^2 instead of gamma = W_VAR
LAMN = 1024.0    # width the lambda table was fitted at; lam scales as LAMN / n
# regen lambda per layer at width 1024: 0.5 x the mean n=512 organisers' oracle,
# scale 1.0 fitted by final MSE on real 1024-wide MLPs (k366_lamfit)
LAM = (0.015093333333333334, 0.012905, 0.011068333333333333, 0.010801666666666666,
       0.010674999999999999, 0.010528333333333334, 0.01031, 0.009788333333333333,
       0.009466666666666667, 0.008956666666666667, 0.008778333333333332, 0.008190000000000001,
       0.007771666666666666, 0.007428333333333333, 0.0072833333333333335, 0.00697)
_ISQ2PI = 1.0 / math.sqrt(2.0 * math.pi)
MMBETA = (3.0249433798617905e-05, 3.6734117581143726e-05, 4.7451004316973025e-05, 4.7362086975400486e-05, 4.58430311558573e-05, 4.690150905326908e-05, 4.9411801396523136e-05, 4.300642515535919e-05, 4.4100115048864507e-05, 4.656357470089398e-05, 4.3696281437165805e-05, 4.681268899310114e-05, 4.959347250990959e-05, 4.992929608845539e-05, 4.956618900476642e-05, 5.3229666317052696e-05)
f32 = fnp.float32


KDA = (1.0, 0.19825651017846022, 0.3323360874566964, 0.3944107534193943, 0.5346337050316926, 0.5605478843118941, 0.5853419730532273, 0.6113701587480275, 0.6182833041340782, 0.6570392886442357, 0.6938385937165186, 0.6742123909385722, 0.759187994063897, 0.7502309179920899, 0.747804534671556, 1.0)   # K511 per-layer weight on the regen kurtosis
KDB = (0.0, 0.11652717942194786, 0.07237846045276061, 0.046092567132582814, 0.024342162036957306, 0.017045184645956262, 0.017553132954006945, 0.01369831037334626, 0.011121648415553069, 0.008409459735751293, 0.006265861977867595, 0.006897180337130594, 0.004237401654873724, 0.004235328389325004, 0.003980418277552507, 0.0)   # K511 per-layer weight on 3 sum_c S_ic^2 / v_c
XROUTE = 1   # K545: read against the transport inputs, S = X_h W
K3CC = 1.0   # K540/K545: age-1 kappa3 x C born kappa4 from the X-route's mixed slice
K1011 = int(__import__('os').environ.get('K1011', '1'))   # K1011 (10-16): kappa4 stars of the aged blocks in the old tier's reads (0 = parent)
K1011D = float(__import__('os').environ.get('K1011D', '1.0'))   # K1011: scale of the aged blocks' diagonal star sums
K1011F = float(__import__('os').environ.get('K1011F', '0.0'))   # K1011: scale of the aged blocks' (3,1) fold
K546OSTAR = {'*': 0.0, 6: -0.17164005498542784, 7: -0.17164005498542784, 8: -0.17164005498542784, 9: -0.17164005498542784, 10: -0.17164005498542784, 11: 0.14210218363541346, 12: 0.14210218363541346, 13: 0.14210218363541346, 14: 0.14210218363541346, 15: 0.2983693314926676}   # K1011: per-layer multiplier of K1011D (knob family 'ostar')
_K1011C = [None, None]   # K1011: (fold row factor, fold weights, diagonal weights) for this layer; the diagonal sums
K546K908 = {'*': 1.0, 1: 1.340753336567433, 2: 1.340753336567433, 3: 1.340753336567433, 4: 1.340753336567433, 5: 1.340753336567433, 6: 1.1316214393339608, 7: 1.1316214393339608, 8: 1.1316214393339608, 9: 1.1316214393339608, 10: 1.1316214393339608, 11: 0.9635519827957261, 12: 0.9635519827957261, 13: 0.9635519827957261, 14: 0.9635519827957261}   # K1012: per-layer multiplier of K908 (knob family 'k908l')
K546K924 = {'*': 1.0, 1: 1.3639655543148095, 2: 1.3639655543148095, 3: 1.3639655543148095, 4: 1.3639655543148095, 5: 1.3639655543148095, 6: 1.5374173971324938, 7: 1.5374173971324938, 8: 1.5374173971324938, 9: 1.5374173971324938, 10: 1.5374173971324938, 11: 1.4772017830121011, 12: 1.4772017830121011, 13: 1.4772017830121011, 14: 1.4772017830121011}   # K1012: per-layer multiplier of K924 (knob family 'k924l')
K546VK20 = {'*': 0.0, 1: 6.015420855635955e-06, 2: 6.015420855635955e-06, 3: 6.015420855635955e-06, 4: 6.015420855635955e-06, 5: 6.015420855635955e-06, 6: -1.2880795885770415e-05, 7: -1.2880795885770415e-05, 8: -1.2880795885770415e-05, 9: -1.2880795885770415e-05, 10: -1.2880795885770415e-05, 11: -2.0454870167650413e-05, 12: -2.0454870167650413e-05, 13: -2.0454870167650413e-05, 14: -2.0454870167650413e-05}   # K1020: kink-row variance scale per layer (knob family 'vk20')
K546K420 = {'*': 0.0, 1: -0.10070931662673423, 2: -0.10070931662673423, 3: -0.10070931662673423, 4: -0.10070931662673423, 5: -0.10070931662673423, 6: 0.15983884886904304, 7: 0.15983884886904304, 8: 0.15983884886904304, 9: 0.15983884886904304, 10: 0.15983884886904304, 11: 0.17417978116638394, 12: 0.17417978116638394, 13: 0.17417978116638394, 14: 0.17417978116638394}   # K1020: kappa4 correction strength per layer (knob family 'k420')
_K1020C = {'g1': [0.008545909099035291, 3.704273363268634e-05, -0.0022043756329801142, -7.119371277394909e-06, -0.484226247154278, -0.002352850588190729, 0.07318277565068501, 20.75645568968078, 0.04590589156049285, -344.8164010809455, -0.0010749436983378152, -0.003906650509041754, 0.00047775275984047864, 0.012848458704630004, -0.6398706467721945, -0.007318637624624003, 1.8209540156242724e-05, 0.19925390686012842], 'g2': [0.023447689287152882, 0.00038145337291594484, -0.0073895362081786145, -1.2762892328178324e-05, -0.08532615192723944, -0.015072038510528265, 0.15658561658730982, -9.669939050277344, 0.17876060868356122, 62.7755004429656, -0.005191204319153428, 0.007291120640545184, 0.0002535794113042454, 0.08445037806797671, -0.9762567264440799, -0.029555152682700328, -6.269092479141274e-05, 0.5852751023558527], 'g3': [0.027151324604428328, 0.0003083767371333742, -0.008121484541173845, -5.851148264274938e-06, -0.20275650414931135, -0.010936405906468407, 0.12395469235729767, -3.750994126929306, 0.07430945913413348, 21.506964346560295, -0.00014575468502712292, 0.03598767735645861, 5.1015860446273855e-05, 0.043530280173121466, -1.522669643306864, -0.0316481508891582, -1.7342345059955362e-05, 0.4541400069066404]}   # K1020: k1010/k4fix.json closed-form coefficients per layer group
K546CORS = {'*': 1.0, 1: 0.8964708705995831, 2: 0.8964708705995831, 3: 0.8964708705995831, 4: 0.8964708705995831, 5: 0.8964708705995831, 6: 0.9858018286840767, 7: 0.9858018286840767, 8: 0.9858018286840767, 9: 0.9858018286840767, 10: 0.9858018286840767, 11: 0.9028847483385571, 12: 0.9028847483385571, 13: 0.9028847483385571, 14: 0.9028847483385571, 15: 0.8887605771341659}   # K1021 (10-16): per-layer scale of the whole learned mean correction (knob family 'cors'; 1.0 = parent)
K546K919S = {'*': 1.0, 1: 1.6338499710207532, 2: 1.6338499710207532, 3: 1.6338499710207532, 4: 1.6338499710207532, 5: 1.6338499710207532, 6: 1.1405192385520777, 7: 1.1405192385520777, 8: 1.1405192385520777, 9: 1.1405192385520777, 10: 1.1405192385520777, 11: 1.1924816425357223, 12: 1.1924816425357223, 13: 1.1924816425357223, 14: 1.1924816425357223, 15: 1.4449026275857038}   # K1021: per-layer scale of the K919 MLP correction alone (knob family 'k919s'; 1.0 = parent)
K1023 = int(__import__('os').environ.get('K1023', '1'))   # K1023 (10-17): absorb eigenpairs by eigh (0 = the parent's svd)
K908 = 0.8   # K908 (10-12): weight of the young kappa4 star (3,1) slice folded into the (2,1) read (0 = off, bit-identical)
K908L0 = 1   # K908 layers from
K908L1 = 14   # K908 layers to
K924 = 0.35   # K924 (10-12): the ReLU's kappa4 -> kappa3 feed folded into the young legs at the inherit, elementwise (0 = off, bit-identical)
K924L0 = 0   # K924 layers from
K924L1 = 15   # K924 layers to
K924TINY = 1e-3   # K924: hub columns with |al| <= K924TINY * max|al| get no update (the 3/al guard)
K940 = 0.0   # K940 (10-13; K912 of 10-12 ported and re-tested with the refit): Edgeworth dress of the young star vertex at birth by the centre's own k3, k4: w3 = E[relu'''] -> w3 + K940 (k3/6 E[relu^(6)] + k4/24 E[relu^(7)]) (0 = off, bit-identical)
K940G = 0.0   # K940: the same dress for the other two star families at birth: g2, g3 formed from E[f], E[f'], E[f''], E[f^2], each dressed by K940G (k3/6 E[X'''] + k4/24 E[X'''']) (0 = off, bit-identical)
K940X = 1.5   # K940: the rest of the first-order star coefficient under the regression closure z_a = beta_a X + noise: w3 += K940X (k3 (1.5 b4/v + 3 b2/v^2) + k4 (0.5 b5/v + 1.5 b3/v^2)); K940 1 + K940X 1 = kappa(f(z), X, X, X) / v^3 to first order less z's own kappa4 carried linearly (k4 b1/v^3, already in the transported stores) (0 = off, bit-identical)
K940L0 = 1   # K940: first layer dressed (layer 0 has k3 = k4 = 0 exactly, so 1 drops only round trips)
K943G2 = 0.0   # K943 (10-13): the rest of the first-order g2 star coefficient at birth (regression closure, as K940X for w3): g2 += K943G2 (2 k3 [b2 (1 - b1)/v - b0 b3/v + b0 (1 - b1)/v^2] + (2/3) k4 [b3 (1 - b1) - b0 b4]/v) (0 = off, bit-identical)
K943G3 = 2.0   # K943: the same for g3: g3 += K943G3 ((k3/v) (3 b0 (1 - b1) + 3 b0^2 b2 - 1.5 E[f^2] b2) - (k4/v) (E[f^2] - b0^2) b3 / 2) (0 = off, bit-identical)
K943D = 16   # K943: active only on nets with depth <= K943D
K940D = 16   # K940: active only on nets with depth <= K940D
K924B = 1   # K924: 1 = also cancel the be family's first-order cross term in the (A, B) shape, dB -= (be/al) dA
ST2C = 1.0   # K541: (2,1,1) born kappa4 term 6 sum g2 A^2 B^2
ST3C = 1.0   # K541: repeated-centre (3,1) term 4 sum g3 A^3 B
K4X = 0.9   # K541: scale on the chain k4 (incl. K511 and the star) where young blocks exist
STARC = 0.7   # K537: transported young-tier kappa4 star 4 sum_c w3_c A_jc B_jc^3 added to k4 (x this scale)
# K546: the K542 end-to-end knob fit, per layer; used only at n == 1024 and depth == 16 (_FIT), '*' elsewhere
K546LAMX = {'*': 1.0, 1: 1.3411789236871552, 2: 1.2901115514012307, 3: 1.276033453017204, 4: 1.2339644921307238, 5: 1.2955711078092433, 6: 1.248579232674354, 7: 1.2425403570970905, 8: 1.234584445201288, 9: 1.2031051838392335, 10: 1.2715466504294204, 11: 1.3309398463709106, 12: 1.3140896011690146, 13: 1.3661448311280613, 14: 1.5492670527520054}
K546BETAX = {'*': 1.0, 1: 0.3978668809942197, 2: 0.28756814145053416, 3: 0.23661345104046402, 4: 0.36064529711961807, 5: 0.5207293133823734, 6: 0.663102290658335, 7: 0.6057042253175352, 8: 0.6868697116171493, 9: 0.6911067913708656, 10: 0.5479097938023791, 11: 0.42205778563520857, 12: 0.5329308867501815, 13: 0.4610512467032658, 14: 0.22910438123049287}
K546OLDS = {'*': 1.025, 6: 0.9965493156938465, 7: 1.0022128643207187, 8: 0.9931331536378759, 9: 0.990465409680766, 10: 0.9968261882013045, 11: 1.0048448034253301, 12: 1.009308753155808, 13: 1.0088225747092845, 14: 1.0126684456383468, 15: 1.04247986929425}
K546K5C = {'*': 0.0, 1: -1.765738380877203, 2: -1.5049867578011158, 3: -1.2231263422281544, 4: -1.2390347086009603, 5: -1.5743130947879345, 6: -1.3686541697249235, 7: -1.4184807059763458, 8: -2.006869428793661, 9: -2.5774902437779983, 10: -2.572850207948251, 11: -1.4600765989519378, 12: -1.8692780133897076, 13: -1.4867583391638703, 14: -1.3274902464397966, 15: -3.219576795712731}
K546K3SQ = {'*': 0.0, 1: -0.09598774937965973, 2: -0.15819518520755071, 3: -0.16170524365725825, 4: -0.1782664686267984, 5: 0.007598663860008535, 6: 0.5967132239416457, 7: 0.7006877224126626, 8: 0.696969291210358, 9: 0.6508995069309538, 10: 0.6098817200492466, 11: 0.2395477245052787, 12: 0.10972498142571288, 13: 0.07347361281347395, 14: 0.023486097513498692, 15: -0.3172735471429826}
K546STARC = {'*': 0.7, 1: 1.2283824604353155, 2: 1.2348023869150135, 3: 1.2171495310181166, 4: 1.2260232434884362, 5: 1.1701236824547636, 6: 1.1019583736237537, 7: 1.00517727093164, 8: 0.9333813070057242, 9: 1.1183593566073065, 10: 1.1899477061270944, 11: 1.279754678173143, 12: 1.3354809794250604, 13: 1.2179934377645567, 14: 1.2808013499839064, 15: 1.1322055517200562}
K546ST2C = {'*': 1.0, 1: 1.1325044997055949, 2: 1.1424967583321628, 3: 1.1721388737853562, 4: 1.1892552862161363, 5: 1.2218526539856562, 6: 1.172914910544779, 7: 1.2105703727224555, 8: 1.2079950059226259, 9: 1.2201762056546803, 10: 1.237755287261725, 11: 1.320731562723736, 12: 1.3101407808288523, 13: 1.298728998156151, 14: 1.2403129708327942, 15: 0.8959123483538344}
K546K4X = {'*': 0.9, 1: 0.9083164626345632, 2: 0.9310873162198571, 3: 0.974455025097964, 4: 0.9880582029900417, 5: 0.9944252377349291, 6: 0.901097271907698, 7: 0.8975110310534138, 8: 0.9026613275127993, 9: 0.926659761467846, 10: 0.9224564033155518, 11: 0.8868915345375217, 12: 0.9062629435249463, 13: 0.9093798957686071, 14: 0.8863647027382554, 15: 0.9073255191417753}
K546ST3C = {'*': 1.0, 1: 0.16144338873532424, 2: 0.15800529616943645, 3: 0.21454456787769835, 4: 0.15625500805397582, 5: 0.19306919137284304, 6: 0.824758383799762, 7: 0.8750536850239475, 8: 0.8724187667418141, 9: 0.868313696766719, 10: 1.0020434206644144, 11: 1.075993520129448, 12: 1.1305275258577165, 13: 1.09389760595987, 14: 1.0884854930564105, 15: 0.9924066950181444}
K546K3CC = {'*': 1.0, 1: 0.5531259409451382, 2: 0.3792362653192708, 3: 0.5876036793644702, 4: 0.5181286352310228, 5: 0.5568771526892873, 6: 0.6909327910693923, 7: 0.6448064640629508, 8: 0.72415192030589, 9: 0.770709731218971, 10: 0.7099728374517819, 11: 0.6593729175958852, 12: 0.6554787612322489, 13: 0.6651679761245657, 14: 0.6844343466523727}
K546C31 = {'*': None, 1: (0.769503012409201, 0.4145165467740377, 0.3120015035427287), 2: (0.6510051616844024, 0.35395781477199806, 0.3054317436155205), 3: (0.7230943438526599, 0.2651475814706367, 0.2944063481993141), 4: (0.755475679421316, 0.04728929870424378, 0.3041135330997963), 5: (0.7083539224636249, 0.31800992904337866, 0.2995342621871667), 6: (0.5222345083972392, 1.204258218706801, 0.3017543422180385), 7: (0.5296853023831497, 1.1269711420901134, 0.30118919903712305), 8: (0.6140416437068169, 1.254219755866041, 0.29876354921814646), 9: (0.6028920239686979, 1.2886169439073372, 0.30104901822876523), 10: (0.4785912604550667, 1.5235709393869576, 0.3440190160762382), 11: (0.4549436683539466, 1.440635531886973, 0.25824348729899993), 12: (0.33946846308286105, 1.442808951686918, 0.30055422894739664), 13: (0.41507236685167626, 1.1655095332717267, 0.29882228193525523), 14: (0.3500701809715361, 1.4101363246357668, 0.3034811527161466)}
K546C22 = {'*': None, 1: (0.9660787393892433, 0.024177217897598177, -0.01938455524124216), 2: (0.9678142213188544, 0.05940556998026039, -0.014565542614479659), 3: (0.9693594002124609, 0.05977871757912029, -0.015050147380836747), 4: (0.9696119833301559, 0.07370845569272298, -0.014977567199777882), 5: (0.9737110898312942, 0.09402468107557858, -0.010592281766798588), 6: (0.9844286679435272, 0.34112491787460875, 0.005934480539414366), 7: (0.9880644098864962, 0.3035210784690527, 0.009072776835807624), 8: (0.9884794847987891, 0.30151739649581416, 0.009631337598721116), 9: (0.988763381916305, 0.3107340475527273, 0.009944079194013005), 10: (0.9931527690493317, 0.3228396311436823, 0.0076316382898822185), 11: (0.9657480516103353, 1.0764187040109428, -0.014835905395748207), 12: (0.9700255757996804, 1.0916824851510611, -0.01824726905724556), 13: (0.9711490028937525, 1.1025650409468193, -0.017302847879888835), 14: (0.9716495111095559, 1.1063508566696199, -0.016864361159446364)}
K546K3MU = {'*': 1.0, 1: 1.0095058904926602, 2: 1.0119118802744924, 3: 1.0146160103844137, 4: 1.0153916256349778, 5: 1.0148953437490824, 6: 1.0116724264731454, 7: 1.0108812455162666, 8: 1.0110374669748625, 9: 1.0095911340139623, 10: 1.008288203763801, 11: 0.9988333076946755, 12: 0.9976472943215225, 13: 0.9974096066103254, 14: 0.995662369091096, 15: 0.9863091912731334}
K546K4MU = {'*': 1.0, 1: 0.9254950567402638, 2: 0.9281487122851853, 3: 0.9310795305236514, 4: 0.9304583155013031, 5: 0.9368335201656222, 6: 0.965682057539927, 7: 0.971731820181559, 8: 0.9710052345598417, 9: 0.9716651447095765, 10: 0.9721829790483989, 11: 0.9413259000265762, 12: 0.939305605535612, 13: 0.9391343355880047, 14: 0.9415035818038456, 15: 0.9384969310971624}
K546K3P = {'*': 1.0, 1: 0.8882740850911088, 2: 0.894308103888624, 3: 0.9003205275280384, 4: 0.8754372914572544, 5: 0.885486957380652, 6: 0.8724133446227728, 7: 0.8692657010868878, 8: 0.8899224672173168, 9: 0.8808855873740618, 10: 0.8732850569239603, 11: 0.9335487965289478, 12: 0.916321970687737, 13: 0.9322896920927702, 14: 0.9177468145932389}
K546K4P = {'*': 1.0, 1: 0.7222038964449473, 2: 0.7049955873375646, 3: 0.6895048146828033, 4: 0.6920457120852059, 5: 0.7135805871521821, 6: 0.7363860032001512, 7: 0.7256440228336849, 8: 0.7097762831525569, 9: 0.7020541071479127, 10: 0.7637203267583057, 11: 0.867434726566169, 12: 0.8928491648079071, 13: 0.911266168048404, 14: 1.0221619089496052}
K546K3D = {'*': 1.0, 1: 1.2289015174704887, 2: 1.2501766294331533, 3: 1.213945063546983, 4: 1.1892794861914773, 5: 1.1891448531051574, 6: 1.1270103283460744, 7: 1.1272948199305255, 8: 1.1181533541559847, 9: 1.0890733788793716, 10: 1.1005838960956036, 11: 1.0142589879589772, 12: 1.013124604322834, 13: 1.010582762947915, 14: 1.0149587431641}
K546K4D = {'*': 1.0, 1: 1.103074805018236, 2: 1.103946191044764, 3: 1.1186669246558347, 4: 1.1319782089983885, 5: 1.1481698158275133, 6: 1.1009092507087743, 7: 1.0903342576440063, 8: 1.0843748991958266, 9: 1.0907018926018168, 10: 1.0769105991033883, 11: 0.8949480230134026, 12: 0.8675814616440148, 13: 0.8693660334548327, 14: 0.8718045740823045}   # K548: kappa3/kappa4 weights split by path (mean closure, power moments, covariance closure)
K546S21X = {'*': 1.0, 1: 0.9890734048953609, 2: 0.9864765922297822, 3: 0.9866987947193019, 4: 0.9873558679723562, 5: 0.9890707287384556, 6: 0.9943139053479949, 7: 0.995111226967545, 8: 0.9945129171445416, 9: 0.9951315340699424, 10: 0.9960163302775281, 11: 0.994871737606863, 12: 0.9954705893619099, 13: 0.9962484563624556, 14: 0.9955922307020921}
K546E3X = {'*': 1.0, 1: 1.0119352616693214, 2: 1.0239757275241537, 3: 1.040620280790894, 4: 1.0383041541443137, 5: 0.9833729136694531, 6: 0.9255570759369941, 7: 0.8687322183166365, 8: 0.8546129521622986, 9: 0.8620864956717386, 10: 0.8654512278789083, 11: 0.904681659933707, 12: 0.9278069259655771, 13: 0.9048952469924999, 14: 0.9818302015704197}
K546C12X = {'*': 1.0, 1: 0.9164477002426258, 2: 0.9035271981487367, 3: 0.8801658727015436, 4: 0.8738176400864235, 5: 0.8936189390038627, 6: 1.0000610955852467, 7: 0.980580519648545, 8: 0.990509965446005, 9: 1.0054475281022344, 10: 0.9906998712113413, 11: 0.8964372441323075, 12: 0.888712417994349, 13: 0.8919214604201672, 14: 0.8955534151598193}
K546VX = {'*': 1.0, 1: 0.9999742441680582, 2: 0.9999743615449824, 3: 0.9999744483147257, 4: 0.9999743938466007, 5: 0.9999734240193745, 6: 0.9999915571368657, 7: 0.9999909607303714, 8: 0.9999905260280889, 9: 0.9999868280620574, 10: 0.999982566175243, 11: 0.9999794189086783, 12: 0.9999738749065091, 13: 0.9999720087977669, 14: 0.9999726209707832}
K546COX = {'*': 1.0, 1: 1.0001355674292272, 2: 1.0002262991984714, 3: 1.00031565004503, 4: 1.0003305703118182, 5: 1.0003167852721475, 6: 1.000213304620522, 7: 1.0001920278730492, 8: 1.0001822219372274, 9: 1.0001997089115235, 10: 1.0001652704465944, 11: 0.9998627859744683, 12: 0.9998410864740076, 13: 0.99985366107286, 14: 0.9998532330673094}   # K549 hooks
K546ADB = {'*': 1.0, 1: 0.8810348659498889, 2: 0.888809778225962, 3: 0.8737730423296468, 4: 0.892640230059946, 5: 0.8740725079854608, 6: 1.0610660407799186, 7: 1.0577518746129875, 8: 1.0784602900918927, 9: 1.0817967175280758, 10: 1.093477132976288, 11: 0.9872570756944637, 12: 1.0092618414554269, 13: 0.9876410526518625, 14: 0.9580818258453746}   # K549: per-layer exponent of the adaptive regen lambda (ADAPTB = 1.0)
_FIT = [False]


_F617 = float(__import__('os').environ.get('K617F', '3.5'))   # K617: far-row young diagonal fill band edge (0 = off)
_G617 = float(__import__('os').environ.get('K617G', '1'))
_K617K = float(__import__('os').environ.get('K617K', '1'))
def _kv(x, li):
    return (x.get(li, x['*']) if _FIT[0] else x['*']) if isinstance(x, dict) else x


CCACHE = 1   # K469: reuse float32 scalar constants (each fnp.float32 is a server round trip)
_CC = {}


K796 = int(__import__('os').environ.get('K796', '1'))   # K796: d2 grouped by its left vectors (0 = K795 exactly)
K795 = int(__import__('os').environ.get('K795', '1'))   # K795: scalar constants as plain python floats (sent inline with the op: no create_from_data round trip; 0 = K794 exactly)


def _c(x):
    if K795:
        return float(x)
    if not CCACHE:
        return fnp.float32(x)
    x = float(x)
    v = _CC.get(x)
    if v is None:
        v = _CC[x] = fnp.float32(x)
    return v


# ---------------------------------------------------------------- Strassen
# Winograd form, batched stages; copied from our own kit/wick_k292_capw075.py
# (ARM K230/K237/K252/K259), where it is the graded board file's code path.
def _bsm(A, B, lev):
    if lev <= 0:
        return fnp.matmul(A, B)
    bt, m, k = A.shape
    _, _, n = B.shape
    if m % 2 or k % 2 or n % 2:
        return fnp.matmul(A, B)
    h, q, p = m // 2, k // 2, n // 2
    a11, a12 = A[:, :h, :q], A[:, :h, q:]
    a21, a22 = A[:, h:, :q], A[:, h:, q:]
    b11, b12 = B[:, :q, :p], B[:, :q, p:]
    b21, b22 = B[:, q:, :p], B[:, q:, p:]
    s1 = a21 + a22
    s2 = s1 - a11
    s3 = a11 - a21
    s4 = a12 - s2
    t1 = b12 - b11
    t2 = b22 - t1
    t3 = b22 - b12
    t4 = t2 - b21
    if lev <= 1:
        m1 = fnp.matmul(a11, b11)
        m2 = fnp.matmul(a12, b21)
        m3 = fnp.matmul(s4, b22)
        m4 = fnp.matmul(a22, t4)
        m5 = fnp.matmul(s1, t1)
        m6 = fnp.matmul(s2, t2)
        m7 = fnp.matmul(s3, t3)
    else:
        Ac = fnp.concatenate([a11, a12, s4, a22, s1, s2, s3], axis=0)
        Bc = fnp.concatenate([b11, b21, b22, t4, t1, t2, t3], axis=0)
        M = _bsm(Ac, Bc, lev - 1)
        m1, m2, m3 = M[0:bt], M[bt:2 * bt], M[2 * bt:3 * bt]
        m4, m5, m6 = M[3 * bt:4 * bt], M[4 * bt:5 * bt], M[5 * bt:6 * bt]
        m7 = M[6 * bt:7 * bt]
    u1 = m1 + m2
    u2 = m1 + m6
    u3 = u2 + m7
    u4 = u2 + m5
    u5 = u4 + m3
    u6 = u3 - m4
    u7 = u3 + m5
    return fnp.block([[u1, u5], [u6, u7]])


class _Arena:
    """K456: one flat float32 buffer serving every Strassen stack buffer (Ac, Bc, Sb, Tb, Mb) last-in first-out.
    A view is a slice plus a .shape assignment: no op, no billing, bit-identical arithmetic. A request that
    does not fit falls back to fnp.empty and raises the high-water mark; the buffer is regrown only when empty."""
    def __init__(self):
        self.buf, self.top, self.vtop, self.need = None, 0, 0, 0

    def take(self, shape, dtype):
        """(view, requested size, arena size used); vtop counts every request so need is the true peak"""
        size = 1
        for d in shape:
            size *= int(d)
        if self.vtop == 0 and self.need > (0 if self.buf is None else self.buf.shape[0]):
            self.buf = None                       # nothing outstanding: regrow to the observed peak
            self.buf = fnp.empty((self.need,), dtype=f32)
        self.vtop += size
        self.need = max(self.need, self.vtop)
        if dtype != f32 or self.buf is None or self.top + size > self.buf.shape[0]:
            return fnp.empty(shape, dtype=dtype), size, 0
        v = self.buf[self.top:self.top + size]
        v.shape = tuple(int(d) for d in shape)
        self.top += size
        return v, size, size

    def give(self, vsize, asize):
        self.vtop -= vsize
        self.top -= asize


_AR = _Arena()


def _afill(a11, a12, a21, a22, Ac, bt):
    """the A-side stack of one Winograd level: exactly the ops _bsm2 always ran, in the same order"""
    fnp.positive(a11, out=Ac[0:bt])
    fnp.positive(a12, out=Ac[bt:2 * bt])
    fnp.positive(a22, out=Ac[3 * bt:4 * bt])
    s1 = fnp.add(a21, a22, out=Ac[4 * bt:5 * bt])
    s2 = fnp.subtract(s1, a11, out=Ac[5 * bt:6 * bt])
    fnp.subtract(a11, a21, out=Ac[6 * bt:7 * bt])
    fnp.subtract(a12, s2, out=Ac[2 * bt:3 * bt])


def _sfill(a11, a12, a21, a22, Sb, bt):
    s1 = fnp.add(a21, a22, out=Sb[0:bt])
    s2 = fnp.subtract(s1, a11, out=Sb[bt:2 * bt])
    fnp.subtract(a11, a21, out=Sb[2 * bt:3 * bt])
    fnp.subtract(a12, s2, out=Sb[3 * bt:4 * bt])


def _aprep(A, lev):
    """K458: every level's A-side Winograd stack of the (1, m, k) operand A, built ONCE and reused by every column chunk
    of the same product (plain allocations: they outlive the chunks' LIFO arena frames)."""
    out, X = [], A
    while lev > 1:
        bt, m, k = X.shape
        h, q = m // 2, k // 2
        Ac = fnp.empty((7 * bt, h, q), dtype=X.dtype)
        _afill(X[:, :h, :q], X[:, :h, q:], X[:, h:, :q], X[:, h:, q:], Ac, bt)
        out.append(Ac)
        X, lev = Ac, lev - 1
    bt, m, k = X.shape
    h, q = m // 2, k // 2
    Sb = fnp.empty((4 * bt, h, q), dtype=X.dtype)
    _sfill(X[:, :h, :q], X[:, :h, q:], X[:, h:, :q], X[:, h:, q:], Sb, bt)
    out.append(Sb)
    return out


def _levof(m, k, n, cap=None):
    lev = 0
    top = LEV if cap is None else cap
    if _K1032[0]:   # K1032: depth-cap stage
        top = min(top, _K1032[0])
    while (lev < top and m % (2 << lev) == 0 and k % (2 << lev) == 0
           and n % (2 << lev) == 0 and min(m, k, n) >> (lev + 1) >= LEAF):
        lev += 1
    return lev


def _bsm2(A, B, lev, out=None, ap=None):
    """_bsm with the Winograd operand stacks and the output quadrants written in place
    (out= into views of empty buffers): no concatenate, no block assembly. Same
    arithmetic in the same order as _bsm, so results are bit-identical."""
    if lev <= 0:
        return fnp.matmul(A, B) if out is None else fnp.matmul(A, B, out=out)
    bt, m, k = A.shape
    _, _, n = B.shape
    if m % 2 or k % 2 or n % 2:
        return fnp.matmul(A, B) if out is None else fnp.matmul(A, B, out=out)
    h, q, p = m // 2, k // 2, n // 2
    _uv = _ua = 0   # K456 arena bookkeeping
    a11, a12 = A[:, :h, :q], A[:, :h, q:]
    a21, a22 = A[:, h:, :q], A[:, h:, q:]
    b11, b12 = B[:, :q, :p], B[:, :q, p:]
    b21, b22 = B[:, q:, :p], B[:, q:, p:]
    if lev <= 1 and INPLACEL:   # K453: s1..s4, t1..t4, m1..m7 in three stacked buffers: same ops, same order, 3 frees instead of 15
        if ap is not None:   # K458
            Sb = ap[0]
        elif ARENA:
            Sb, v1, a1 = _AR.take((4 * bt, h, q), A.dtype)
            _uv += v1; _ua += a1
        else:
            Sb = fnp.empty((4 * bt, h, q), dtype=A.dtype)
        if ARENA:
            Tb, v2, a2 = _AR.take((4 * bt, q, p), B.dtype)
            _uv += v2; _ua += a2
        else:
            Tb = fnp.empty((4 * bt, q, p), dtype=B.dtype)
        if ap is None:
            _sfill(a11, a12, a21, a22, Sb, bt)
        s1, s2, s3, s4 = Sb[0:bt], Sb[bt:2 * bt], Sb[2 * bt:3 * bt], Sb[3 * bt:4 * bt]
        t1 = fnp.subtract(b12, b11, out=Tb[0:bt])
        t2 = fnp.subtract(b22, t1, out=Tb[bt:2 * bt])
        t3 = fnp.subtract(b22, b12, out=Tb[2 * bt:3 * bt])
        t4 = fnp.subtract(t2, b21, out=Tb[3 * bt:4 * bt])
        if ARENA:
            Mb, v3, a3 = _AR.take((7 * bt, h, p), A.dtype)
            _uv += v3; _ua += a3
        else:
            Mb = fnp.empty((7 * bt, h, p), dtype=A.dtype)
        m1 = fnp.matmul(a11, b11, out=Mb[0:bt])
        m2 = fnp.matmul(a12, b21, out=Mb[bt:2 * bt])
        m3 = fnp.matmul(s4, b22, out=Mb[2 * bt:3 * bt])
        m4 = fnp.matmul(a22, t4, out=Mb[3 * bt:4 * bt])
        m5 = fnp.matmul(s1, t1, out=Mb[4 * bt:5 * bt])
        m6 = fnp.matmul(s2, t2, out=Mb[5 * bt:6 * bt])
        m7 = fnp.matmul(s3, t3, out=Mb[6 * bt:7 * bt])
    elif lev <= 1:
        s1 = a21 + a22
        s2 = s1 - a11
        s3 = a11 - a21
        s4 = a12 - s2
        t1 = b12 - b11
        t2 = b22 - t1
        t3 = b22 - b12
        t4 = t2 - b21
        m1 = fnp.matmul(a11, b11)
        m2 = fnp.matmul(a12, b21)
        m3 = fnp.matmul(s4, b22)
        m4 = fnp.matmul(a22, t4)
        m5 = fnp.matmul(s1, t1)
        m6 = fnp.matmul(s2, t2)
        m7 = fnp.matmul(s3, t3)
    else:
        if ap is not None:   # K458: the A side was built once for every column chunk
            Ac = ap[0]
        elif ARENA:
            Ac, v1, a1 = _AR.take((7 * bt, h, q), A.dtype)
            _uv += v1; _ua += a1
        else:
            Ac = fnp.empty((7 * bt, h, q), dtype=A.dtype)
        if ARENA:
            Bc, v2, a2 = _AR.take((7 * bt, q, p), B.dtype)
            _uv += v2; _ua += a2
        else:
            Bc = fnp.empty((7 * bt, q, p), dtype=B.dtype)
        if ap is None:
            _afill(a11, a12, a21, a22, Ac, bt)
        fnp.positive(b11, out=Bc[0:bt])
        fnp.positive(b21, out=Bc[bt:2 * bt])
        fnp.positive(b22, out=Bc[2 * bt:3 * bt])
        t1 = fnp.subtract(b12, b11, out=Bc[4 * bt:5 * bt])
        t2 = fnp.subtract(b22, t1, out=Bc[5 * bt:6 * bt])
        fnp.subtract(b22, b12, out=Bc[6 * bt:7 * bt])
        fnp.subtract(t2, b21, out=Bc[3 * bt:4 * bt])
        M = _bsm2(Ac, Bc, lev - 1, ap=ap[1:] if ap is not None else None)
        m1, m2, m3 = M[0:bt], M[bt:2 * bt], M[2 * bt:3 * bt]
        m4, m5, m6 = M[3 * bt:4 * bt], M[4 * bt:5 * bt], M[5 * bt:6 * bt]
        m7 = M[6 * bt:7 * bt]
    O = fnp.empty((bt, m, n), dtype=m1.dtype) if out is None else out
    if INPLACEU:   # K452: u2, u3, u4 live in O's quadrants: same 7 additions, same order, no temporaries
        O11, O12, O21, O22 = O[:, :h, :p], O[:, :h, p:], O[:, h:, :p], O[:, h:, p:]
        fnp.add(m1, m6, out=O22)          # u2
        fnp.add(O22, m5, out=O12)         # u4 = u2 + m5
        fnp.add(O12, m3, out=O12)         # C12 = u4 + m3
        fnp.add(O22, m7, out=O22)         # u3 = u2 + m7
        fnp.subtract(O22, m4, out=O21)    # C21 = u3 - m4
        fnp.add(O22, m5, out=O22)         # C22 = u3 + m5
        fnp.add(m1, m2, out=O11)          # C11
        if _uv:
            _AR.give(_uv, _ua)
        return O
    u2 = m1 + m6
    u3 = u2 + m7
    u4 = u2 + m5
    fnp.add(m1, m2, out=O[:, :h, :p])
    fnp.add(u4, m3, out=O[:, :h, p:])
    fnp.subtract(u3, m4, out=O[:, h:, :p])
    fnp.add(u3, m5, out=O[:, h:, p:])
    if _uv:
        _AR.give(_uv, _ua)
    return O


CHUNK = 10240  # K457 knob; v7: no Strassen product wider than v4's largest (peak memory); split columns / inner dim beyond it


def _bsm_dfs(A, B, lev):
    """K462: Winograd with the TOP level depth-first: the 7 half-size products run one after another (each a batched
    recursion one level shallower), so scratch memory is ~1/7 and no column/inner chunking is needed; the pure quadrants
    enter as views (no stack copies). Same 7 products, same 15 additions, accumulated into O in an order that keeps at
    most two products alive: bit-identical to _bsm2."""
    m, k = A.shape
    n = B.shape[1]
    h, q, p = m // 2, k // 2, n // 2
    a11, a12, a21, a22 = A[:h, :q], A[:h, q:], A[h:, :q], A[h:, q:]
    b11, b12, b21, b22 = B[:q, :p], B[:q, p:], B[q:, :p], B[q:, p:]
    s1 = a21 + a22
    s2 = s1 - a11
    s3 = a11 - a21
    s4 = a12 - s2
    t1 = b12 - b11
    t2 = b22 - t1
    t3 = b22 - b12
    t4 = t2 - b21
    sub = lambda X, Y: _bsm2(X[None], Y[None], lev - 1)[0]
    O = fnp.empty((m, n), dtype=A.dtype)
    O11, O12, O21, O22 = O[:h, :p], O[:h, p:], O[h:, :p], O[h:, p:]
    m1 = sub(a11, b11)
    m2 = sub(a12, b21)
    fnp.add(m1, m2, out=O11)          # C11
    del m2
    m6 = sub(s2, t2)
    fnp.add(m1, m6, out=O22)          # u2
    del m1, m6
    m5 = sub(s1, t1)
    fnp.add(O22, m5, out=O12)         # u4 = u2 + m5
    m7 = sub(s3, t3)
    fnp.add(O22, m7, out=O22)         # u3 = u2 + m7
    del m7
    m4 = sub(a22, t4)
    fnp.subtract(O22, m4, out=O21)    # C21 = u3 - m4
    del m4
    fnp.add(O22, m5, out=O22)         # C22 = u3 + m5
    del m5
    m3 = sub(s4, b22)
    fnp.add(O12, m3, out=O12)         # C12 = u4 + m3
    return O


def mm(A, B, cap=None):
    if _K1022[1] and not _K1032[0]:   # K1022 stage 2: plain product (K1032S: a capped stage 2 takes the normal path at the capped depth)
        return A @ B
    m, k = A.shape
    n = B.shape[1]
    if DFSTOP and max(n, k) > CHUNK:   # K462: big products run the top Winograd level depth-first, unchunked
        L = _levof(m, k, n, cap)
        if L >= 2:
            return _bsm_dfs(A, B, L)
    if n > CHUNK:
        nc = -(-n // CHUNK)
        w = -(-n // nc)
        w = -(-w // 64) * 64
        levs = {_levof(m, k, min(w, n - j), cap) for j in range(0, n, w)}
        if AREUSE and INPLACEL and len(levs) == 1 and min(levs) >= 2:   # K458: A side built once, chunks write in place
            L = min(levs)
            ap = _aprep(A[None], L)
            O = fnp.empty((m, n), dtype=A.dtype)
            for j in range(0, n, w):
                _bsm2(A[None], B[None, :, j:j + w], L, out=O[None, :, j:j + w], ap=ap)
            return O
        global _K48A
        O = fnp.empty((m, n), dtype=A.dtype)
        _K48A = {}   # K482: the column chunks share one processed A side
        try:
            for j in range(0, n, w):
                Ov = O[:, j:j + w]
                r = _mm1(A, B[:, j:j + w], cap, out=Ov)
                if r is not Ov:
                    fnp.positive(r, out=Ov)
        finally:
            _K48A = None
        return O
    if k > CHUNK:
        nc = -(-k // CHUNK)
        w = -(-k // nc)
        w = -(-w // 64) * 64
        out = None
        for j in range(0, k, w):
            p = _mm1(A[:, j:j + w], B[j:j + w, :], cap)
            out = p if out is None else out + p
        return out
    return _mm1(A, B, cap)


_K48A = None   # K482: {(path, L): processed A side} while the column chunks of one product run


def _mm1(A, B, cap=None, out=None):
    """A @ B through Strassen to the deepest level every dimension allows."""
    m, k = A.shape
    k2, n = B.shape
    lev = 0
    top = LEV if cap is None else cap
    if _K1032[0]:   # K1032: depth-cap stage
        top = min(top, _K1032[0])
    while (lev < top and m % (2 << lev) == 0 and k % (2 << lev) == 0
           and n % (2 << lev) == 0 and min(m, k, n) >> (lev + 1) >= LEAF):
        lev += 1
    if lev == 0:
        return A @ B
    if MORTON:
        return _msm_top(A, B, lev, out)
    return _bsm2(A[None], B[None], lev)[0]


MORTON = 1   # K465/K467: Morton-layout Winograd (bit-identical to _bsm2, contiguous adds)


def _mq(X, nb, i, j):
    """quadrant (i, j) of every item of a Morton stack whose first nb axes are batch axes (basic indexing: free)"""
    return X[(slice(None),) * nb + (i, j)]


def _msmN(A, B, nb, L, out=None):
    """K467 Morton Winograd with NO reshape and NO .shape assignment (the grader's RemoteArray has neither).
    A: batch(nb) + (2,2)*L + (r, q), B: batch + (2,2)*L + (q, p); every quadrant of every item is one
    contiguous chunk. Stacks are allocated directly in the next level's shape with the 7 slots as a NEW
    leading batch axis, so the recursion only ever indexes. Same ops, same order as _bsm2: bit-identical.
    Returns batch + (2,2)*L + (r, p) (written into `out` when given)."""
    a11, a12, a21, a22 = _mq(A, nb, 0, 0), _mq(A, nb, 0, 1), _mq(A, nb, 1, 0), _mq(A, nb, 1, 1)
    b11, b12, b21, b22 = _mq(B, nb, 0, 0), _mq(B, nb, 0, 1), _mq(B, nb, 1, 0), _mq(B, nb, 1, 1)
    if L <= 1:
        s1 = a21 + a22
        s2 = s1 - a11
        s3 = a11 - a21
        s4 = a12 - s2
        t1 = b12 - b11
        t2 = b22 - t1
        t3 = b22 - b12
        t4 = t2 - b21
        m1 = fnp.matmul(a11, b11)
        m2 = fnp.matmul(a12, b21)
        m3 = fnp.matmul(s4, b22)
        m4 = fnp.matmul(a22, t4)
        m5 = fnp.matmul(s1, t1)
        m6 = fnp.matmul(s2, t2)
        m7 = fnp.matmul(s3, t3)
    else:
        Ac = fnp.empty((7,) + tuple(a11.shape), dtype=A.dtype)
        Bc = fnp.empty((7,) + tuple(b11.shape), dtype=B.dtype)
        fnp.positive(a11, out=Ac[0])
        fnp.positive(a12, out=Ac[1])
        fnp.positive(a22, out=Ac[3])
        s1 = fnp.add(a21, a22, out=Ac[4])
        s2 = fnp.subtract(s1, a11, out=Ac[5])
        fnp.subtract(a11, a21, out=Ac[6])
        fnp.subtract(a12, s2, out=Ac[2])
        fnp.positive(b11, out=Bc[0])
        fnp.positive(b21, out=Bc[1])
        fnp.positive(b22, out=Bc[2])
        t1 = fnp.subtract(b12, b11, out=Bc[4])
        t2 = fnp.subtract(b22, t1, out=Bc[5])
        fnp.subtract(b22, b12, out=Bc[6])
        fnp.subtract(t2, b21, out=Bc[3])
        M = _msmN(Ac, Bc, nb + 1, L - 1)
        m1, m2, m3, m4, m5, m6, m7 = (M[i] for i in range(7))
    if out is None:
        sh = tuple(m1.shape)
        out = fnp.empty(sh[:nb] + (2, 2) + sh[nb:], dtype=m1.dtype)
    O = out
    o11, o12, o21, o22 = _mq(O, nb, 0, 0), _mq(O, nb, 0, 1), _mq(O, nb, 1, 0), _mq(O, nb, 1, 1)
    if INPLACEU:   # K452 order: no u temporaries, same values, bit-identical; each quadrant view fetched once
        fnp.add(m1, m6, out=o22)
        fnp.add(o22, m7, out=o21)
        fnp.add(o22, m5, out=o12)
        fnp.add(o21, m5, out=o22)
        fnp.subtract(o21, m4, out=o21)
        fnp.add(o12, m3, out=o12)
        fnp.add(m1, m2, out=o11)
        return O
    u2 = m1 + m6
    u3 = u2 + m7
    u4 = u2 + m5
    fnp.add(m1, m2, out=o11)
    fnp.add(u4, m3, out=o12)
    fnp.subtract(u3, m4, out=o21)
    fnp.add(u3, m5, out=o22)
    return O


RADIAL = 0   # K470: sphere-input chain. No biases, so h(X) = r h(Y), r = |X|/sqrt n
                                                  # independent of Y (barnobarno666's angular conversion, credited):
                                                  # 1 = layer-1 mean/cov, 2 = + exact kappa4 diagonal


def _radial(n):
    """E r^k for r = |X|/sqrt n, X ~ N(0, I_n), k = 1, 3, 4"""
    f = lambda k: math.exp(0.5 * k * math.log(2.0) + math.lgamma(0.5 * (n + k)) - math.lgamma(0.5 * n) - 0.5 * k * math.log(n))
    return f(1), f(3), f(4)


MUNSTACK = 1   # K469: Morton v3, quadrants and stack slots via ONE free unstack each


def _mq4(X, nb):
    """the four quadrants (11, 12, 21, 22) of every item of a Morton stack: 3 round trips instead of 4 getitems"""
    r0, r1 = fnp.unstack(X, axis=nb)
    q11, q12 = fnp.unstack(r0, axis=nb)
    q21, q22 = fnp.unstack(r1, axis=nb)
    return q11, q12, q21, q22


K798 = int(__import__('os').environ.get('K798', '1'))   # K798: final-level quadrant pair stored as ONE axis of 4 in _msmN4 / _msm482ks buffers (0 = K797 exactly)
_FQ = (4,) if K798 else (2, 2)


def _q4f(X, ax):   # K798: the four final-level quadrants, one unstack when the pair is a single axis of 4
    return fnp.unstack(X, axis=ax) if K798 else _mq4(X, ax)


K801 = int(__import__('os').environ.get('K801', '1'))   # K801: no getitem round trip when a nested level's selection is all full slices (0 = K798 exactly)


def _sv(X, sel):   # K801
    return X if (K801 and all(s == slice(None) for s in sel)) else X[sel]


def _msmN3(A, B, nb, L, out=None):
    """K469: _msmN with every view taken by fnp.unstack (free, views, one round trip for all slots).
    Same ops in the same order as _msmN / _bsm2: bit-identical. Always the INPLACEU upward pass."""
    a11, a12, a21, a22 = _mq4(A, nb)
    b11, b12, b21, b22 = _mq4(B, nb)
    if L <= 1:
        s1 = a21 + a22
        s2 = s1 - a11
        s3 = a11 - a21
        s4 = a12 - s2
        t1 = b12 - b11
        t2 = b22 - t1
        t3 = b22 - b12
        t4 = t2 - b21
        m1 = fnp.matmul(a11, b11)
        m2 = fnp.matmul(a12, b21)
        m3 = fnp.matmul(s4, b22)
        m4 = fnp.matmul(a22, t4)
        m5 = fnp.matmul(s1, t1)
        m6 = fnp.matmul(s2, t2)
        m7 = fnp.matmul(s3, t3)
    else:
        Ac = fnp.empty((7,) + tuple(a11.shape), dtype=A.dtype)
        Bc = fnp.empty((7,) + tuple(b11.shape), dtype=B.dtype)
        ac = fnp.unstack(Ac, axis=0)
        bc = fnp.unstack(Bc, axis=0)
        fnp.positive(a11, out=ac[0])
        fnp.positive(a12, out=ac[1])
        fnp.positive(a22, out=ac[3])
        s1 = fnp.add(a21, a22, out=ac[4])
        s2 = fnp.subtract(s1, a11, out=ac[5])
        fnp.subtract(a11, a21, out=ac[6])
        fnp.subtract(a12, s2, out=ac[2])
        fnp.positive(b11, out=bc[0])
        fnp.positive(b21, out=bc[1])
        fnp.positive(b22, out=bc[2])
        t1 = fnp.subtract(b12, b11, out=bc[4])
        t2 = fnp.subtract(b22, t1, out=bc[5])
        fnp.subtract(b22, b12, out=bc[6])
        fnp.subtract(t2, b21, out=bc[3])
        M = _msmN3(Ac, Bc, nb + 1, L - 1)
        m1, m2, m3, m4, m5, m6, m7 = fnp.unstack(M, axis=0)
    if out is None:
        sh = tuple(m1.shape)
        out = fnp.empty(sh[:nb] + (2, 2) + sh[nb:], dtype=m1.dtype)
    O = out
    o11, o12, o21, o22 = _mq4(O, nb)
    fnp.add(m1, m6, out=o22)
    fnp.add(o22, m7, out=o21)
    fnp.add(o22, m5, out=o12)
    fnp.add(o21, m5, out=o22)
    fnp.subtract(o21, m4, out=o21)
    fnp.add(o12, m3, out=o12)
    fnp.add(m1, m2, out=o11)
    return O


def _mperm(X, rows, cols, L):
    """Morton-order VIEW (i1, j1, ..., iL, jL, r, c) of a 2-D X: one reshape (billed 1 flop/element, a view
    whenever the split is stride-compatible, which an axis split always is) plus one free transpose."""
    v = fnp.reshape(X, [2] * L + [rows >> L] + [2] * L + [cols >> L])
    perm = []
    for t in range(L):
        perm += [t, L + 1 + t]
    return fnp.transpose(v, perm + [L, 2 * L + 1])


K480 = 1        # K480: nested in-place Winograd (no operand copies at the nested levels)
K480MIN = 5     # K480: only recursions at least this deep (the top placement costs about 3 m k + 4 k n + 3 m n)
_K480IX = {}


def _k480_nest(v2, pos, n2):
    """nested list of shape [1]*pos + [2, 2] + [1]*(n2 - pos - 2) holding the 2x2 values v2 (no numpy on the grader)"""
    def wrap(v, t):
        for _ in range(t):
            v = [v]
        return v
    core = [[wrap(v2[i][j], n2 - pos - 2) for j in range(2)] for i in range(2)]
    for _ in range(pos):
        core = [core]
    return core


def _k480_bidx(L):
    """advanced index putting B's Morton quadrants of levels 1..L-1 in K480 slot order (11, 21, 22, 12):
    new[x, y] = old[r = x ^ y, c = x], slot = 2 x + y"""
    ix = _K480IX.get(L)
    if ix is None:
        n2 = 2 * (L - 1)
        r = [[0, 1], [1, 0]]
        c = [[0, 0], [1, 1]]
        ix = []
        for l in range(L - 1):
            ix.append(_k480_nest(r, 2 * l, n2))
            ix.append(_k480_nest(c, 2 * l, n2))
        ix = tuple(ix)
        _K480IX[L] = ix
    return ix


K806CAP = 680000000   # K806: per-array byte cap for the 7-slot leaf buffers
K806 = int(__import__('os').environ.get('K806', '1'))   # K806: the leaf Winograd level in place too, one batched matmul (0 = K803 exactly)


K817 = int(__import__('os').environ.get('K817', '1'))   # K817: d2 per-layer caches (0 = K816 exactly)
K815 = int(__import__('os').environ.get('K815', '1'))   # K815: Karstadt-Schwartz leaf level in the plain Winograd path for big products (0 = K813 exactly)
K815MIN = float(__import__('os').environ.get('K815MIN', '0.3'))   # K827: 0.9 -> 0.6 (K826) -> 0.3   # K815: only products of at least K815MIN * 1024^3 multiply-adds
_K853L = [int(x) for x in __import__('os').environ.get('K853L', '1,2,3,4,5,6,7,8,9,10,11,12,13,14').split(',') if x]   # K858: joint end-to-end tables on by default   # K853 research: in-chain learned corrections at these layers
_K853T = {"1": [[0.0, 0.012650243392098935, 0.005008124669661297, -0.0005637292131091629, -0.00017188978387726694, 9.657138947057086e-05, 0.00013812132763774333, -1.782760535394844e-05, -0.00025625664589693414, -0.0006736070468550904, -0.004057063394298979, -0.05330306173413149, 0.0], [0.0, 0.11488371002597517, 0.0, -0.03815499483804737, 0.0, -0.0017592235469373124, 0.0, -0.002117160312940552, 0.0, 0.018654475147718643, 0.0, 0.1172195293684419, 0.0], [0.0, -0.013456570272135723, 0.0, 0.00375077945360071, 0.0, -0.01214518740399633, 0.0, -0.0017826793736805836, 0.0, 0.00816290050614522, 0.0, -0.0019065771955562442, 0.0], [0.0024215788124100283, 0.0011190654284143756, -0.016374041452653212, 0.05216995574605997, 0.0102395922509213, -0.014940878838133984, 0.05189785507464705, 0.0013292852128930052, -0.007730322638128986, 0.01946628472943638, 0.03328672298684541, 0.0015905132499433967, -0.1354956835887712, 0.27138261683130094, -0.1279549306863894, 0.09984844756021832, 0.14645438829250843, -0.029798183292258657, -0.2681903077894876, 0.014607558460021451, -0.012741980297870534], [0.0, -0.10636894272340004, 0.0, 0.00405550254702306, 0.0, 0.00017138674523205826, 0.0, 0.00012123433885436438, 0.0, 0.00597194070279601, 0.0, -0.04465987217274189, 0.0], [0.0, 0.0002517619511541022, -0.0001088870715497536, 0.00034578157226153566, 0.0], [0.0, -0.00030995547802589154, 6.465100833594179e-05, 0.0006535349618510408, 0.0]], "2": [[0.0, 0.032783268563063885, 0.0022250409149542974, -0.0004448272727384215, -0.00013904621664371727, 8.782740520906525e-05, 0.00011757662360068621, -6.098819702200406e-05, -0.0003506859551325797, -0.0011772907309617437, -0.0038424150808651055, -0.053680235538118896, 0.0], [0.0, 0.16033960456331203, 0.0, -0.02355981500196195, 0.0, -0.003923118353492408, 0.0, 0.005381444186063559, 0.0, 0.010084590710868284, 0.0, 0.22884697487192565, 0.0], [0.0, 0.05555765249546222, 0.0, 0.003535350956798845, 0.0, -0.011546625437139415, 0.0, -0.00374032002910301, 0.0, 0.003952431322739241, 0.0, -0.022162235877337913, 0.0], [0.003982374394231913, 0.002360466553541526, -0.014798272110089352, 0.048110449278726326, 0.006952286379141544, -0.019075968447801094, 0.05751200375716886, 0.005822157049013618, -0.002088341469423767, -0.01399543345773705, 0.04329839549233793, 0.0027404849114003177, 0.03391534514519267, 0.2905354327523663, -0.11784347922158614, 0.10357223699770864, 0.151353476292933, -0.030047632693165825, -0.1128862262782726, 0.1289885913631744, 0.007515695313780187], [0.0, -0.15442895449559688, 0.0, 0.0070188574909018095, 0.0, 0.0005905651037936594, 0.0, 0.000819420667270818, 0.0, 0.0012706689950031421, 0.0, -0.09650839871350161, 0.0], [0.0, 0.0004054545155873165, -0.0001565909702249383, 0.00035977571783231, 0.0], [0.0, -0.00030995559918144556, 6.46510131542511e-05, 0.0006535351809930522, 0.0]], "3": [[0.0, 0.003035445537014653, -0.0008962679341904061, -0.0007477093116222468, -0.0003402529006040964, 8.47347750511618e-05, 0.0001761585876753213, -8.337036753572494e-05, -0.0005925282307234879, -0.0011911050365443505, -0.003161718309677438, -0.01773922742728155, 0.0], [0.0, 0.30466320943591013, 0.0, -0.0044892159845423985, 0.0, -0.002498767076363158, 0.0, 0.0028362567160390086, 0.0, -0.009064455854172258, 0.0, 0.3502545139232284, 0.0], [0.0, -0.15606051384466538, 0.0, 0.002372346262449904, 0.0, -0.009929026151180999, 0.0, -0.0030912028748451142, 0.0, 0.002195893005381159, 0.0, 0.29571003916744243, 0.0], [0.0040504549713173505, 0.0024327723177633804, -0.015950860938483507, 0.04809459959371357, 0.006777633649425487, -0.016076175949567277, 0.05804632872857465, 0.0062049977900409635, -0.006248723784017209, -0.005608888197395814, 0.03922602878214078, 0.011289043161098657, -0.0715568164666932, 0.16967613659792394, -0.1684967442922127, 0.10725808027907602, 0.14840531724216388, -0.02849521750254393, -0.08076254587095513, 0.13383931336915947, 0.04118017589331175], [0.0, -0.08198971222298153, 0.0, 0.00085756635952898, 0.0, 0.0006538977610276921, 0.0, 0.0004925085158985353, 0.0, 0.0003248809379403655, 0.0, -0.07577638630532921, 0.0], [0.0, 0.0006023125041219667, -0.00020492098685600532, 0.0006249642819063768, 0.0], [0.0, 9.682832884256227e-05, 3.061072748510566e-05, 0.0006160216128256727, 0.0]], "4": [[0.0, 0.02405887412110562, -0.0011137982264792696, -0.0008950183920456685, -0.0005733475647927131, -9.660023626856257e-05, 9.012398351345673e-05, -0.0002365191283949686, -0.0007869189713252607, -0.0012905078033034218, -0.0030667097371283075, -0.031957474972092545, 0.0], [0.0, 0.5064429174775315, 0.0, -0.0034356822476539223, 0.0, -0.005589401165553296, 0.0, 0.006669230778675153, 0.0, -0.005669502405308672, 0.0, 0.31459433643953805, 0.0], [0.0, -0.06438445246019814, 0.0, 0.009545608183215296, 0.0, -0.009446947420127938, 0.0, -0.00350421442999949, 0.0, 0.009666634442809574, 0.0, -0.09397967812517684, 0.0], [0.006419517357234698, 0.00241175460518485, -0.017160936804567404, 0.04205027837833929, 0.00685856576574409, -0.01293486484538801, 0.06720141557509765, 0.005616246932157838, -0.010413420295713498, -0.0058614409088157005, 0.043931351002073404, -0.0015025904932696032, 0.30090132488911137, 0.12979468176877443, -0.1920548174944679, -0.03189068601469433, -0.010308565458680877, -0.02720542572200826, 0.13228117292123134, 0.11915620385797139, -0.05235653299666496], [0.0, -0.07424541274397145, 0.0, -0.00039328389642823006, 0.0, -0.0001474640594837575, 0.0, 0.00019221101484899337, 0.0, 0.00017549815441703271, 0.0, 0.03670825794585988, 0.0], [0.0, 0.0009410379806831965, -0.00017715324515988872, 0.0008447586345509964, 0.0], [0.0, 0.00016293495175741439, 2.541919895937942e-05, 0.0006792964648619144, 0.0]], "5": [[0.0, -0.018533121950319118, -0.0007920737370305186, -0.0014143569477201297, -0.0007393436461672258, -0.0002711846306998304, 2.8296145802947676e-05, -0.0003575375864981838, -0.0008659589964543747, -0.0007891868161480503, 0.0003687637472475719, -0.025401003386166552, 0.0], [0.0, -0.18689455940717165, 0.0, 0.0009235477078520876, 0.0, -0.003439650679185011, 0.0, 0.0035098538590993475, 0.0, -0.008913821402925104, 0.0, 0.5555581746374401, 0.0], [0.0, -0.13229529355991065, 0.0, 0.02673904899414916, 0.0, -0.00410232942215559, 0.0, -0.002986578848828194, 0.0, 0.006603056975361127, 0.0, -0.09119997441962853, 0.0], [0.004454027540920885, 0.002080139775147093, -0.01683896210758622, 0.047589049605681194, 0.007772157777103876, -0.013813819146600795, 0.06118969448550487, 0.0037355308989981827, -0.009067575481811781, -0.035517395834086835, 0.014356100059368396, -0.012364499197137127, 0.31490610859286056, 0.05478277095445591, -0.22890759393003407, -0.06183139440168028, -0.05554439646118681, -0.005546860306515445, 0.12364103225984019, -0.040324610901741983, -0.08081572651470859], [0.0, 0.025166622756280434, 0.0, 0.0018906836134621717, 0.0, -0.00029659681816815713, 0.0, -3.524260529223221e-05, 0.0, -0.002424529076851257, 0.0, -0.08244249023182224, 0.0], [0.0, 0.0009898363150098205, -0.00022087598694826898, 0.0009206222394510163, 0.0], [0.0, 0.0004713992832384729, 0.00012911162184880168, 0.0009105645874992354, 0.0]], "6": [[0.0, -0.028298272803766678, -0.0007423044255105613, -0.0014715045037228694, -0.0009226497214033409, -0.00030814899348873773, 2.1072895763972692e-05, -0.0004506461904560484, -0.0009275520928329938, -0.000787481543885484, 0.00040874423374992176, -0.031013752442462218, 0.0], [0.0, -0.12589185547297518, 0.0, 0.0016690603485774896, 0.0, -0.001359360924881937, 0.0, 0.001951049944315519, 0.0, -0.00439384250791928, 0.0, 0.10370315474508533, 0.0], [0.0, 0.23072609212214054, 0.0, 0.024834109394603697, 0.0, -0.004765330097252902, 0.0, -0.0019374976874310763, 0.0, 0.008116095073808033, 0.0, 0.06945901802440013, 0.0], [0.0037350921661196243, 0.00256168294792138, -0.017073653271031327, 0.04989868077426253, 0.006534484998669222, -0.013243729470776676, 0.059370285399106125, 0.00474392015679204, -0.009772617639108147, -0.056456337541074035, -0.0031584817672824996, -0.018760191552769895, 0.3359845531764754, -0.03631982754128209, -0.2082903133684243, 0.02104483188007117, -0.06186932426361904, 0.07294034884134586, -0.18658949946361533, 0.08127958387824698, -0.028344395268006098], [0.0, -0.005512690615564896, 0.0, 0.0012166488268852522, 0.0, 6.925222136823962e-05, 0.0, 2.9385165490914664e-05, 0.0, -0.0007421175768841182, 0.0, 0.13461185534801937, 0.0], [0.0, 0.0012085542012575013, -0.0003011307706648363, 0.001073370203486402, 0.0], [0.0, 0.0007837328915126342, 0.00014787266594640038, 0.0010979127393293039, 0.0]], "7": [[0.0, -0.01518713430937285, -0.001033066299109273, -0.0012953799362484543, -0.0010438947763106478, -0.00038519010685029336, -3.221635991437576e-06, -0.0005032237416784556, -0.0009447692922681458, -0.0006797324343806267, 0.001816342380511444, -0.023911018620301976, 0.0], [0.0, 0.10572755122808623, 0.0, 0.011408075751412552, 0.0, -0.0006472552917873681, 0.0, 0.0016612939218791948, 0.0, 0.0020888703518619446, 0.0, 0.08210210753172824, 0.0], [0.0, 0.08977351607369266, 0.0, 0.019269499643582735, 0.0, -0.0023736145143539995, 0.0, -0.00308068877972846, 0.0, 0.004931616461475216, 0.0, -0.013940131353880243, 0.0], [0.012267509648568126, 0.0023180745626003247, -0.01498284215705595, 0.027729008998545322, 0.007230279127163336, -0.018771682512853036, 0.08990089851194095, 0.003400593000857415, -0.002182244769112936, -0.09436721385176153, -0.04251695487752915, -0.028458076581278767, 0.3893081162018053, -0.05097672898329196, -0.2210497191658927, 0.13278940374446468, -0.04617239949274889, 0.06328469856423889, -0.12073991734335057, 0.09363618985303926, -0.000673289873471313], [0.0, 0.030128399180316165, 0.0, -0.0009754921236696871, 0.0, 0.00010538362646092134, 0.0, 0.0003246196663865164, 0.0, -0.000892026965041051, 0.0, 0.009424475076041855, 0.0], [0.0, 0.0010452414182228682, -0.0003127154727890978, 0.0011810336571289846, 0.0], [0.0, 0.0010422513923477113, 8.835492514045445e-05, 0.0011560247269400338, 0.0]], "8": [[0.0, -0.03344291420539328, -0.0017121106953042282, -0.000959323633625284, -0.00111319136298454, -0.00046785847589977443, -6.144021751487835e-05, -0.0005331879617838822, -0.0009390305085113631, -0.0005549874474692416, 0.0005181908660366792, -0.015811578993658156, 0.0], [0.0, -0.11307780644019993, 0.0, 0.0026271674477194667, 0.0, -0.0018682388808188136, 0.0, 0.0030014326767394926, 0.0, -0.00880439012584696, 0.0, 0.2565163301055699, 0.0], [0.0, 0.010193336483866913, 0.0, 0.0067490373147212745, 0.0, -0.004092129284513637, 0.0, -0.0014948960843031303, 0.0, 0.011034906671513843, 0.0, -0.3348930121245812, 0.0], [0.016865879794180656, -0.003862702704204603, -0.01985229357489418, 0.04667529598266159, 0.009914598517728643, -0.021812975963197888, 0.11908656815035427, 0.0018188756823021785, 0.004535842913384936, -0.07129137160689762, -0.006750635623216696, -0.030341790614179746, 0.41972254240591617, 0.04257733845671369, -0.24455789882866655, 0.30956652921891287, -0.03761605842158353, 0.020019052522059808, -0.20178780323121184, -0.003195171122264504, -0.038277613911794024], [0.0, 0.05023785042289776, 0.0, -0.0010420836570031243, 0.0, 0.0001609218501876655, 0.0, 7.381283943389778e-05, 0.0, -2.035588079874403e-05, 0.0, 0.027030218562891443, 0.0], [0.0, 0.0014186096784279238, -0.00042442007999752727, 0.0012798608299819426, 0.0], [0.0, 0.0011213446607862808, 0.00023412963452802457, 0.0009621740684670025, 0.0]], "9": [[0.0, -0.03157369455954815, -0.0016420667786964899, -4.637079032848561e-05, -0.0009667159162527, -0.0005408217243462911, -8.755460132995947e-05, -0.000555345222560671, -0.0008765397961982314, -0.0008746941533768699, -0.0001822111089135409, -0.03367155216852841, 0.0], [0.0, -0.23111059505660142, 0.0, 0.005287401736317515, 0.0, -0.0034084346628187635, 0.0, 0.002959735179744942, 0.0, -0.006595080915499755, 0.0, 0.19740482553003053, 0.0], [0.0, -0.10167960237596027, 0.0, -0.0062351397146098156, 0.0, -0.0018031527121410275, 0.0, -0.0007721269655791271, 0.0, 0.012468497021185763, 0.0, -0.07286163295370882, 0.0], [0.02274656997510356, -0.0034856139691677632, -0.019364145885430693, 0.04313258059588435, -0.00883807740697259, -0.026687286426447562, 0.1468061805246724, 0.0018859419861963803, 0.011460503217318566, -0.08136620046176643, -0.007792950530320726, -0.03254211422842319, 0.5614628785418974, -0.0166713752263068, -0.25498239888049584, 0.1241570559918768, 0.010923317137735856, -0.0022306916619136015, -0.1975760824191337, -0.04297658318978373, -0.04903500489304662], [0.0, -0.01395945219697987, 0.0, -6.781525027214795e-05, 0.0, 0.00026437570749034784, 0.0, 0.00021464673109676297, 0.0, 0.00029940436610723, 0.0, 0.03377205560430274, 0.0], [0.0, 0.0014238986438723377, -0.0005495668160919443, 0.0012270561034214283, 0.0], [0.0, 0.0008638952042082673, 0.00019993468916978984, 0.000830140249782754, 0.0]], "10": [[0.0, -0.038504572057969394, -0.0012070663987599056, 0.000170899015769937, -0.001002638583291521, -0.0006135026141074409, -0.00011620471644716836, -0.0005291623272455976, -0.0008008873793686326, -0.001039407237090215, -0.0004005641916746414, -0.029295314975619356, 0.0], [0.0, -0.18746955876939178, 0.0, 0.011348398694209876, 0.0, -0.0019689660802741744, 0.0, 0.002528040004010552, 0.0, -0.007951557807756299, 0.0, 0.11439521131778656, 0.0], [0.0, -0.06723550963175974, 0.0, -0.001982833632928272, 0.0, -0.0012482168121755518, 0.0, -0.0010444787700861706, 0.0, 0.01871243220649789, 0.0, -0.08162171883714957, 0.0], [0.014648441502563407, -0.0013378017218927992, -0.019215664443154683, 0.03151471490944331, -0.003614284006104766, -0.027082448197817056, 0.17424032335339593, 0.0006395548077384821, 0.018605651270675382, -0.07115343750668805, 0.004081373941993541, -0.03681977526957751, 0.7585147982363986, 0.02176861001524245, -0.28971267937431583, 0.12701173630469312, -0.018900586558435704, 0.0016155587251963793, -0.13222704251046166, -0.0760376093043675, -0.06114796817547509], [0.0, 0.040150262762030105, 0.0, 0.0008989252930489936, 0.0, 0.00010869259458713301, 0.0, 1.1170438084882986e-05, 0.0, 0.001397382968390071, 0.0, 0.016132989366919426, 0.0], [0.0, 0.0014021376024777427, -0.0006700463649445609, 0.0011764310140219218, 0.0], [0.0, 0.0009151271293205267, 0.0002151113956018747, 0.0007127047956994817, 0.0]], "11": [[0.0, -0.028974265634068505, -0.0007969018330531111, 0.0004973776175014798, -0.0008638168779053409, -0.0005280698733631281, -5.355559769305383e-05, -0.00046162418655980883, -0.0006890822669193502, -0.00028770271117327834, 0.0025397130977001434, -0.04836639166191652, 0.0], [0.0, -0.32266781582396753, 0.0, 0.010818043281632057, 0.0, -0.004379261874862027, 0.0, 0.004179227968528418, 0.0, -0.012776473888131362, 0.0, 0.486477963865682, 0.0], [0.0, -0.5290478085625964, 0.0, -0.008419431530188742, 0.0, 7.133395159937734e-05, 0.0, -0.0013444493484711035, 0.0, 0.019642305360039164, 0.0, -0.1895550939774705, 0.0], [0.053091212710158216, -0.001047505130040174, -0.023611858901114627, 0.04107427902681229, -0.004334449871992967, -0.029829605565677875, 0.20531198019239383, -0.006443944967026403, 0.02855385159298603, -0.05350280933832002, -0.023665155298266804, -0.04098393015297739, 0.3458945274348945, -0.014023820014476175, -0.21037224087450143, 0.00352317996127333, -0.0096119918579776, -0.025628756627154973, -0.15905163533380776, -0.052632400897077124, -0.002184050644944907], [0.0, -0.005807297178161204, 0.0, -0.0016615704968175765, 0.0, 0.0002205847835540428, 0.0, 0.00010299511280006164, 0.0, -0.0013026698353170627, 0.0, -0.021060030401547594, 0.0], [0.0, 0.001083581288353179, -0.0008683464296461078, 0.0011040705031850806, 0.0], [0.0, 0.0007724877671540648, 0.00022643213705317086, 0.0006377093136547202, 0.0]], "12": [[0.0, -0.030122279054435246, 0.00041712360160910854, 0.0010110004368179236, -0.0006737200424764173, -0.0005010987468705189, -1.8786410474533133e-05, -0.00046729996346968426, -0.0005192350531650556, -0.00014372096526082007, 0.0018956233505903568, -0.0578194900118129, 0.0], [0.0, -0.3326514871237876, 0.0, 0.020513925087857002, 0.0, -0.005782971240155921, 0.0, 0.0067390159016113855, 0.0, -0.018742295790755696, 0.0, 0.5177055894312071, 0.0], [0.0, -0.5768021206103316, 0.0, -0.007016633173264583, 0.0, 0.0007323297578805978, 0.0, 0.0007370414549187929, 0.0, 0.021076209209933538, 0.0, -0.14647804954958765, 0.0], [0.062199207332976056, 0.0006637474721885794, -0.03124149853223767, 0.051028851910990554, 0.003450599380971699, -0.03446619580007328, 0.2369895626963406, -0.012901932060447187, 0.0387415992215069, -0.05024064906549532, -0.009150767031245344, -0.057065766722331664, 0.6178946542989315, -0.04359582854041999, -0.2510723422815043, -0.004521077516824798, -0.020181229708263505, -0.025596628242210723, -0.15190306835818765, -0.026050531214548218, -0.017595542258035352], [0.0, -0.06928869090522427, 0.0, -0.0006191378342131006, 0.0, 0.0002621945873906576, 0.0, 4.3782798006877174e-05, 0.0, -5.293773649305226e-05, 0.0, 0.0030648367813159616, 0.0], [0.0, 0.0012657697765748432, -0.001035567385118755, 0.0010587356790240118, 0.0], [0.0, 0.0005041426012841023, 0.00019156972069523837, 0.0004552424842381582, 0.0]], "13": [[0.0, -0.042408053223219055, 0.001732888919251128, 0.0007108916776198751, -0.0003907502092216815, -0.00036835163424819335, 9.205886979429425e-05, -0.00040710696529615287, -0.0003539961551559084, 0.0004201315442581663, 0.0022404627579433907, -0.027060717776440986, 0.0], [0.0, -0.3598348856432126, 0.0, 0.013414525701633205, 0.0, -0.005436485182383997, 0.0, 0.006543589210582494, 0.0, -0.014980378245510365, 0.0, 0.37460581823659267, 0.0], [0.0, -0.1624787046833725, 0.0, 0.0008086261475086767, 0.0, 0.0015920245673549938, 0.0, 0.0018008357069682363, 0.0, 0.009997568273067987, 0.0, -0.5402776243450944, 0.0], [0.06621485478620179, -3.408606262542035e-05, -0.03000343513006778, 0.05702706122339912, -0.0009324277377973298, -0.034508689676640836, 0.2706088371113569, -0.024468400009287048, 0.05124017621326209, -0.04468970684760993, -0.000664821009338496, -0.05732635368809733, 0.4961603396557993, -0.03766273399424487, -0.21876450230365982, 0.156853127372807, 0.01317099359833468, -0.008127574784838108, -0.11553928292898691, -0.01368207184709726, -0.02995694329690459], [0.0, 0.004638478142600579, 0.0, -0.0008713944228881565, 0.0, 0.0002571841963233683, 0.0, 0.00019907502470584173, 0.0, -6.55285101240794e-05, 0.0, -0.0002989140429960491, 0.0], [0.0, 0.0008968470227383924, -0.001154296210125639, 0.0010656601598606238, 0.0], [0.0, 0.0003346376027180043, 0.00010647220499817424, 0.00021923310695439369, 0.0]], "14": [[0.0, -0.046063292573916205, 0.002547590487526556, 0.0005699928035138009, -0.00014232107565557143, -0.0003258331461021484, 0.0001059846589260426, -0.0003128962902300842, -0.0002644245610403297, -3.803622558652394e-05, 0.0015873500279009502, -0.03932315465791995, 0.0], [0.0, -0.38204876677877403, 0.0, 0.01296986489078742, 0.0, -0.005650705466441787, 0.0, 0.0060643615732115285, 0.0, -0.01667067390287347, 0.0, 0.3158441108499874, 0.0], [0.0, -0.11727284734080404, 0.0, 0.010308623584192975, 0.0, 0.002577621001753627, 0.0, 0.002077440391448906, 0.0, 0.018919641611926958, 0.0, -0.14832062145395136, 0.0], [0.07484358670275769, -0.00012436640645715263, -0.03135194903951547, 0.05815413765348081, -6.393476671292164e-05, -0.03621813081488457, 0.3029336222261786, -0.03569223425761084, 0.06402247197393372, -0.02270610978974958, 0.013607190525494452, -0.05700637510474253, 0.4113019118942738, -0.009670309495910264, -0.20079940628850382, 0.044051470229853285, -0.01613695305935958, -0.0262112882130704, -0.16519873628517465, 0.005967442828420362, -0.028384414888211168], [0.0, -0.007353900151088297, 0.0, -3.340308746366373e-05, 0.0, 0.0002651394247318629, 0.0, 0.0003842344101138852, 0.0, 0.0005364187320783758, 0.0, -0.020476663783375527, 0.0], [0.0, 0.00076667298303071, -0.0012166555094445094, 0.0008133784302126342, 0.0], [0.0, 0.00010545318606865141, 9.598102208976234e-05, 0.00019574329847036852, 0.0]]}
K852C = float(__import__('os').environ.get('K852C', '1'))   # K852: learned last-layer mean correction (spline in a; 256 training nets, held-out x0.9973)
_K852K = [-4.2, -3.5, -2.8, -2.1, -1.4, -0.7, -0.0, 0.7, 1.4, 2.1, 2.8, 3.5, 4.2]
_K852V1 = [0.0, -0.03578929631821508, 0.0012082012653737665, 0.0013373666334071748, 0.0003258018509130291, -0.00042186175481847215, -0.0001119499952784848, -0.00048052681859859673, 0.0001785361637757903, 0.0012262932835157407, 0.0009813286023877058, -0.042454189510272786, 0.0]
_K852V2 = [0.0, -0.4269316733300511, 0.0, 0.015451495101709518, 0.0, -0.006682015512844004, 0.0, 0.00687524152626353, 0.0, -0.018225297112652313, 0.0, 0.497025355058719, 0.0]
_K852V3 = [0.0, -0.2766479825034012, 0.0, 0.00963107229560019, 0.0, 0.0034660079199678637, 0.0, 0.003351541015274451, 0.0, 0.01207694425820187, 0.0, -0.2479336253012507, 0.0]
KAPE = float(__import__('os').environ.get('KAPE', '1.0'))
_K859S = {}; _K859P = [None]   # K859: per-layer source captures; previous layer (m, v, s, Phi, phi)
_K859L15 = [[0.07962838910770338, -0.0021048004834290555, -0.03353407851694284, 0.044379120831547055, 2.9540019620790674e-05, -0.04013271301502524, 0.32143928782617237, -0.04317637421926518, 0.07215784963844994, -0.0013493201919471888, 0.013063473346975782, -0.0805232078485079, 0.2515603675951085, -0.006246593352244785, -0.04878402101252905, 0.084728575195255, -0.020617797037145266, -0.01585390584079797, 0.10532427196938703, 0.002265171850077417, -0.040672580796476586], [0.0, -0.023741289202819985, 0.0, 6.379089772872215e-06, 0.0, 0.00018544188323247522, 0.0, 0.00020619875676009238, 0.0, 8.424722130093321e-05, 0.0, -0.02085540588571392, 0.0], [0.0, 0.0008042628055110883, -0.0011375791094109077, 0.0006639747667631043, 0.0], [0.0, 5.7852479064952306e-06, -0.00033283850572270976, 0.0002040441866878678, 0.0]]
K919 = float(__import__('os').environ.get('K919', '1'))   # K919 (10-12): CTX32 residual MLP corrector (per-neuron + 8 per-layer context inputs; k911, 80 held-out -0.725% MSE vs the linear table)
_K919W1 = [-0.44501230120658875, 0.029127338901162148, 0.4184509217739105, -0.1130107194185257, 0.07551655173301697, 0.36996573209762573, -0.14883318543434143, 0.028873613104224205, -0.14377540349960327, 0.17337587475776672, -0.03530421108007431, -0.20500235259532928, -0.15744344890117645, -0.013137214817106724, -0.007827259600162506, -0.013552380725741386, 0.006972124800086021, 0.14586202800273895, 0.18800053000450134, -0.13198204338550568, -0.22780045866966248, 0.19755205512046814, 0.06273705512285233, -0.20002955198287964, 0.07513979822397232, -0.1421382874250412, 0.020094148814678192, 0.10394921898841858, 0.1551162600517273, -0.39166712760925293, 0.02958075888454914, -0.5902233719825745, 0.1317632496356964, 0.00738205062225461, -0.15765826404094696, 0.2108701765537262, 0.4672730267047882, 0.18970265984535217, -0.011236611753702164, 0.1254986673593521, -0.24989306926727295, -0.07256077229976654, 0.01731213368475437, -0.09451819956302643, 0.02042265236377716, -0.16379056870937347, -0.1587609052658081, 0.1630045622587204, 0.0044183856807649136, 0.0012309909798204899, -0.10167832672595978, -0.06839413195848465, 0.18950724601745605, 0.17378705739974976, 0.17029604315757751, -0.06698699295520782, 0.11188007891178131, 0.032995935529470444, -0.014419999904930592, 0.09615038335323334, 0.04796142131090164, 0.038615599274635315, 0.043150097131729126, 0.19406309723854065, 0.023644348606467247, 0.15850716829299927, 0.03294197842478752, 0.19131417572498322, -0.041473764926195145, 0.12689128518104553, -0.15590517222881317, -0.07737299799919128, 0.05573529377579689, -0.2426469922065735, 0.8626812696456909, -0.0822659507393837, 0.009200144559144974, 0.0512075312435627, 0.04092061519622803, -0.20692016184329987, -0.24820920825004578, -0.10258915275335312, -0.2329690307378769, 0.10307192802429199, 0.04796843230724335, -0.1523708701133728, 0.03128673881292343, 0.029084565117955208, -0.06848634779453278, 0.08625374734401703, -0.299148291349411, -0.03272196650505066, 0.10043913871049881, -0.10739262402057648, -0.016081228852272034, -0.19171756505966187, 0.1359318196773529, -0.010778541676700115, 0.2351427674293518, 0.039699919521808624, -0.09789754450321198, -0.0901329442858696, -0.10792946070432663, -0.24869884550571442, -0.12305726110935211, 0.10534225404262543, -0.04261017590761185, 0.13370686769485474, 0.15318715572357178, -0.2100110799074173, 0.020651446655392647, 0.12856367230415344, 0.04250737652182579, -0.22415898740291595, -0.015742821618914604, -0.13841545581817627, 0.02521526627242565, -0.08461913466453552, 0.20247046649456024, -0.1500966101884842, -0.12710855901241302, -0.06378103792667389, 0.19520822167396545, -0.15232761204242706, -0.07228162884712219, 0.057666368782520294, -0.11980277299880981, -0.09805130958557129, 0.12203630059957504, -0.060615405440330505, 0.019845090806484222, -0.07827062904834747, -0.15719428658485413, 0.13023754954338074, 0.053009871393442154, 0.025582853704690933, -0.17220136523246765, -0.048736464232206345, -0.14466002583503723, -0.2339540272951126, -0.050986047834157944, -0.02140156738460064, 0.09548716992139816, -0.24216434359550476, -0.0740528479218483, -0.27221354842185974, -0.16690978407859802, 0.2557976543903351, 0.22050106525421143, 0.08758063614368439, 0.08848106861114502, -0.14715097844600677, -0.0773186981678009, 0.26499229669570923, -0.16435210406780243, 0.1979968398809433, -0.22831441462039948, -0.27719566226005554, 0.01794215850532055, -0.056825995445251465, 0.19506913423538208, 0.042069919407367706, 0.0016344903269782662, 0.22467361390590668, 0.08577881008386612, 0.19689062237739563, -4.958339559379965e-05, 0.14490395784378052, 0.1480056196451187, -0.09239999204874039, 0.13840463757514954, -0.0350787416100502, -0.11117003858089447, 0.12575332820415497, 0.09399068355560303, 0.17567797005176544, 0.07386203110218048, 0.1626674383878708, 0.12568500638008118, -0.00855510588735342, -0.10944447666406631, 0.06586819887161255, -0.10251407325267792, -0.14352227747440338, -0.27737367153167725, -0.07250116765499115, 0.17478126287460327, 0.08252053707838058, -0.12920446693897247, -0.1532898247241974, -0.0979146733880043, 0.10133039206266403, 0.18451695144176483, -0.09199843555688858, -0.056568216532468796, -0.021710220724344254, -0.15846771001815796, 0.24390074610710144, -0.047063879668712616, -0.13605128228664398, -0.030113065615296364, 0.17177170515060425, 0.15084208548069, 0.15883055329322815, 0.11268901079893112, -0.03573264554142952, 0.08818192780017853, 0.08405116945505142, 0.03981142118573189, 0.14757314324378967, 0.10752052068710327, 0.04126425087451935, 0.09349651634693146, 0.07079624384641647, 0.1861596703529358, 0.036855146288871765, 0.23582656681537628, 0.08507070690393448, 0.01974508911371231, -0.13765688240528107, -0.15539228916168213, -0.554189920425415, 0.8064395785331726, 0.03324465826153755, 0.2694491744041443, 0.2827646732330322, 0.02907969430088997, 0.09922628849744797, 0.20515160262584686, 0.08476270735263824, -0.11739552021026611, 0.04950952157378197, -0.08152266591787338, -0.004477112088352442, -0.05061173811554909, -0.13846206665039062, 0.1543944925069809, -0.0524519644677639, 0.12428133934736252, 0.08716902881860733, -0.11752526462078094, -0.005920507479459047, -0.010244758799672127, 0.06579028069972992, 0.15086166560649872, -0.025071175768971443, 0.018473420292139053, -0.13447053730487823, -0.0438915453851223, 0.0298024769872427, -0.09614472836256027, -0.22454597055912018, -0.30919158458709717, -0.14180436730384827, 0.059332769364118576, 0.14748117327690125, 0.043530870229005814, 0.3106667697429657, -0.05145251005887985, 0.238955557346344, 0.005826905835419893, -0.29581862688064575, -0.03604050725698471, -0.2583621144294739, -0.1921568065881729, -0.009447800926864147, 0.02547418512403965, -0.15357118844985962, -0.022887693718075752, -0.003938162699341774, 0.28443631529808044, 0.012416654266417027, -0.008214989677071571, 0.017853861674666405, 0.00457908445969224, -0.06176044046878815, -0.12808766961097717, -0.025725455954670906, -0.24905379116535187, 0.12870600819587708, -0.008276446722447872, -0.1331847906112671, -0.15784764289855957, 0.12003912031650543, -0.04253261163830757, -0.07362489402294159, 0.06971431523561478, -0.09926946461200714, -0.1053582951426506, 0.07157129794359207, 0.061342280358076096, -0.2500271797180176, -0.011205739341676235, -0.32768750190734863, -0.10625529289245605, 0.1741948127746582, -0.4556879997253418, 0.06100066378712654, 0.0877460315823555, 0.1394965499639511, -0.14322000741958618, 0.028431447222828865, -0.0017459153896197677, 0.026578184217214584, 0.08406013250350952, 0.2909602224826813, -0.05426546558737755, -0.05232918635010719, 0.02934359759092331, -0.05482206866145134, -0.05353149026632309, -0.055956706404685974, 0.03695229813456535, 0.07062767446041107, -0.044054653495550156, 0.013908951543271542, -0.1314202845096588, 0.04215482622385025, 0.1390032321214676, 0.27558064460754395, -0.31508252024650574, -0.06194085627794266, 0.05642815679311752, 0.24216485023498535, 0.2658749222755432, 0.29396191239356995, 0.20279757678508759, 0.07598460465669632, 0.0961945578455925, 0.18831247091293335, -0.03014289028942585, -0.2434389591217041, -0.26690220832824707, -0.3076395094394684, -0.020141802728176117, 0.31795409321784973, -0.14047162234783173, 0.24755845963954926, 0.15005595982074738, 0.010812434367835522, -0.018214672803878784, 0.15363050997257233, -0.16299183666706085, -0.1315896362066269, 0.14318612217903137, -0.042691804468631744, -0.014349748380482197, 0.009369506500661373, -0.04712706804275513, -0.10176868736743927, 0.024581681936979294, -0.05811205506324768, 0.06901177018880844, 0.06911610066890717, 0.12520535290241241, 0.10967371612787247, -0.16944964230060577, -0.2769095301628113, -0.09717649221420288, -0.04461514949798584, -0.23745857179164886, -0.0070082396268844604, -0.13176538050174713, -0.15147900581359863, 0.07313080132007599, 0.014200197532773018, 0.07474377006292343, 0.0705171748995781, 0.15588848292827606, 0.27715837955474854, -0.02671300433576107, 0.03435283899307251, 0.03231934458017349, -0.15081220865249634, 0.1750801056623459, -0.08851377665996552, -0.10995243489742279, 0.12810102105140686, -0.2542535364627838, 0.15913866460323334, 0.1254701316356659, 0.04532645642757416, -0.14140094816684723, 0.22345684468746185, 0.03792884573340416, 0.01760985516011715, -0.0694941058754921, -0.08102790266275406, 0.0930866003036499, -0.17738549411296844, -0.10081570595502853, -0.1237565353512764, 0.1443382352590561, -0.14544245600700378, -0.041821230202913284, -0.10110723227262497, 0.03371790051460266, -0.006192471832036972, -0.20825296640396118, -0.062000811100006104, -0.14668014645576477, -0.033100154250860214, -0.0011252241674810648, -0.4085102081298828, 0.139860600233078, -0.1498032957315445, 0.3551501929759979, 0.2671685218811035, -0.17081685364246368, -0.38076457381248474, -0.02548927627503872, -0.32376599311828613, -0.23602217435836792, -0.04497230425477028, 0.05698264762759209, 0.26944395899772644, 0.041060108691453934, -0.01581956446170807, -0.16674312949180603, -0.09469407051801682, 0.17080341279506683, -0.07106101512908936, -0.194426491856575, 0.09936457127332687, -0.05527176707983017, -0.02997184358537197, -0.16902408003807068, -0.15612562000751495, -0.08507484942674637, -0.29168862104415894, -0.25451287627220154, -0.09623084217309952, -0.0007069497951306403, -0.16077610850334167, -0.006027196999639273, -0.14462217688560486, -0.015279008075594902, 0.048210710287094116, -0.0008546484168618917, 0.07874143123626709, 0.18533293902873993, -0.06155277416110039, 0.1535581648349762, 0.3625456690788269, -0.3129785358905792, 0.010642020031809807, 0.3763643503189087, 0.12086359411478043, 0.3178161680698395, -0.03351488709449768, -0.027563832700252533, -0.008616559207439423, -0.052633512765169144, 0.03633161261677742, 0.008159189485013485, -0.17528311908245087, -0.18185798823833466, -0.008060827851295471, 0.017177995294332504, -0.14557263255119324, 0.02113463543355465, 0.03815656155347824, 0.06925228983163834, -0.17216938734054565, 0.07226021587848663, -0.08431459963321686, -0.12499131262302399, 0.018860621377825737, -0.21744516491889954, -0.022505929693579674, 0.030509591102600098, -0.09703545272350311, -0.09671244025230408, -0.1949218064546585, 0.038982193917036057, -0.12010109424591064, -0.0062981718219816685, -0.0989091619849205, 0.015265635214745998, 0.10896608978509903, 0.15522511303424835, -0.052427809685468674, -0.14253854751586914, 0.009478257037699223, 0.09215953946113586, 0.1551666408777237, -0.17314273118972778, -0.04675287753343582, -0.01585146225988865, 0.16079537570476532, -0.20380401611328125, 0.059476278722286224, -0.06832969188690186, -0.08653892576694489, 0.0013148486614227295, 0.21634899079799652, -0.14921656250953674, 0.029656697064638138, 0.10958518832921982, 0.01873033121228218, -0.16981010138988495, 0.1044904962182045, -0.09493652731180191, 0.04094274714589119, 0.021909747272729874, -0.10108351707458496, -0.04272804036736488, -0.10872726887464523, -0.08285858482122421, -0.196668341755867, -0.11890698224306107, -0.06551074981689453, -0.2028169482946396, 0.20107559859752655, -0.17105840146541595, -0.012643433175981045, 0.1901428997516632, 0.03863615170121193, -0.09706281870603561, 0.08490101993083954, -0.0983741357922554, 0.10532703250646591, 0.05735745653510094, -0.1465638130903244, 0.039272770285606384, 0.15634341537952423, -0.19096213579177856, -0.08795209228992462, 0.1897774487733841, -0.19016233086585999, 0.19850492477416992, 0.002070328686386347, 0.04630722478032112, 0.24877047538757324, -0.12482740730047226, 0.22128339111804962, -0.05547390505671501, 0.22347091138362885, -0.03622362017631531, 0.18525807559490204, -0.08669699728488922, -0.2104090452194214, 0.11144433915615082, 0.28262609243392944, 0.07619604468345642, -0.11260723322629929, 0.12189866602420807, 0.22311972081661224, 0.07574771344661713, 0.11248503625392914, -0.08093549311161041, 0.07832936197519302, -0.08367477357387543, -0.021061744540929794, -0.2638823986053467, 0.2221645712852478, 0.05783037096261978, -0.03151358291506767, 0.2011898010969162, 0.0044104414992034435, -0.15820743143558502, 0.0912674143910408, 0.17289206385612488, -0.03280812129378319, 0.2267749011516571, -0.2031666487455368, -0.03542310744524002, 0.12675327062606812, -0.09193252772092819, -0.015644419938325882, 0.11425997316837311, 0.026596013456583023, -0.018276292830705643, 0.12016868591308594, 0.09110094606876373, -0.07927031815052032, 0.18502509593963623, 0.058151181787252426, -0.13353726267814636, 0.2896849513053894, 0.08443430066108704, 0.253704696893692, 0.20175595581531525, 0.21018895506858826, 0.19010400772094727, 0.07962047308683395, 0.036609452217817307, -0.04834459349513054, 0.06408318877220154, 0.05468057841062546, -0.11380428075790405, -0.23780028522014618, -0.07576023042201996, -0.08370881527662277, -0.1535937786102295, 0.15966850519180298, -0.17436224222183228, 0.06720466166734695, 0.07960052788257599, -0.1200738400220871, 0.2720276713371277, -0.27353161573410034, -0.11828634887933731, 0.06272368878126144, -0.20478872954845428, 0.0447748564183712, -0.09660492837429047, -0.2591044306755066, -0.20066262781620026, 0.08139878511428833, 0.03529999032616615, 0.021494274958968163, 0.08167265355587006, 0.0037225319538265467, -0.07517612725496292, 0.11161325871944427, -0.05437279865145683, -0.08115673810243607, 0.0014031693572178483, -0.06938482820987701, -0.24715915322303772, 0.09419418126344681, 0.14475008845329285, 0.09715618938207626, -0.2760724127292633, 0.03899390250444412, -0.08779468387365341, 0.1867317110300064, 0.05621431767940521, -0.0044737220741808414, 0.16274742782115936, 0.008271678350865841, 0.022801700979471207, 0.08997959643602371, -0.1494893729686737, 0.0707123801112175, -0.003357499837875366, -0.05376052483916283, -0.059936173260211945, 0.15096257627010345, -0.13863112032413483, 0.09432574361562729, -0.15613968670368195, 0.11452531814575195, -0.052083805203437805, 0.13944576680660248, 0.18313947319984436, 0.21966369450092316, 0.22059205174446106, -0.08361552655696869, 0.0970161184668541, -0.15337704122066498, -0.19650161266326904, 0.2196526825428009, 0.021355945616960526, 0.10898880660533905, 0.1551007628440857, 0.1571943610906601, 0.2502702474594116, 0.2358323484659195, 0.20063628256320953, 0.08923839777708054, -0.03568209335207939, -0.024012072011828423, -0.36389946937561035, -0.6440474987030029, -0.10865674167871475, 0.05869738757610321, 0.034609872847795486, -0.38146132230758667, -0.0567404106259346, -0.09621217846870422, 0.12646549940109253, -0.0546623058617115, -0.10973858088254929, -0.1605307012796402, 0.05569041892886162, 0.08963510394096375, 0.13690733909606934, -0.16693547368049622, -0.16261528432369232, 0.17954324185848236, 0.035950955003499985, 0.030404964461922646, 0.12712636590003967, -0.023259969428181648, -0.13450360298156738, -0.013362875208258629, 0.08393369615077972, -0.17964647710323334, 0.021782824769616127, 0.17529413104057312, 0.1323237121105194, 0.2206438183784485, 0.208189457654953, -0.06667067110538483, -0.15467911958694458, -0.042262203991413116, 0.1315610110759735, 0.016468144953250885, -0.0431697815656662, 0.13260968029499054, -0.47574660181999207, -0.0625573992729187, 0.05243642255663872, -0.055501941591501236, -0.07580196112394333, -0.07285092025995255, -0.015223662368953228, 0.15262074768543243, -0.10548268258571625, -0.05088052898645401, -0.13803064823150635, 0.08819985389709473, -0.10091697424650192, 0.24056771397590637, -0.23101942241191864, -0.06038143113255501, 0.18453866243362427, 0.13851971924304962, 0.2014828473329544, 0.11552424728870392, -0.0347464345395565, -0.1215100958943367, 0.1532597839832306, 0.00816308706998825, 0.21421629190444946, 0.0895499438047409, 0.2279920130968094, 0.12717731297016144, 0.0707765594124794, 0.12858553230762482, 0.276848703622818, 0.033775802701711655, 0.11384057998657227, 0.15349918603897095, 0.003023406956344843, -0.1466936320066452, -0.2504771947860718, -0.5067463517189026, 0.04386081546545029, 0.10218346863985062, -0.18328912556171417, -0.19543592631816864, 0.09913083165884018, -0.30980849266052246, -0.022661758586764336, 0.016430938616394997, 0.01575259305536747, 0.12157339602708817, -0.23213209211826324, 0.042871031910181046, 0.013562561944127083, -0.04227137193083763, -0.142642080783844, 0.22771981358528137, 0.05200602114200592, 0.07308154553174973, 0.1115005686879158, 0.2527502775192261, -0.07148762047290802, 0.07880305498838425, 0.11060523986816406, -0.15451300144195557, 0.17476408183574677, 0.17740343511104584, 0.23830808699131012, 0.3094143569469452, 0.26443853974342346, 0.18576616048812866, 0.12815839052200317, 0.19706490635871887, 0.06595393270254135, 0.08346103131771088, -0.0008037678780965507, 0.05295760557055473, -0.4110574424266815, 0.21398814022541046, -0.09093412756919861, -0.15811152756214142, 0.13518819212913513, -0.2515100836753845, -0.13012410700321198, -0.16967149078845978, -0.046397339552640915, 0.33591726422309875, -0.23513947427272797, -0.03294169530272484, -0.23393642902374268, -0.006448796018958092, -0.07451821118593216, 0.05817839875817299, 0.022341188043355942, -0.14994539320468903, -0.17137204110622406, -0.14122654497623444, -0.16008920967578888, -0.11158424615859985, 0.12673678994178772, -0.1414414346218109, 0.007072847336530685, -0.18019011616706848, -0.17945776879787445, -0.21612925827503204, -0.23427452147006989, -0.08940183371305466, 0.003972220234572887, 0.11877339333295822, 0.20410066843032837, 0.14251641929149628, 0.1935279369354248, 0.03002306818962097, 0.19090960919857025, 0.36955878138542175, -0.2521825134754181, -0.23271049559116364, -0.18422482907772064, -0.04774639382958412, -0.20929181575775146, 0.08823386579751968, 0.09009691327810287, 0.023571956902742386, 0.14860913157463074, -0.004129584413021803, -0.0027474085800349712, -0.3186565935611725, -0.000309536000713706, 0.19029101729393005, -0.09038183838129044, -0.08903713524341583, -0.010367543436586857, 0.04487229511141777, -0.22811836004257202, -0.21141022443771362, 0.017884697765111923, 0.09801270067691803, 0.10050933808088303, -0.29546380043029785, -0.15484359860420227, 0.038844164460897446, -0.03842252120375633, -0.20062044262886047, 0.014375602826476097, 0.06997103989124298, 0.14522244036197662, 0.08610225468873978, 0.036273956298828125, 0.052075691521167755, 0.015412388369441032, 0.11243107914924622, 0.044699475169181824, 0.021315570920705795, -0.16716766357421875, -0.030439024791121483, 0.21780498325824738, -0.0541478767991066, -0.10896942764520645, -0.032964468002319336, -0.0037477146834135056, 0.48461514711380005, -0.4656137228012085, 0.03158123791217804, -0.011391058564186096, -0.11504459381103516, -0.0014269765233621001, 0.04092854633927345, -0.267228901386261, -0.09312035888433456, -0.11207786947488785, 0.004639164078980684, -0.03792499378323555, -0.12499338388442993, -0.01547563448548317, 0.20227788388729095, -0.16604533791542053, 0.05104483291506767, 0.0016077241161838174, -0.0606679804623127, -0.1292860060930252, -0.03689051792025566, 0.022577039897441864, -0.0545642264187336, 0.010820380412042141, -0.10670382529497147, -0.025769447907805443, 0.14175085723400116, 0.1820182055234909, 0.1098029613494873, -0.274470716714859, 0.06367620080709457, -0.5308976173400879, -0.10842536389827728, -0.558673083782196, -0.021435728296637535, -0.12776856124401093, 0.05572793632745743, -0.4558619558811188, 0.09217563271522522, 0.08269369602203369, -0.06857534497976303, -0.07305199652910233, 0.01669841818511486, -0.12814225256443024, 0.23081324994564056, -0.059180665761232376, -0.08558323234319687, -0.07834415137767792, -0.07371241599321365, -0.07574842125177383, 0.02650902047753334, 0.1282530128955841, 0.004233905114233494, -0.24257950484752655, -0.05064781382679939, -0.010167778469622135, 0.335794061422348, -0.17019812762737274, -0.4083041250705719, -0.08788704872131348, -0.494009792804718, -0.18879055976867676, -0.07140692323446274, -0.05085548013448715, 0.3076891005039215, -0.0755535364151001, -0.11371111869812012, -0.10334526002407074, 0.05494363233447075, 0.03245950862765312, -0.05598517134785652, 0.13477392494678497, -0.13120131194591522, -0.11753740906715393, 0.27618858218193054, -0.28061309456825256, -0.11677924543619156, -0.08846699446439743, -0.11649768799543381, 0.047691673040390015, -0.022252192720770836, -0.22573180496692657, 0.002030888805165887, -0.1951129287481308, -0.016108736395835876, 0.07004353404045105, -0.15749496221542358, -0.13006456196308136, 0.15847817063331604, 0.042272236198186874, -0.017221173271536827, -0.21364723145961761, -0.006029231008142233, -0.12034537643194199, 0.04433343559503555, 0.04665485396981239, -0.005950964987277985, 0.10880469530820847, -0.2349327802658081, 0.19407597184181213, -0.004930402152240276, 0.2282654047012329, -0.0013743404997512698, -0.2664141058921814, -0.03908924013376236, -0.3427799940109253, -0.04673883691430092, -0.37356340885162354, 0.19694970548152924, -0.268949031829834, -0.14762641489505768, -0.10741982609033585, 0.09217104315757751, -0.07928327471017838, 0.24468795955181122, 0.1260204017162323, -0.12885738909244537, 0.040269747376441956, 0.05967675894498825, 0.09561418741941452, -0.015861457213759422, 0.01716957800090313, -0.0005359386559575796, 0.13803593814373016, 0.1438644975423813, -0.11238273978233337, 0.08688080310821533, -0.02964291349053383, 0.12057525664567947, -0.03269916772842407, 0.15150196850299835, 0.15663638710975647, -0.04817778989672661, 0.41154101490974426, 0.0063424017280340195, 0.12676629424095154, -0.030716516077518463, 0.02886490523815155, -0.17189401388168335, -0.2102154642343521, 0.1558469533920288, 0.08128387480974197, -0.03606312721967697, 0.15903548896312714, 0.018361205235123634, -0.06114611774682999, 0.11913572251796722, 0.15037649869918823, 0.10215155780315399, 0.23360253870487213, 0.13768352568149567, -0.18210986256599426, 0.13581788539886475, 0.08966486155986786, -0.08952321857213974, 0.09981878101825714, -0.06349333375692368, -0.03236018121242523, 0.05976445600390434, 0.07879170030355453, -0.04587865620851517, -0.02211962640285492, 0.23949085175991058, -0.2030365765094757, 0.1571386307477951, 0.02255869470536709, 0.002335564699023962, 0.08954409509897232, 0.12621082365512848, 0.28955814242362976, 0.0938512533903122, 0.12588804960250854, -0.0157401692122221, 0.1707928329706192, -0.22086884081363678, -0.21576055884361267, -0.03828597068786621, 0.02571112848818302, 0.15967173874378204, -0.10864713788032532, 0.11291953921318054, -0.32804322242736816, -0.0892452597618103, 0.021824488416314125, -0.11545830219984055, 0.05488291010260582, 0.21444374322891235, -0.17136764526367188, 0.06489817798137665, -0.15189270675182343, -0.13560637831687927, 0.22437603771686554, 0.1262112259864807, -0.06836819648742676, -0.07511809468269348, 0.11375531554222107, 0.10986586660146713, 0.023989994078874588, 0.18539170920848846, -0.1514865905046463, 0.09333761036396027, 0.21797879040241241, -0.017904680222272873, 0.038611214607954025, 0.18935498595237732, 0.18184365332126617, 0.056108906865119934, 0.2213849127292633, -0.20364554226398468, -0.0311982873827219, 0.050652001053094864, 0.04030607268214226, -0.29471829533576965, -0.09943699091672897, -0.4638086259365082, 0.028198912739753723, -0.2804517447948456, -0.3289211690425873, -0.3434551954269409, -0.16588033735752106, -0.3499790132045746, 0.1262732744216919, -0.17812252044677734, -0.12638244032859802, 0.012324858456850052, 0.12987066805362701, 0.1318247765302658, 0.021141279488801956, 0.012965190224349499, 0.015766428783535957, 0.1565280556678772, 0.06592082977294922, 0.11584869772195816, 0.0904688835144043, 0.031098099425435066, 0.09769916534423828, -0.04648750275373459, 0.03818663954734802, 0.09586311131715775, 0.021311422809958458, 0.08199919760227203, 0.04059998318552971, 0.23785585165023804, 0.21457552909851074, 0.2172422856092453, 0.08363987505435944, -0.11737233400344849, 0.10790467262268066, -0.08812496066093445, 0.10218215733766556, -0.1268409937620163, -0.19172562658786774, -0.1974971890449524, -0.04483550414443016, 0.21601371467113495, 0.09794452041387558, -0.06262058764696121, -0.06911811977624893, 0.09723685681819916, 0.35677388310432434, -0.4678356945514679, -0.07125694304704666, 0.0469578318297863, -0.12112052738666534, 0.005250540561974049, 0.007443493232131004, -0.21798007190227509, 0.07581012696027756, -0.14416077733039856, 0.03934888169169426, 0.05140667408704758, 0.15266525745391846, -0.2063082903623581, -0.031696490943431854, -0.10147460550069809, -0.25999370217323303, -0.06151394918560982, -0.07273555546998978, -0.03694802150130272, -0.07039625197649002, -0.17222416400909424, 0.034572482109069824, -0.0014461746904999018, 0.07556919008493423, 0.2118617445230484, 0.09552473574876785, 0.023694274947047234, 0.16826753318309784, -0.11613153666257858, 0.25244101881980896, -0.16224871575832367, 0.04985092207789421, -0.3877840042114258, 0.14292725920677185, 0.05568762496113777, -0.07853750139474869, -0.14730305969715118, 0.09199870377779007, 0.06916496157646179, 0.2260313332080841, -0.08990904688835144, 0.06523207575082779, -0.138265460729599, 0.14823018014431, 0.053618863224983215, -0.029596135020256042, 0.0017660539597272873, 0.18600964546203613, -0.14572876691818237, -0.01136580016463995, 0.22564293444156647, -0.06620579212903976, 0.018813425675034523, 0.30463939905166626, 0.005907115992158651, 0.18165281414985657, 0.24473504722118378, 0.08343148231506348, -0.016859021037817, -0.21807117760181427, 0.03918633237481117, -0.13708335161209106, -0.1274619698524475, 0.2159789800643921, -0.18369829654693604]
_K919B1 = [-0.028941547498106956, 0.1064448282122612, -0.2331804782152176, -0.025568529963493347, 0.14435358345508575, 0.06269849836826324, -0.1591385453939438, -0.07073113322257996, 0.16916437447071075, -0.04347165301442146, 0.054544463753700256, -0.09035586565732956, 0.1254093050956726, -0.16727577149868011, 0.08473201841115952, -0.1286209523677826, -0.05546722561120987, -0.015641003847122192, -0.022271770983934402, 0.014827203005552292, -0.09466367959976196, -0.08429263532161713, 0.11254829168319702, 0.07587281614542007, -0.02692321315407753, -0.020060889422893524, 0.0926489531993866, 0.02342340722680092, -0.015366303734481335, 0.04537409916520119, 0.05531126260757446, 0.15694624185562134]
_K919W2 = [-0.29090869426727295, -0.19490589201450348, 0.0701095387339592, 0.2519260048866272, -0.30063340067863464, -0.21056510508060455, 0.07969709485769272, 0.15901923179626465, -0.20933187007904053, -0.013283474370837212, 0.13693445920944214, 0.2924387753009796, -0.14153887331485748, -0.008257693611085415, -0.059299685060977936, 0.06049733981490135, 0.22341209650039673, 0.005065046716481447, -0.22105242311954498, -0.00213650893419981, 0.09528149664402008, 0.21126222610473633, -0.038383107632398605, 0.272355318069458, 0.09773136675357819, -0.02602984942495823, 0.1228826716542244, -0.08455228805541992, 0.140864297747612, -0.025195349007844925, 0.14857611060142517, 0.037461526691913605, -0.14658227562904358, -0.09408781677484512, 0.15234091877937317, -0.0669761523604393, 0.16696390509605408, 0.050075381994247437, 0.0920245349407196, 0.04498601332306862, -0.05805705115199089, -0.05291462689638138, -0.11192554980516434, -0.298312783241272, 0.08584937453269958, -0.3115289807319641, 0.10787016898393631, 0.1984567791223526, -0.1341312676668167, 0.09517241269350052, 0.18233108520507812, 0.020313836634159088, 0.20550720393657684, -0.4362720549106598, -0.1830020397901535, -0.10107630491256714, -0.1951891928911209, -0.3058530390262604, 0.01804594323039055, 0.05860815569758415, -0.05478111281991005, -0.056883856654167175, -0.023357277736067772, -0.05408405885100365, 0.10628116875886917, -0.27554160356521606, -0.3417496085166931, 0.05390523001551628, -0.075277179479599, -0.09539787471294403, -0.10022066533565521, -0.2506982982158661, 0.18618766963481903, -0.05927459895610809, 0.21385519206523895, 0.08548887819051743, 0.0766029953956604, -0.052965376526117325, -0.201094850897789, -0.13218732178211212, 0.1493072509765625, 0.012053643353283405, -0.1638955920934677, 0.09392191469669342, -0.08052287995815277, 0.15258532762527466, 0.08556016534566879, 0.3507966995239258, -0.30087777972221375, 0.1427023857831955, -0.016087666153907776, -0.14862160384655, 0.11241031438112259, -0.08989503979682922, 0.04485055059194565, -0.08433335274457932, -0.2837671935558319, -0.29910561442375183, 0.029558777809143066, 0.12915484607219696, -0.34887734055519104, -0.16818572580814362, 0.05884217470884323, -0.0664772242307663, 0.24608564376831055, -0.1923937350511551, -0.16006529331207275, 0.03934786841273308, -0.02992047183215618, 0.07147400826215744, -0.20922566950321198, -0.2818734049797058, 0.3363713026046753, -0.13766518235206604, -0.1366933137178421, 0.13595940172672272, -0.0018186502857133746, 0.4067073464393616, -0.04297630861401558, 0.11355104297399521, -0.46302521228790283, 0.29148977994918823, -0.03689154237508774, 0.07071463018655777, -0.10504445433616638, 0.02401668392121792, 0.3756178319454193, 0.03838624805212021, 0.05904247984290123, -0.09401637315750122, -0.14571264386177063, -0.06490952521562576, -0.068153515458107, 0.0426846519112587, -0.1790899634361267, -0.16488049924373627, 0.2194276601076126, -0.15995147824287415, -0.14305420219898224, -0.15517427027225494, -0.3195320665836334, -0.2361578345298767, 0.0736856535077095, 0.023001059889793396, 0.074380062520504, 0.17993682622909546, 0.1762542575597763, 0.2264607697725296, 0.11567498743534088, -0.2957329750061035, 0.08165813237428665, -0.21180686354637146, 0.012284365482628345, -0.13678017258644104, 0.1413465440273285, 0.1504332274198532, 0.24286240339279175, -0.14266948401927948, -0.2733944356441498, 0.12648709118366241, -0.1492519974708557, 0.0734119862318039, -0.27946802973747253, -0.0693335011601448, 0.10598409920930862, 0.28604209423065186, -0.34473738074302673, 0.023419499397277832, 0.08629180490970612, -0.13137654960155487, -0.102349191904068, 0.038623180240392685, 0.013860134407877922, -0.1912357658147812, 0.07902928441762924, 0.05392187833786011, 0.07033857703208923, 0.010907984338700771, 0.1930830329656601, 0.22854408621788025, 0.19166803359985352, -0.20047546923160553, 0.1259050816297531, -0.3344448506832123, 0.01028434932231903, 0.007699510082602501, -0.01568143256008625, 0.03697340190410614, 0.20638450980186462, 0.041854534298181534, -0.17363353073596954, 0.053528789430856705, -0.3244207203388214, -0.2493586391210556, -0.11554140597581863, -0.13507871329784393, -0.08571377396583557, -0.0613044835627079, 0.12781208753585815, -0.2653144598007202, 0.0007122622337192297, -0.3577112555503845, -0.18424633145332336, 0.32631680369377136, -0.0007131211459636688, -0.07673251628875732, -0.18914826214313507, -0.09534379839897156, 0.15941017866134644, -0.14325670897960663, -0.12181402742862701, -0.01197587139904499, -0.22771823406219482, 0.31679263710975647, 0.045701369643211365, 0.2533165514469147, -0.42862480878829956, -0.07265805453062057, -0.04580187425017357, -0.0944414809346199, 0.0927463173866272, -0.281220406293869, 0.2529030442237854, -0.16412600874900818, -0.2567256987094879, -0.25621357560157776, -0.18280379474163055, 0.02661520056426525, -0.13531996309757233, -0.1927020400762558, 0.12681668996810913, -0.05826298147439957, -0.04612332582473755, 0.03490477800369263, 0.11774434894323349, 0.230314239859581, -0.17055253684520721, -0.14047512412071228, -0.17718826234340668, -0.12254630029201508, 0.2341209501028061, -0.0002391500456724316, -0.3066304922103882, 0.06939563900232315, -0.0511636845767498, 0.21485258638858795, -0.03542616218328476, 0.25785237550735474, -0.35448136925697327, 0.1611105054616928, 0.14109869301319122, -0.028976449742913246, -0.08114775270223618, -0.04951758682727814, 0.25029945373535156, -0.14745959639549255, -0.15374357998371124, 0.13256241381168365, -0.20303672552108765, -0.05066002905368805, 0.058966413140296936, 0.2966208755970001, -0.4136052131652832, -0.2020941972732544, 0.2544308602809906, -0.023000020533800125, -0.3097273111343384, -0.005874850321561098, -0.2326197475194931, -0.21461118757724762, 0.2867729961872101, 0.02856466732919216, -0.14944246411323547, 0.1564018726348877, 0.10712483525276184, 0.13686025142669678, 0.28839924931526184, -0.0898190289735794, 0.14405226707458496, -0.33440279960632324, -0.054274119436740875, -0.27666884660720825, 0.23728244006633759, 0.030816543847322464, 0.1735866218805313, 0.19414640963077545, -0.2820250988006592, 0.14048029482364655, -0.12379588186740875, 0.3400614559650421, 0.20072712004184723, 0.18091247975826263, 0.19211453199386597, 0.15489104390144348, -0.31198522448539734, 0.039940208196640015, -0.09882426261901855, -0.18767161667346954, 0.015962380915880203, -0.3677400052547455, 0.10437773168087006, 0.08724915981292725, 0.035177282989025116, -0.0995359942317009, -0.09985462576150894, -0.051758427172899246, 0.14369018375873566, 0.27053219079971313, 0.09509612619876862, -0.2769990861415863, -0.13940440118312836, -0.22155605256557465, -0.08321265131235123, -0.24573101103305817, 0.033128827810287476, -0.01809113100171089, 0.11661781370639801, 0.007813265547156334, -0.08676594495773315, -0.06096874922513962, 0.052009306848049164, 0.06957969814538956, -0.02981773018836975, 0.06624791026115417, -0.09095784276723862, -0.12945571541786194, 0.03164385259151459, -0.30451735854148865, -0.02163819409906864, 0.20670455694198608, 0.14481757581233978, 0.1265968680381775, 0.13674087822437286, 0.09700623154640198, 0.018391508609056473, -0.1435917466878891, -0.33445820212364197, -0.20157843828201294, -0.3010736107826233, -0.16026455163955688, -0.24330422282218933, -0.02423052303493023, 0.25999507308006287, -0.07757801562547684, -0.006093972362577915, 0.035377707332372665, -0.3986777067184448, 0.19663727283477783, -0.03719520568847656, -0.4716758131980896, 0.09281136095523834, -0.3448399007320404, -0.2154223769903183, 0.10391046851873398, 0.1525489091873169, 0.12730270624160767, 0.004886522889137268, 0.03644701465964317, 0.10308033227920532, -0.1373971402645111, 0.1802506297826767, 0.01073065772652626, -0.06052451208233833, -0.09445611387491226, 0.12175913155078888, -0.04698173329234123, -0.03697120398283005, 0.20909041166305542, -0.13834843039512634, 0.12538966536521912, -0.05796606466174126, -0.0001484005042584613, 0.15812735259532928, -0.10636340081691742, -0.05023942515254021, -0.19098711013793945, -0.23365268111228943, 0.05198065564036369, -0.04350188747048378, 0.1784602701663971, -0.07227065414190292, 0.15865418314933777, -0.11880838125944138, -0.12665285170078278, 0.28711187839508057, 0.1224597617983818, -0.3612934648990631, -0.2416878193616867, -0.24432052671909332, -0.09292018413543701, -0.08191726356744766, -0.3954310417175293, 0.1807028204202652, 0.2552894353866577, 0.20485928654670715, 0.08704342693090439, 0.2662450969219208, -0.15003187954425812, -0.0002754942688625306, -0.25756344199180603, 0.1793013960123062, -0.2596656084060669, -0.07050730288028717, -0.20418721437454224, -0.22224833071231842, 0.06729695200920105, 0.25971123576164246, 0.2546186149120331, -0.277302086353302, 0.16087594628334045, -0.2216978520154953, -0.06040743365883827, -0.3301202058792114, -0.3123336434364319, 0.31227758526802063, -0.042185958474874496, 0.019426647573709488, -0.03588744252920151, -0.1848573237657547, -0.10624390840530396, 0.1515771895647049, 0.18359170854091644, 0.02100858837366104, 0.07682815194129944, -0.03183722123503685, -0.06349747627973557, -0.0921734869480133, -0.25100359320640564, 0.08107390254735947, 0.12094015628099442, 0.20156966149806976, 0.21116626262664795, -0.21898382902145386, 0.06808333098888397, 0.2369322031736374, 0.23297856748104095, 0.0582929365336895, -0.10067223757505417, -0.04370223358273506, -0.09467408061027527, -0.13021089136600494, -0.1555132418870926, 0.13168075680732727, 0.19872534275054932, -0.021253157407045364, 0.09611741453409195, 0.0451393723487854, 0.037523459643125534, 0.036447636783123016, 0.1674525886774063, -0.2889252305030823, -0.0936347097158432, 0.16452713310718536, 0.023951919749379158, -0.3101050555706024, -0.025408916175365448, -0.09406549483537674, -0.012526502832770348, -0.048260632902383804, -0.15509256720542908, -0.19860446453094482, -0.05753975734114647, 0.16336317360401154, 0.10258769989013672, -0.026680318638682365, 0.012884010560810566, 0.1679239124059677, 0.017160071060061455, -0.10448850691318512, -0.15511098504066467, 0.18803420662879944, -0.014171578921377659, 0.10819339007139206, 0.07399927079677582, 0.00621898053213954, -0.05979554355144501, 0.11675360798835754, -0.041602663695812225, -0.11699778586626053, 0.06568541377782822, -0.28401684761047363, -0.003675182582810521, -0.011205547489225864, -0.13418179750442505, -0.3376888632774353, -0.06677815318107605, -0.08732171356678009, 0.013318480923771858, -0.03923742473125458, -0.13726022839546204, -0.09732694178819656, 0.22464996576309204, -0.08680210262537003, -0.08886440843343735, -0.017864035442471504, 0.03718003258109093, 0.2911432385444641, 0.03711802512407303, -0.27659544348716736, -0.11912699788808823, -0.21225681900978088, 0.09217070043087006, 0.13388971984386444, 0.33002400398254395, -0.4852433204650879, 0.2862384021282196, -0.12774090468883514, 0.09371966123580933, -0.04387176036834717, -0.16943956911563873, 0.26871851086616516, -0.1535792350769043, -0.0584239587187767, -0.07300755381584167, 0.21152804791927338, 0.0001395402941852808, -0.11901207268238068, 0.00397728243842721, -0.00805377122014761, 0.07815636694431305, 0.12304652482271194, -0.22131462395191193, 0.10463405400514603, -0.5663950443267822, -0.02204461768269539, -0.16619788110256195, -0.09034355729818344, 0.19293519854545593, -0.2011120319366455, 0.12503106892108917, 0.020492998883128166, 0.21172849833965302, 0.11923607438802719, -0.2633917033672333, -0.18030674755573273, -0.19404663145542145, -0.12994858622550964, 0.0295465849339962, 0.1366184800863266, 0.015539039857685566, -0.06210808828473091, -0.06500368565320969, -0.18147769570350647, -0.01252730656415224, 0.22540636360645294, -0.11919091641902924, 0.17785750329494476, 0.21957340836524963, -0.35571104288101196, -0.0011326714884489775, -0.28512710332870483, 0.030134662985801697, -0.0913894847035408, -0.0017786023672670126, 0.1316775679588318, 0.31236329674720764, 0.03977891802787781, -0.09822702407836914, 0.05541614815592766, -0.19162411987781525, 0.08657665550708771, -0.27484825253486633, -0.23402531445026398, 0.06550271809101105, -0.06813286989927292, 0.06456641852855682, -0.07087859511375427, 0.29534846544265747, -0.012599487788975239, -0.040204983204603195, -0.08520058542490005, 0.18232905864715576, -0.17762188613414764, -0.0263775996863842, 0.0017696236027404666, -0.15871387720108032, -0.042376354336738586, 0.16672475636005402, -0.1954348087310791, -0.02691654860973358, -0.006382579915225506, 0.11435604840517044, -0.31640684604644775, 0.10808350890874863, 0.04776512831449509, -0.04315359145402908, -0.12951341271400452, -0.1566144824028015, -0.25164562463760376, -0.29914751648902893, 0.25589287281036377, -0.07643765956163406, -0.08300904929637909, 0.1646297574043274, 0.14498674869537354, 0.26555633544921875, 0.06697986274957657, -0.07053269445896149, -0.11016809940338135, -0.3090919852256775, -0.04026930034160614, -0.048684295266866684, 0.0917748436331749, 0.05951719358563423, 0.025525182485580444, -0.07071228325366974, -0.15292853116989136, 0.04474649950861931, -0.10276113450527191, -0.09968020766973495, -0.09065746515989304, 0.12219405174255371, -0.12209343910217285, -0.28717219829559326, 0.08934449404478073, 0.1743597537279129, 0.08888818323612213, 0.07743888348340988, -0.01256097573786974, 0.20115944743156433, 0.10838120430707932, 0.019149214029312134, -0.21174374222755432, -0.20329968631267548, 0.12035311013460159, 0.03493163362145424, -0.1994059532880783, -0.16026662290096283, -0.14143504202365875, -0.054343316704034805, 0.07983700931072235, 0.12938064336776733, -0.05631418898701668, 0.3066081404685974, 0.08130691945552826, 0.0971359983086586, 0.051485393196344376, 0.018093517050147057, 0.2522379457950592, 0.09145211428403854, -0.07710303366184235, 0.07406368851661682, -0.16760890185832977, -0.016842257231473923, 0.14208146929740906, 0.3381287157535553, -0.023402607068419456, -0.16951864957809448, 0.07698728889226913, 0.038030222058296204, 0.011828853748738766, -0.29464253783226013, -0.20359158515930176, -0.05539797618985176, 0.00801816489547491, 0.22272798418998718, -0.09270916134119034, 0.2200729250907898, 0.06964252144098282, 0.02775874361395836, -0.08772662281990051, -0.05323461815714836, 0.014747856184840202, -0.21208879351615906, 0.10284016281366348, -0.016966499388217926, 0.13779161870479584, 0.007154294289648533, -0.06498900800943375, -0.008340615779161453, -0.12724356353282928, 0.09293022006750107, -0.18712449073791504, 0.022930214181542397, -0.16041035950183868, -0.014041748829185963, -0.006784265860915184, 0.14175933599472046, -0.3099789023399353, -0.07389707863330841, -0.0293780155479908, 0.06143975257873535, -0.2123657763004303, -0.057776324450969696, -0.02231706492602825, -0.14937497675418854, 0.28488218784332275, -0.01630217209458351, -0.18092723190784454, 0.2465602308511734, 0.03247097134590149, 0.27470913529396057, 0.22986353933811188, -0.22171367704868317, -0.08246059715747833, -0.062345441430807114, 0.019950728863477707, 0.008409223519265652, 0.10199794173240662, 0.051478736102581024, 0.1830344945192337, 0.016393614932894707, -0.27444353699684143, -0.042318977415561676, -0.07023217529058456, 0.08892859518527985, -0.17142610251903534, -0.19126398861408234, -0.05476749315857887, 0.17609070241451263, 0.034628208726644516, -0.08974845707416534, 0.17309850454330444, -0.07022847980260849, 0.05968543514609337, -0.33492013812065125, -0.128525510430336, -0.12837177515029907, -0.10763820260763168, 0.2324376255273819, -0.1011882945895195, 0.14603319764137268, -0.02523896098136902, 0.2849904000759125, 0.15595056116580963, -0.2134878933429718, -0.10346672683954239, -0.28256756067276, -0.05096506327390671, -0.3031867742538452, 0.08759846538305283, 0.23447854816913605, 0.10930478572845459, -0.09579358249902725, -0.21684668958187103, 0.12654918432235718, -0.18388348817825317, -0.16024182736873627, -0.04858279600739479, 0.27927613258361816, -0.23554596304893494, -0.1042894572019577, -0.05053560063242912, 0.23372116684913635, -0.035170044749975204, 0.006269514095038176, 0.1056351363658905, 0.16820970177650452, 0.21447069942951202, -0.12115465849637985, -0.16823501884937286, -0.007819014601409435, 0.11655891686677933, -0.21275468170642853, -0.26880723237991333, -0.21780171990394592, 0.14396312832832336, 0.20940206944942474, -0.03921610489487648, 0.29330480098724365, -0.027698606252670288, 0.02715674228966236, 0.2180897742509842, -0.12450389564037323, 0.007819759659469128, 0.25707846879959106, 0.28215503692626953, 0.19800965487957, 0.12667030096054077, -0.21451017260551453, -0.3437933921813965, -0.010950062423944473, -0.08532749116420746, 0.0030072848312556744, -0.06677025556564331, -0.10425831377506256, -0.030676888301968575, 0.17320075631141663, 0.09781066328287125, 0.2233864665031433, -0.00931582786142826, 0.08117375522851944, -0.27148187160491943, -0.12954175472259521, 0.15493503212928772, -0.23568283021450043, -0.017724711447954178, 0.026412026956677437, 0.015486429445445538, 0.04263313487172127, 0.1276504397392273, 0.11353730410337448, -0.3520662188529968, 0.18591751158237457, -0.33298659324645996, 0.10044851899147034, -0.043132178485393524, -0.06784781068563461, 0.1317099630832672, -0.25261810421943665, 0.113346166908741, -0.15044483542442322, -0.23445767164230347, 0.06302343308925629, -0.25679507851600647, -0.12857480347156525, -0.00669644121080637, 0.14351345598697662, -0.11274605989456177, 0.2886381149291992, 0.1100437119603157, 0.13801003992557526, 0.14369456470012665, -0.0466923825442791, -0.28068846464157104, -0.06623905897140503, 0.254443883895874, -0.1881437748670578, 0.05388210713863373, 0.013023505918681622, 0.07707436382770538, 0.2412378340959549, 0.13608990609645844, 0.2102699726819992, -0.25931495428085327, 0.029528673738241196, -0.15445543825626373, -0.021501725539565086, -0.013841462321579456, 0.025815119966864586, 0.05467432364821434, 0.11888987571001053, -0.23251232504844666, -0.054743871092796326, 0.03945089876651764, 0.1343885213136673, 0.27930209040641785, 0.18238867819309235, -0.023978710174560547, -0.04506153240799904, -0.027746474370360374, 0.0907534807920456, -0.11909779161214828, -0.24355857074260712, -0.07396245002746582, 0.01234340202063322, 0.2508403956890106, -0.11880834400653839, -0.10798787325620651, 0.2617451250553131, 0.28581833839416504, 0.15192845463752747, 0.0031387743074446917, -0.020024115219712257, 0.1482289582490921, -0.2157072126865387, -0.004685447551310062, -0.008729205466806889, 0.09248469024896622, 0.20303186774253845, -0.2697252631187439, 0.11938649415969849, -0.14337344467639923, -0.06177686154842377, -0.03257621452212334, -0.11403699964284897, 0.021675635129213333, -0.17722754180431366, -0.1659683883190155, -0.1531335860490799, 0.015482204034924507, 0.0581529438495636, 0.12676706910133362, 0.018410684540867805, -0.1707586646080017, 0.17151802778244019, -0.06411521136760712, 0.06579124182462692, -0.1142314150929451, -0.2787299156188965, -0.011497250758111477, -0.15650148689746857, -0.3400838077068329, -0.1210949495434761, -0.1710515171289444, 0.24556158483028412, 0.1652880758047104, 0.060899537056684494, -0.372543066740036, 0.13308066129684448, -0.18726801872253418, 0.04547112062573433, -0.09625891596078873, -0.3468940258026123, 0.32690924406051636, -0.26604586839675903, -0.06160189211368561, 0.0030031881760805845, 0.10578536242246628, 0.24165840446949005, -0.0920577347278595, -0.22651124000549316, -0.09795492887496948, 0.2727939188480377, -0.12290080636739731, 0.03346860781311989, 0.1652551293373108, 0.3259713649749756, 0.23326024413108826, -0.10686362534761429, -0.0032716437708586454, 0.10488356649875641, 0.010508282110095024, -0.19156648218631744, -0.15894562005996704, 0.07328654080629349, -0.04987255483865738, 0.1635569930076599, 0.12340161204338074, 0.2745223641395569, 0.027278561145067215, 0.04953641816973686, 0.19381769001483917, -0.14998053014278412, 0.1313066929578781, 0.11899060010910034, 0.14459142088890076, 0.21347272396087646, -0.37070104479789734, -0.19199828803539276, -0.02469879388809204, -0.1491505354642868, -0.20789381861686707, -0.08491218835115433, 0.0747259110212326, -0.14332976937294006, -0.0322704091668129, -0.23319312930107117, -0.11168684810400009, 0.03947322815656662, 0.04195326566696167, -0.03785751387476921, -0.25867462158203125, -0.14708033204078674, 0.1048562154173851, 0.00536763621494174, -0.34098073840141296, 0.0955839455127716, -0.2833815813064575, 0.35263490676879883, 0.10835950821638107, 0.22974078357219696, -0.27132660150527954, -0.11317024379968643, -0.3434184491634369, 0.007846277207136154, -0.03450387343764305, -0.2924676835536957, 0.08937142044305801, -0.24710075557231903, 0.20123782753944397, -0.19981740415096283, -0.4644666910171509, 0.10266302525997162, -0.1086854338645935, -0.1506260186433792, -0.3687036335468292, -0.054629042744636536, 0.2440095692873001, 0.05589566007256508, 0.32186397910118103, 0.13581259548664093, 0.2630515396595001, 0.016318071633577347, -0.23575113713741302, -0.09222975373268127, 0.09769290685653687, -0.12666131556034088, -0.13358169794082642, -0.19841305911540985, 0.0050222123973071575, 0.38413703441619873, 0.10680928826332092, 0.2684716284275055, -0.37397632002830505, 0.12206308543682098, -0.1516575664281845, -0.015686700120568275, -0.1833411455154419, -0.1856159269809723, 0.10142400115728378, -0.09617415070533752, 0.026042509824037552, -0.1651296615600586, -0.042530421167612076, -0.17770953476428986, -0.26970013976097107, -0.14427147805690765, -0.23086930811405182, -0.08198849111795425, -0.04813568294048309, 0.07691235095262527, 0.008858466520905495, 0.18593010306358337, 0.20077764987945557, 0.09378118067979813, 0.06545029580593109, -0.14046719670295715, -0.11132173985242844, -0.14032453298568726, -0.3904358446598053, -0.058996547013521194, -0.2765256464481354, 0.06648469716310501, 0.25599509477615356, 0.1522666960954666, -0.3114037811756134, 0.1753448098897934, -0.24505597352981567, -0.13966436684131622, 0.007062072865664959, -0.147930309176445, 0.13440276682376862, -0.27011772990226746]
_K919B2 = [0.030706772580742836, 0.09596458077430725, -0.07639578729867935, -0.04668070375919342, 0.03506290540099144, 0.11957675963640213, 0.04637681320309639, 0.13986828923225403, 0.2209518402814865, 0.11480498313903809, -0.09582960605621338, -0.05460445210337639, -0.0034440879244357347, 0.02721255272626877, -0.026039958000183105, -0.1440245509147644, 0.03278033807873726, -0.11292237043380737, 0.10909368842840195, -0.08280005306005478, -0.003306843340396881, 0.10062135756015778, 0.08852595090866089, 0.013404150493443012, 0.053376659750938416, -0.10592731833457947, 0.07846260815858841, 0.025783423334360123, -0.15778663754463196, 0.05463042110204697, -0.07012055814266205, -0.030784139409661293]
_K919WO = [-0.1804541051387787, 0.19445624947547913, -0.21471253037452698, -0.30939579010009766, 0.20598828792572021, 0.10874311625957489, -0.2591829299926758, -0.10959997773170471, 0.2104012370109558, 0.1980944126844406, -0.16267834603786469, 0.055672649294137955, -0.26246076822280884, 0.05235865339636803, 0.04860523343086243, -0.17023928463459015, 0.21451827883720398, -0.11651423573493958, 0.22590422630310059, -0.16479316353797913, 0.06920196861028671, 0.1348179578781128, 0.18574459850788116, -0.20614641904830933, -0.11316109448671341, -0.14431250095367432, 0.16214245557785034, -0.2648768723011017, -0.11217918246984482, -0.24803423881530762, -0.34404003620147705, -0.20187918841838837]
_K919BO = [0.017515840008854866]
_K919MU = [8.041209366638213e-05, -0.49229416251182556, 0.0042625064961612225, 0.03676190227270126, 0.004257936496287584, -7.049093255773187e-05, 6.989153189351782e-05, 0.037404146045446396, -0.006253462750464678, 0.0042485385201871395, 0.001470946124754846, -0.011779043823480606, 0.5630269646644592, 0.4554705321788788]
_K919SD = [2.193692684173584, 0.3272407352924347, 0.04712218791246414, 0.014820613898336887, 0.042588815093040466, 0.0209363866597414, 0.018039509654045105, 0.01480545848608017, 0.014870651066303253, 0.014656775631010532, 0.004299446940422058, 0.11491458117961884, 0.23762297630310059, 0.2493651956319809]
_K919MUC = [8.044971036724746e-05, 2.0839009284973145, 0.0042571877129375935, 0.04412339627742767, 0.0366525799036026, 0.006659757345914841, 0.40592527389526367, 0.16501115262508392]
_K919SDC = [0.06912725418806076, 0.752862274646759, 0.004721423145383596, 0.017169347032904625, 0.012848363257944584, 0.0036707252729684114, 0.1782505214214325, 0.09058395773172379]
_K919OS = [3.714367630891502e-05, 4.1607258026488125e-05, 4.3569358240347356e-05, 5.476898513734341e-05, 7.377401198027655e-05, 7.246719906106591e-05, 8.388348942389712e-05, 0.00010777787247207016, 0.00011245728092035279, 0.00015223596710711718, 0.00017967172607313842, 0.00018056499538943172, 0.0001934703323058784, 0.0002152526139980182, 0.00023029668955132365]
_K919CLIP = 8.0
_K929C = {}   # K929 (request diet): per-predict constant arrays, created on first use (cleared at predict start)
_K929L = {}   # K929: per-layer shared values, each stored with the input arrays it was computed from (compared by identity)
_K929W = [None, None]   # K929: (W, W * W) of the current layer
_K929P = [None]   # K929: (the _K859P tuple, that layer's w[(0, 1)], a, |a|): eh = pm pP + ps pp IS w01 = s phi + m Phi (one sum, operands swapped), pa = pm / ps IS a = m / s


def _k929pv():   # K929: _K929P describes the layer _K859P describes
    return _K929P[0] is not None and _K929P[0][0] is _K859P[0]


def _k929f32(x):   # K929: x.astype(f32) is a pure copy when x is already float32; the values are the same either way
    return x if str(x.dtype) == 'float32' else x.astype(f32)


def _k929c(key, f):   # K929: one constant array per predict
    v = _K929C.get(key)
    if v is None:
        v = _K929C[key] = f()
    return v


def _k929m(key, refs, f):   # K929: one value per layer; recomputed whenever an input array is a different object
    v = _K929L.get(key)
    if v is None or len(v[0]) != len(refs) or any(x is not y for x, y in zip(v[0], refs)):
        v = _K929L[key] = (refs, f())
    return v[1]


def _k929ww(W):   # K929: W * W once per layer (gv, the kappa4 core diagonal, the K859 / K919 pair-share terms)
    if _K929W[0] is not W:
        _K929W[0], _K929W[1] = W, W * W
    return _K929W[1]


def _k929aa(a): return _k929m('aa', (a,), lambda: a * a)
def _k929ss(s): return _k929m('ss', (s,), lambda: s * s)
def _k929s3(s): return _k929m('s3', (s,), lambda: _k929ss(s) * s)   # (s * s) * s, the order of s * s * s
def _k929vv(v): return _k929m('vv', (v,), lambda: v * v)
def _k929phs(phi, s): return _k929m('phs', (phi, s), lambda: phi * s)
def _k929abs(a): return _k929m('absa', (a,), lambda: fnp.abs(a))
def _k929z1(): return _k929c('z1', lambda: fnp.zeros((1,), dtype=f32))
def _k929k852k(): return _k929c('k852k', lambda: fnp.asarray(_K852K, dtype=f32))


def _k929pkc(depth):   # K929: the mu, pk2..pk4 coefficient columns (2, 4, 1) of every layer, one array per predict
    return _k929c('pkc', lambda: fnp.unstack(fnp.asarray([[[[_kv(K546K3MU, l) / 6.0], [_kv(K546K3P, l) * 2.0 / 6.0], [_kv(K546K3P, l) / 6.0], [_kv(K546K3P, l) / 6.0]],
                                                           [[_kv(K546K4MU, l) / 24.0], [_kv(K546K4P, l) * 2.0 / 24.0], [_kv(K546K4P, l) / 24.0], [_kv(K546K4P, l) / 24.0]]]
                                                          for l in range(depth)], dtype=f32)))


def _k929tabs():   # K929: every layer's interp tables and K860 source coefficients as three arrays, created once per predict
    rows = {li: (t[0], t[1], t[2], t[4], t[5], t[6], t[3]) for li, t in ((li, _K853T.get(str(li))) for li in _K853L) if t is not None}
    rows['last'] = (_K852V1, _K852V2, _K852V3, _K859L15[1], _K859L15[2], _K859L15[3], _K859L15[0])
    nk = len(_K852K)
    rows = {k: r for k, r in rows.items() if all(x is not None for x in r) and all(len(x) == nk for x in r[:4]) and len(r[4]) == 5 and len(r[5]) == 5 and len(r[6]) == 21}
    keys = list(rows)
    if not keys:
        return {}
    UB = fnp.unstack(fnp.asarray([[rows[k][0], rows[k][1], rows[k][2], rows[k][3]] for k in keys], dtype=f32))
    UG = fnp.unstack(fnp.asarray([[rows[k][4], rows[k][5]] for k in keys], dtype=f32))
    US = fnp.unstack(fnp.asarray([[[[rows[k][6][3 * q + j]] for q in range(7)] for j in range(3)] for k in keys], dtype=f32))
    return {k: (UB[i], UG[i], US[i]) for i, k in enumerate(keys)}


def _k929tab(key):   # K929: (t0, t1, t2, F, G1, G2, C0, C1, C2) arrays of one layer ('last' for the final layer), or None
    r = _k929c('tabs', _k929tabs).get(key)
    if r is None:
        return None
    return tuple(fnp.unstack(r[0])) + tuple(fnp.unstack(r[1])) + tuple(fnp.unstack(r[2]))


def _k929w1():   # K929: the K919 first-layer pieces once per predict (the same views of the same array)
    W1 = fnp.reshape(fnp.asarray(_K919W1, dtype=f32), (32, 37))
    return fnp.transpose(W1[:, :14]), W1[:, 14:22], fnp.unstack(W1, axis=1), fnp.asarray(_K919B1, dtype=f32)


def _k919(l, a, phi, s, v, k3, k4, W):   # K919: x = [clip((f - mu)/sd), clip((ctx - mu_c)/sd_c), onehot(l)], g = Wo gelu(W2 gelu(W1 x + b1) + b2) + bo
    pm, pv, ps, pP, pp = _K859P[0]
    _ref = (W, v, _K859P[0])
    _shv = _K929L.get('k859v')   # K929: _k859x ran first in this layer with the same inputs: its vh, W*W, fo, fk, fn ARE these
    if _shv is not None and all(x is y for x, y in zip(_shv[0], _ref)):
        vh, WW, fo = _shv[1]
    else:
        eh = _K929P[0][1] if _k929pv() else pm * pP + ps * pp; vh = fnp.maximum((pm * pm + pv) * pP + pm * ps * pp - eh * eh, _c(0.0)); WW = _k929ww(W)
        fo = _c(1.0) - fnp.einsum('i,ia->a', vh, WW) / v
    _shk = _K929L.get('k859k')
    if _shk is not None and all(x is y for x, y in zip(_shk[0], _ref)):
        fk, fn = _shk[1]
    else:
        pa = pm / ps
        fk = fnp.einsum('i,ia->a', vh * (fnp.abs(pa) <= _c(1.5)).astype(f32), WW) / v
        fn = fnp.einsum('i,ia->a', vh * (pa > _c(1.5)).astype(f32), WW) / v
    s3 = _k929s3(s); s4 = _k929vv(v); q3 = k3 / s3; q4 = k4 / s4
    _shd = _K929L.get('k859d')   # K929: the 7 source rows [k3y, k3yo - k3y, k3 - k3yo, k4c, k4b - k4c, k4s - k4b, k4 - k4s] (zeros where absent)
    if _shd is not None and _shd[0][0] is k3 and _shd[0][1] is k4:
        D = _shd[1]
    else:
        g = _K859S.get; z = lambda q: fnp.zeros_like(a) if q is None else q
        k3y, k3yo, k4c, k4b, k4s = z(g('k3y')), z(g('k3yo')), z(g('k4c')), z(g('k4b')), z(g('k4s'))
        D = fnp.stack([k3y, k3yo - k3y, k3 - k3yo, k4c, k4b - k4c, k4s - k4b, k4 - k4s])
    F = fnp.stack([a, fnp.log(s), q3, q4, *fnp.unstack(D / fnp.stack([s3, s3, s3, s4, s4, s4, s4])), fo, fk, fn], axis=1)
    X = fnp.clip((F - _k929c('mu919', lambda: fnp.asarray(_K919MU, dtype=f32))) / _k929c('sd919', lambda: fnp.asarray(_K919SD, dtype=f32)), _c(-_K919CLIP), _c(_K919CLIP))
    _ab = _k929abs(a)
    C8 = fnp.stack([fnp.mean(a), fnp.std(a), fnp.mean(q3), fnp.std(q3), fnp.mean(q4), fnp.std(q4), fnp.mean((_ab < _c(1.0)).astype(f32)), fnp.mean((a > _c(2.0)).astype(f32))])
    CN = fnp.clip((_k929f32(C8) - _k929c('muc919', lambda: fnp.asarray(_K919MUC, dtype=f32))) / _k929c('sdc919', lambda: fnp.asarray(_K919SDC, dtype=f32)), _c(-_K919CLIP), _c(_K919CLIP))
    W1t, W1c, W1l, B1 = _k929c('w1', _k929w1)
    h = X @ W1t + (B1 + W1c @ CN + W1l[21 + l])
    h = h * _k929f32(flops.stats.norm.cdf(h))
    h = h @ _k929c('w2t', lambda: fnp.transpose(fnp.reshape(fnp.asarray(_K919W2, dtype=f32), (32, 32)))) + _k929c('b2', lambda: fnp.asarray(_K919B2, dtype=f32))
    h = h * _k929f32(flops.stats.norm.cdf(h))
    o = h @ _k929c('wo', lambda: fnp.asarray(_K919WO, dtype=f32)) + _c(_K919BO[0])
    return _k929phs(phi, s) * o * _c(_K919OS[l - 1] * K919 * _kv(K546K919S, l))   # K1021: K546K919S folds into the same constant
def _k859x(S, F, a, phi, s, v, k3, k4, W, G1=None, G2=None, tab=None):   # K859: per-source skew/kurt mean terms + pair-share term (zeros where a capture is absent)
    g = _K859S.get; k3y, k3yo, k4c, k4b, k4s = g('k3y'), g('k3yo'), g('k4c'), g('k4b'), g('k4s')
    z = lambda x: 0.0 if x is None else x
    a2 = _k929aa(a)
    # K929: the 7 per-source coefficients cf(q) = S[3q] + a S[3q+1] + a2 S[3q+2] as ONE (7, n) computation, and the 7 source
    # products z * cf(q) as one (7, n) product: every element sees the same operations in the same order as the per-q expressions
    C0, C1, C2 = tab[6:9] if tab is not None else fnp.unstack(fnp.asarray([[[S[3 * q + j]] for q in range(7)] for j in range(3)], dtype=f32))
    CF = C0 + a * C1 + a2 * C2
    zr = []
    def _r(x):   # a python 0.0 operand (absent capture) becomes a zeros row: 0.0 * cf == zeros * cf bitwise
        if not isinstance(x, float):
            return x
        if not zr:
            zr.append(fnp.zeros_like(a))
        return zr[0]
    D = fnp.stack([_r(z(k3y)), _r(z(k3yo) - z(k3y)), _r(k3 - z(k3yo)), _r(z(k4c)), _r(z(k4b) - z(k4c)), _r(z(k4s) - z(k4b)), _r(k4 - z(k4s))])
    _K929L['k859d'] = ((k3, k4), D)
    p0, p1, p2, p3, p4, p5, p6 = fnp.unstack(D * CF)
    r3 = p0 + p1 + p2
    r4 = p3 + p4 + p5 + p6
    out = r3 * (_k929m('aphi', (a, phi), lambda: a * phi) / _k929ss(s)) * _c(-1.0 / 6.0) + r4 * (_k929m('am1', (a,), lambda: a2 - _c(1.0)) * phi / _k929s3(s)) * _c(1.0 / 24.0)
    if _K859P[0] is not None and any(F):
        pm, pv, ps, pP, pp = _K859P[0]
        eh = _K929P[0][1] if _k929pv() else pm * pP + ps * pp
        vh = fnp.maximum((pm * pm + pv) * pP + pm * ps * pp - eh * eh, _c(0.0))
        WW = _k929ww(W)
        fo = _c(1.0) - fnp.einsum("i,ia->a", vh, WW) / v
        _K929L['k859v'] = ((W, v, _K859P[0]), (vh, WW, fo))
        phs = _k929phs(phi, s)
        out = out + phs * fo * fnp.interp(a, _k929k852k(), tab[3] if tab is not None else fnp.asarray(F, dtype=f32)).astype(f32)
        if G1 is not None:   # K860: pair share split by the input neurons' class (|a_prev| <= 1.5 kink, a_prev > 1.5 on)
            pa = _K929P[0][2] if _k929pv() else pm / ps; k5 = _k929c('k5', lambda: fnp.asarray([-3.0, -1.5, 0.0, 1.5, 3.0], dtype=f32))
            fk = fnp.einsum("i,ia->a", vh * ((_K929P[0][3] if _k929pv() else fnp.abs(pa)) <= _c(1.5)).astype(f32), WW) / v
            fn = fnp.einsum("i,ia->a", vh * (pa > _c(1.5)).astype(f32), WW) / v
            _K929L['k859k'] = ((W, v, _K859P[0]), (fk, fn))
            out = out + phs * (fk * fnp.interp(a, k5, tab[4] if tab is not None else fnp.asarray(G1, dtype=f32)).astype(f32) + fn * fnp.interp(a, k5, tab[5] if tab is not None else fnp.asarray(G2, dtype=f32)).astype(f32))
    return out   # K834: Edgeworth birth coefficient strength (K832, 112 nets -0.1% MSE)


K957 = int(__import__('os').environ.get('K957', '1'))   # K957 (10-13, kit/k995_k950.py): exact server-call diet (merged view chains, one split per block list; same values, same flops; 0 = the input file bit-identical)


def _k957mpt(X, rows, cols, L, tp):   # K957: fnp.transpose(_mperm(X, rows, cols, L), tp) as ONE transpose (same view)
    v = fnp.reshape(X, [2] * L + [rows >> L] + [2] * L + [cols >> L])
    perm = []
    for t in range(L):
        perm += [t, L + 1 + t]
    perm += [L, 2 * L + 1]
    return fnp.transpose(v, [perm[t] for t in tp])


def _k957cols(X, offs):   # K957: the column views X[:, a:b] between consecutive offsets (0, offs..., end) in ONE split
    w = int(X.shape[1])
    if offs and offs[-1] >= w:
        offs = offs[:-1]
    return fnp.split(X, offs, axis=1)


def _msmN8(A, B, L, out=None):
    """K815: _msmN6 with the LEAF level in the Karstadt-Schwartz basis (3 + 3 + 6 additions instead of Winograd's 4 + 4 + 7).
    psi on the leaf bit pair is applied while A and B are copied into their slot buffers and psi^-1 while the result is
    copied out (the same billed elements as the plain copies), the leaf runs K793's in-place KS slots, and the outer levels
    stay Winograd: they act on the other bit pairs, so they commute with psi. Exact; rounding differs from _msmN6."""
    m, k = A.shape
    n = B.shape[1]
    m0, k0, n0 = m >> L, k >> L, n >> L
    N = L - 1
    q4 = (slice(0, 4),) * L
    key = ("N8", L, m, k)
    BA = _K48A.get(key) if _K48A is not None else None
    if BA is None:
        BA = fnp.empty((7,) * L + (m0, k0), dtype=A.dtype)
        x11, x12, x21, x22 = _q4ax(_mperm(A, m, k, L), 2 * N)
        if K957:   # K957 D1: the leaf pair as one axis of 4 (same view, same billed reshape), one unstack
            y11, y12, y21, y22 = fnp.unstack(fnp.reshape(BA[q4], [2, 2] * N + [4, m0, k0]), axis=2 * N)
        else:
            y11, y12, y21, y22 = _q4ax(fnp.reshape(BA[q4], [2, 2] * L + [m0, k0]), 2 * N)
        fnp.positive(x11, out=y11)
        fnp.subtract(x21, x22, out=y21)
        fnp.add(x12, x22, out=y22)
        fnp.subtract(y22, x21, out=y12)
        for l in range(N):
            a = fnp.unstack(_sv(BA, (slice(None),) * (l + 1) + (slice(0, 4),) * (L - 1 - l)), axis=l)
            fnp.add(a[2], a[3], out=a[4])
            fnp.subtract(a[4], a[0], out=a[5])
            fnp.subtract(a[0], a[2], out=a[6])
            fnp.subtract(a[1], a[5], out=a[2])
        a = fnp.unstack(BA, axis=N)   # leaf, psi basis, natural quadrant order: e2, e3, e7 into slots 4..6
        fnp.subtract(a[1], a[3], out=a[4])
        fnp.add(a[1], a[2], out=a[5])
        fnp.subtract(a[0], a[1], out=a[6])
        if _K48A is not None:
            _K48A[key] = BA
    BB = fnp.empty((7,) * L + (k0, n0), dtype=B.dtype)
    if K957:   # K957 D2: the leaf pair as one axis of 4 (same billed reshape), one unstack
        x11, x12, x21, x22 = fnp.unstack(fnp.reshape(_mperm(B, k, n, L)[_k480_bidx(L)], [4] * N + [4, k0, n0]), axis=N)
    else:
        G = fnp.reshape(_mperm(B, k, n, L)[_k480_bidx(L)], [4] * N + [2, 2, k0, n0])   # outer levels in K480 order, leaf pair natural
        x11, x12, x21, x22 = _q4ax(G, N)
    y11, y12, y21, y22 = fnp.unstack(BB[q4], axis=N)
    fnp.positive(x11, out=y11)
    fnp.subtract(x21, x22, out=y21)
    fnp.add(x12, x22, out=y22)
    fnp.subtract(y22, x21, out=y12)
    for l in range(N):
        b = fnp.unstack(_sv(BB, (slice(None),) * (l + 1) + (slice(0, 4),) * (L - 1 - l)), axis=l)
        fnp.subtract(b[3], b[0], out=b[4])
        fnp.subtract(b[2], b[4], out=b[5])
        fnp.subtract(b[2], b[3], out=b[6])
        fnp.subtract(b[5], b[1], out=b[3])
    b = fnp.unstack(BB, axis=N)   # leaf: f2, f3, f7 into slots 4..6
    fnp.subtract(b[1], b[0], out=b[4])
    fnp.subtract(b[3], b[1], out=b[5])
    fnp.add(b[1], b[2], out=b[6])
    M = fnp.matmul(BA, BB)   # leaf slots: a11 b11, a12 b12, a21 b21, a22 b22, e2 f2, e3 f3, e7 f7
    c = fnp.unstack(M, axis=N)
    fnp.add(c[0], c[5], out=c[0])
    fnp.subtract(c[1], c[4], out=c[1])
    fnp.add(c[1], c[5], out=c[1])
    fnp.add(c[1], c[6], out=c[1])
    fnp.subtract(c[4], c[2], out=c[2])
    fnp.add(c[3], c[6], out=c[3])
    for l in range(N - 1, -1, -1):
        c = fnp.unstack(_sv(M, (slice(None),) * (l + 1) + (slice(0, 4),) * (L - 1 - l)), axis=l)
        fnp.add(c[0], c[5], out=c[5])
        fnp.add(c[5], c[6], out=c[6])
        fnp.add(c[5], c[4], out=c[5])
        fnp.add(c[0], c[1], out=c[0])
        fnp.add(c[5], c[2], out=c[1])
        fnp.subtract(c[6], c[3], out=c[2])
        fnp.add(c[6], c[4], out=c[3])
    O = fnp.empty((m, n), dtype=A.dtype) if out is None else out
    if K957:   # K957 D3: the leaf pair as one axis of 4 (same billed reshape), one unstack
        o11, o12, o21, o22 = fnp.unstack(fnp.reshape(M[q4], [2, 2] * N + [4, m0, n0]), axis=2 * N)
    else:
        o11, o12, o21, o22 = _q4ax(fnp.reshape(M[q4], [2, 2] * L + [m0, n0]), 2 * N)
    r11, r12, r21, r22 = _q4ax(_mperm(O, m, n, L), 2 * N)
    fnp.positive(o11, out=r11)
    fnp.add(o12, o21, out=r12)
    fnp.subtract(o22, o12, out=r21)
    fnp.subtract(r21, o21, out=r22)
    return O


def _msmN6(A, B, L, out=None):
    """K806: _msmN4 with the LEAF level handled like the nested ones: every level's seven operands live in slot
    buffers (7,)*L, the leaf sums are written in place, ONE batched matmul forms all 7^L products, and the upward
    passes (leaf first) run in place on its output. Same operands in the same order as _msmN4: bit-identical."""
    m, k = A.shape
    n = B.shape[1]
    m0, k0, n0 = m >> L, k >> L, n >> L
    q4 = (slice(0, 4),) * L
    key = ("N6", L, m, k)
    BA = _K48A.get(key) if _K48A is not None else None
    if BA is None:
        BA = fnp.empty((7,) * L + (m0, k0), dtype=A.dtype)
        fnp.positive(_mperm(A, m, k, L), out=fnp.reshape(BA[q4], [2, 2] * L + [m0, k0]))
        for l in range(L):
            a = fnp.unstack(_sv(BA, (slice(None),) * (l + 1) + (slice(0, 4),) * (L - 1 - l)), axis=l)
            fnp.add(a[2], a[3], out=a[4])
            fnp.subtract(a[4], a[0], out=a[5])
            fnp.subtract(a[0], a[2], out=a[6])
            fnp.subtract(a[1], a[5], out=a[2])
        if _K48A is not None:
            _K48A[key] = BA
    BB = fnp.empty((7,) * L + (k0, n0), dtype=B.dtype)
    G = _mperm(B, k, n, L)[_k480_bidx(L + 1)]
    fnp.positive(fnp.reshape(G, [4] * L + [k0, n0]), out=BB[q4])
    for l in range(L):
        b = fnp.unstack(_sv(BB, (slice(None),) * (l + 1) + (slice(0, 4),) * (L - 1 - l)), axis=l)
        fnp.subtract(b[3], b[0], out=b[4])
        fnp.subtract(b[2], b[4], out=b[5])
        fnp.subtract(b[2], b[3], out=b[6])
        fnp.subtract(b[5], b[1], out=b[3])
    M = fnp.matmul(BA, BB)
    for l in range(L - 1, -1, -1):
        c = fnp.unstack(_sv(M, (slice(None),) * (l + 1) + (slice(0, 4),) * (L - 1 - l)), axis=l)
        fnp.add(c[0], c[5], out=c[5])
        fnp.add(c[5], c[6], out=c[6])
        fnp.add(c[5], c[4], out=c[5])
        fnp.add(c[0], c[1], out=c[0])
        fnp.add(c[5], c[2], out=c[1])
        fnp.subtract(c[6], c[3], out=c[2])
        fnp.add(c[6], c[4], out=c[3])
    O = fnp.empty((m, n), dtype=A.dtype) if out is None else out
    fnp.positive(fnp.reshape(M[q4], [2, 2] * L + [m0, n0]), out=_mperm(O, m, n, L))
    return O


def _msmN4(A, B, L, out=None):
    """K480: A @ B by Morton Winograd with the nested levels 1..L-1 IN PLACE. Each operand lives in a
    (7,)*(L-1) slot buffer whose first four slots per level hold its quadrants, so a level's seven Winograd
    operands are computed into the spare slots (s1, s2, s3 into 4..6 and s4 over a21; t1, t2, t3 into 4..6 and
    t4 over b12) and never copied; B's quadrants sit in the order (11, 21, 22, 12) so both sides pair up. The
    upward passes run in place as well (c11, c12, c21, c22 into slots 0..3). Level L is _msmN3's leaf. Same ops
    in the same order as _msmN3: bit-identical."""
    m, k = A.shape
    n = B.shape[1]
    if K806 and 7 ** L * max(m * k, k * n, m * n) * 4 <= K806CAP << (2 * L):
        if K815 and L >= 2 and m * k * n >= K815MIN * 1073741824:
            return _msmN8(A, B, L, out)
        return _msmN6(A, B, L, out)
    N = L - 1
    m0, k0, n0 = m >> L, k >> L, n >> L
    q4 = (slice(0, 4),) * N
    key = ("N4", L, m, k)
    ac = _K48A.get(key) if _K48A is not None else None
    if ac is None:
        BA = fnp.empty((7,) * N + _FQ + (m0, k0), dtype=A.dtype)
        fnp.positive(_mperm(A, m, k, L), out=fnp.reshape(BA[q4], [2, 2] * N + [2, 2, m0, k0]))
    BB = fnp.empty((7,) * N + _FQ + (k0, n0), dtype=B.dtype)
    G = _mperm(B, k, n, L)[_k480_bidx(L)]
    fnp.positive(fnp.reshape(G, [4] * N + list(_FQ) + [k0, n0]), out=BB[q4])
    if ac is None:
        for l in range(N):
            sel = (slice(None),) * (l + 1) + (slice(0, 4),) * (N - 1 - l)
            a = fnp.unstack(_sv(BA, sel), axis=l)
            fnp.add(a[2], a[3], out=a[4])
            fnp.subtract(a[4], a[0], out=a[5])
            fnp.subtract(a[0], a[2], out=a[6])
            fnp.subtract(a[1], a[5], out=a[2])
    for l in range(N):
        sel = (slice(None),) * (l + 1) + (slice(0, 4),) * (N - 1 - l)
        b = fnp.unstack(_sv(BB, sel), axis=l)
        fnp.subtract(b[3], b[0], out=b[4])
        fnp.subtract(b[2], b[4], out=b[5])
        fnp.subtract(b[2], b[3], out=b[6])
        fnp.subtract(b[5], b[1], out=b[3])
    if ac is None:
        a11, a12, a21, a22 = _q4f(BA, N)
        s1 = a21 + a22
        s2 = s1 - a11
        s3 = a11 - a21
        s4 = a12 - s2
        ac = (a11, a12, a22, s1, s2, s3, s4)
        if _K48A is not None:
            _K48A[key] = ac
    a11, a12, a22, s1, s2, s3, s4 = ac
    b11, b12, b21, b22 = _q4f(BB, N)
    t1 = b12 - b11
    t2 = b22 - t1
    t3 = b22 - b12
    t4 = t2 - b21
    m1 = fnp.matmul(a11, b11)
    m2 = fnp.matmul(a12, b21)
    m3 = fnp.matmul(s4, b22)
    m4 = fnp.matmul(a22, t4)
    m5 = fnp.matmul(s1, t1)
    m6 = fnp.matmul(s2, t2)
    m7 = fnp.matmul(s3, t3)
    BC = fnp.empty((7,) * N + _FQ + (m0, n0), dtype=A.dtype)
    o11, o12, o21, o22 = _q4f(BC, N)
    fnp.add(m1, m6, out=o22)
    fnp.add(o22, m7, out=o21)
    fnp.add(o22, m5, out=o12)
    fnp.add(o21, m5, out=o22)
    fnp.subtract(o21, m4, out=o21)
    fnp.add(o12, m3, out=o12)
    fnp.add(m1, m2, out=o11)
    for l in range(N - 1, -1, -1):
        sel = (slice(None),) * (l + 1) + (slice(0, 4),) * (N - 1 - l)
        c = fnp.unstack(_sv(BC, sel), axis=l)
        fnp.add(c[0], c[5], out=c[5])
        fnp.add(c[5], c[6], out=c[6])
        fnp.add(c[5], c[4], out=c[5])
        fnp.add(c[0], c[1], out=c[0])
        fnp.add(c[5], c[2], out=c[1])
        fnp.subtract(c[6], c[3], out=c[2])
        fnp.add(c[6], c[4], out=c[3])
    O = fnp.empty((m, n), dtype=A.dtype) if out is None else out
    fnp.positive(fnp.reshape(BC[q4], [2, 2] * N + [2, 2, m0, n0]), out=_mperm(O, m, n, L))
    return O


def _g48L(I, O):
    (i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15,) = I
    (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15, o16, o17, o18, o19, o20, o21, o22, o23, o24, o25, o26, o27, o28, o29, o30, o31, o32, o33, o34, o35, o36, o37, o38, o39, o40, o41, o42, o43, o44, o45, o46, o47,) = O
    t10 = fnp.add(i0, i3)
    t11 = fnp.add(i1, i6)
    t14 = fnp.add(i4, i7)
    t21 = fnp.add(i8, i11)
    t25 = fnp.add(i1, i13)
    t26 = fnp.subtract(i6, i14)
    fnp.add(i1, t10, out=o0)
    fnp.subtract(t14, i6, out=o28)
    fnp.subtract(i10, t21, out=o2)
    fnp.add(i9, t21, out=o42)
    fnp.subtract(t25, i5, out=o36)
    fnp.subtract(t25, i9, out=o45)
    fnp.subtract(t26, i2, out=o22)
    fnp.subtract(i10, t26, out=o4)
    _x = fnp.add(t10, t14)
    t12 = fnp.multiply(_x, _c(0.5))
    t13 = fnp.subtract(o4, o45)
    fnp.add(i1, t12, out=o27)
    fnp.subtract(t12, i8, out=o21)
    fnp.subtract(t12, i6, out=o8)
    t15 = fnp.subtract(t10, t12)
    fnp.add(i12, t15, out=o11)
    _x = fnp.add(t11, t13)
    fnp.multiply(_x, _c(0.5), out=o43)
    t16 = fnp.add(i15, o11)
    fnp.subtract(t11, o43, out=o37)
    t17 = fnp.subtract(o43, i14)
    t18 = fnp.add(i13, o43)
    t19 = fnp.add(o8, o43)
    t20 = fnp.subtract(o37, o36)
    t22 = fnp.subtract(o37, o22)
    fnp.subtract(t17, o2, out=o14)
    fnp.subtract(i7, t20, out=o39)
    fnp.subtract(i3, t22, out=o33)
    fnp.subtract(t19, o14, out=o24)
    fnp.subtract(t18, o39, out=o1)
    t23 = fnp.add(o11, o39)
    fnp.subtract(t17, o33, out=o20)
    t24 = fnp.add(o39, o33)
    fnp.subtract(o24, t13, out=o34)
    fnp.subtract(t16, o24, out=o32)
    fnp.subtract(t23, o21, out=o16)
    fnp.subtract(t23, o33, out=o18)
    fnp.subtract(i11, t24, out=o10)
    fnp.subtract(t24, o21, out=o31)
    fnp.add(t16, o34, out=o44)
    fnp.add(t19, o34, out=o47)
    fnp.add(t20, o16, out=o26)
    fnp.add(t18, o16, out=o46)
    fnp.add(t15, o18, out=o17)
    fnp.subtract(t16, o18, out=o5)
    fnp.subtract(t23, o31, out=o3)
    fnp.subtract(t12, o31, out=o19)
    fnp.add(t20, o47, out=o38)
    fnp.subtract(t22, o47, out=o6)
    fnp.subtract(t22, o3, out=o29)
    fnp.subtract(t17, o3, out=o13)
    fnp.positive(i11, out=o7)
    fnp.positive(i13, out=o9)
    fnp.positive(i14, out=o12)
    fnp.positive(i15, out=o15)
    fnp.positive(i6, out=o23)
    fnp.positive(i1, out=o25)
    fnp.positive(i7, out=o30)
    fnp.positive(i8, out=o35)
    fnp.positive(i12, out=o40)
    fnp.positive(i3, out=o41)


def _g48R(I, O):
    (i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15,) = I
    (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15, o16, o17, o18, o19, o20, o21, o22, o23, o24, o25, o26, o27, o28, o29, o30, o31, o32, o33, o34, o35, o36, o37, o38, o39, o40, o41, o42, o43, o44, o45, o46, o47,) = O
    t10 = fnp.subtract(i2, i14)
    t11 = fnp.subtract(i6, i8)
    t14 = fnp.subtract(i0, i12)
    t21 = fnp.subtract(i1, i13)
    t25 = fnp.add(i6, i7)
    t26 = fnp.subtract(i8, i11)
    fnp.subtract(i6, t10, out=o26)
    fnp.subtract(t14, i8, out=o29)
    fnp.subtract(t21, i9, out=o22)
    fnp.subtract(i5, t21, out=o36)
    fnp.subtract(i4, t25, out=o42)
    fnp.add(i5, t25, out=o1)
    fnp.subtract(i10, t26, out=o2)
    fnp.add(i9, t26, out=o20)
    _x = fnp.add(t10, t14)
    t12 = fnp.multiply(_x, _c(0.5))
    t13 = fnp.subtract(o1, o20)
    fnp.subtract(t12, i6, out=o16)
    fnp.add(i1, t12, out=o18)
    fnp.subtract(t12, i8, out=o3)
    t15 = fnp.subtract(t12, t10)
    fnp.subtract(i3, t15, out=o11)
    _x = fnp.subtract(t13, t11)
    fnp.multiply(_x, _c(0.5), out=o43)
    t16 = fnp.subtract(o11, i15)
    fnp.add(t11, o43, out=o14)
    t17 = fnp.subtract(o43, i11)
    t18 = fnp.subtract(o43, i7)
    t19 = fnp.add(o3, o43)
    t20 = fnp.add(o42, o14)
    t22 = fnp.subtract(o2, o14)
    fnp.subtract(t17, o22, out=o37)
    fnp.subtract(t20, i12, out=o34)
    fnp.add(i14, t22, out=o24)
    fnp.subtract(t19, o37, out=o33)
    fnp.subtract(t18, o34, out=o45)
    t23 = fnp.add(o11, o34)
    fnp.add(o24, t17, out=o4)
    t24 = fnp.subtract(o24, o34)
    fnp.subtract(t13, o33, out=o39)
    fnp.subtract(t16, o33, out=o41)
    fnp.subtract(o18, t23, out=o27)
    fnp.add(o24, t23, out=o21)
    fnp.add(i13, t24, out=o10)
    fnp.add(o18, t24, out=o31)
    fnp.subtract(o39, t16, out=o30)
    fnp.subtract(t19, o39, out=o47)
    fnp.add(t20, o27, out=o0)
    fnp.subtract(o27, t18, out=o25)
    fnp.subtract(t15, o21, out=o35)
    fnp.subtract(o21, t16, out=o7)
    fnp.add(t23, o31, out=o8)
    fnp.add(t12, o31, out=o19)
    fnp.subtract(t20, o47, out=o38)
    fnp.subtract(t22, o47, out=o6)
    fnp.subtract(o8, t22, out=o28)
    fnp.subtract(o8, t17, out=o23)
    fnp.positive(i13, out=o5)
    fnp.positive(i7, out=o9)
    fnp.positive(i11, out=o12)
    fnp.positive(i8, out=o13)
    fnp.positive(i15, out=o15)
    fnp.positive(i1, out=o17)
    fnp.positive(i14, out=o32)
    fnp.positive(i3, out=o40)
    fnp.positive(i12, out=o44)
    fnp.positive(i6, out=o46)


def _g48P(I, O):
    (i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15, i16, i17, i18, i19, i20, i21, i22, i23, i24, i25, i26, i27, i28, i29, i30, i31, i32, i33, i34, i35, i36, i37, i38, i39, i40, i41, i42, i43, i44, i45, i46, i47,) = I
    (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15,) = O
    z25 = fnp.subtract(i21, i35)
    z40 = fnp.add(i43, i9)
    z22 = fnp.add(i12, i9)
    z33 = fnp.add(i31, i19)
    z21 = fnp.subtract(i11, i40)
    z43 = fnp.subtract(i47, z25)
    z52 = fnp.subtract(z25, z40)
    z36 = fnp.subtract(i37, z33)
    z49 = fnp.add(z33, z21)
    z46 = fnp.subtract(z52, z49)
    z27 = fnp.subtract(i23, z46)
    z44 = fnp.add(i8, z27)
    z50 = fnp.subtract(z49, z44)
    z30 = fnp.subtract(i27, i25)
    z34 = fnp.subtract(i34, z50)
    z41 = fnp.add(i45, z34)
    z24 = fnp.add(i16, z50)
    z32 = fnp.add(i3, z30)
    z45 = fnp.add(z52, z30)
    z29 = fnp.add(i26, z24)
    z42 = fnp.add(i46, z24)
    z31 = fnp.add(i29, z32)
    z23 = fnp.subtract(z32, i13)
    _x = fnp.subtract(i18, z40)
    z10 = fnp.subtract(_x, i17)
    _x = fnp.subtract(z44, z22)
    z17 = fnp.subtract(_x, i33)
    _x = fnp.add(i15, i40)
    fnp.add(_x, z22, out=o15)
    z28 = fnp.subtract(i24, z45)
    z37 = fnp.add(i39, z45)
    z48 = fnp.subtract(z42, z10)
    _x = fnp.subtract(z10, z46)
    z51 = fnp.subtract(_x, z23)
    z35 = fnp.subtract(i36, z36)
    z26 = fnp.add(i22, z36)
    z38 = fnp.subtract(i4, z28)
    _x = fnp.add(i28, z27)
    z19 = fnp.add(_x, z48)
    _x = fnp.subtract(i0, i25)
    z11 = fnp.add(_x, z51)
    _x = fnp.subtract(i14, z21)
    _x = fnp.add(_x, z48)
    z18 = fnp.add(_x, z51)
    z39 = fnp.add(i42, z18)
    _x = fnp.add(i2, z18)
    z20 = fnp.add(_x, z22)
    _x = fnp.subtract(z51, z17)
    z12 = fnp.subtract(_x, i20)
    _x = fnp.subtract(i1, z48)
    z13 = fnp.add(_x, z37)
    z47 = fnp.subtract(z19, z20)
    z14 = fnp.subtract(z39, z11)
    fnp.add(z39, z41, out=o8)
    fnp.add(z19, z29, out=o6)
    z15 = fnp.subtract(z35, z29)
    fnp.subtract(z26, z12, out=o1)
    fnp.subtract(z11, z31, out=o0)
    z16 = fnp.subtract(z31, z26)
    _x = fnp.add(i5, i17)
    _x = fnp.add(_x, z12)
    fnp.add(_x, z13, out=o13)
    fnp.subtract(z13, z35, out=o5)
    _x = fnp.subtract(i7, i35)
    _x = fnp.subtract(_x, z22)
    _x = fnp.add(_x, z41)
    fnp.subtract(_x, z38, out=o11)
    _x = fnp.subtract(i10, i19)
    _x = fnp.subtract(_x, z41)
    _x = fnp.subtract(_x, z12)
    _x = fnp.add(_x, z13)
    fnp.subtract(_x, z38, out=o9)
    fnp.add(z20, z38, out=o10)
    _x = fnp.add(i32, z42)
    _x = fnp.add(_x, z28)
    fnp.add(_x, z47, out=o14)
    _x = fnp.add(z23, z34)
    _x = fnp.add(_x, i44)
    fnp.add(_x, z14, out=o12)
    _x = fnp.add(i30, z46)
    _x = fnp.subtract(_x, z37)
    fnp.add(_x, z15, out=o7)
    _x = fnp.add(i38, z14)
    _x = fnp.add(_x, z15)
    fnp.add(_x, z43, out=o4)
    _x = fnp.subtract(i6, z47)
    _x = fnp.subtract(_x, z43)
    fnp.add(_x, z16, out=o2)
    _x = fnp.subtract(z17, z16)
    fnp.subtract(_x, i41, out=o3)


S48 = 1         # K481: one 4x4x4:48 level (K478 SLPs) on top of K480's nested in-place Winograd
S48MIN = 2.0    # K481: only products of at least S48MIN * 1024^3


def _msm48n(A, B, L, out=None):
    """K481: A @ B with the top two Winograd levels replaced by the 4x4x4:48 algorithm (K478's straight-line
    programs, 48 block products for Winograd's 49) and levels 3..L run by K480's nested in-place Winograd,
    batched over the 48 products. The 16 top blocks (index 4 R + C, R = 2 r1 + r2) come from one reshape of a
    transposed Morton view; B's nested levels take K480's (11, 21, 22, 12) order by one gather."""
    m, k = A.shape
    n = B.shape[1]
    N = L - 3
    m0, k0, n0 = m >> L, k >> L, n >> L
    q4 = (slice(None),) + (slice(0, 4),) * N
    tp = [0, 2, 1, 3] + list(range(4, 2 * L + 2))
    key = ("48", L, m, k)
    ac = _K48A.get(key) if _K48A is not None else None
    if ac is None:
        IA = fnp.reshape(fnp.transpose(_mperm(A, m, k, L), tp), [16] + [4] * N + [2, 2, m0, k0])
        BA = fnp.empty((48,) + (7,) * N + (2, 2, m0, k0), dtype=A.dtype)
        _g48L(fnp.unstack(IA, axis=0), fnp.unstack(BA[q4], axis=0))
    Bm = fnp.transpose(_mperm(B, k, n, L), tp)
    if N:
        Bm = Bm[(slice(None),) * 4 + _k480_bidx(N + 1)]
    IB = fnp.reshape(Bm, [16] + [4] * N + [2, 2, k0, n0])
    BB = fnp.empty((48,) + (7,) * N + (2, 2, k0, n0), dtype=B.dtype)
    _g48R(fnp.unstack(IB, axis=0), fnp.unstack(BB[q4], axis=0))
    if ac is None:
        for l in range(N):
            sel = (slice(None),) * (l + 2) + (slice(0, 4),) * (N - 1 - l)
            a = fnp.unstack(_sv(BA, sel), axis=l + 1)
            fnp.add(a[2], a[3], out=a[4])
            fnp.subtract(a[4], a[0], out=a[5])
            fnp.subtract(a[0], a[2], out=a[6])
            fnp.subtract(a[1], a[5], out=a[2])
    for l in range(N):
        sel = (slice(None),) * (l + 2) + (slice(0, 4),) * (N - 1 - l)
        b = fnp.unstack(_sv(BB, sel), axis=l + 1)
        fnp.subtract(b[3], b[0], out=b[4])
        fnp.subtract(b[2], b[4], out=b[5])
        fnp.subtract(b[2], b[3], out=b[6])
        fnp.subtract(b[5], b[1], out=b[3])
    if ac is None:
        a11, a12, a21, a22 = _mq4(BA, N + 1)
        s1 = a21 + a22
        s2 = s1 - a11
        s3 = a11 - a21
        s4 = a12 - s2
        ac = (a11, a12, a22, s1, s2, s3, s4)
        if _K48A is not None:
            _K48A[key] = ac
    a11, a12, a22, s1, s2, s3, s4 = ac
    b11, b12, b21, b22 = _mq4(BB, N + 1)
    t1 = b12 - b11
    t2 = b22 - t1
    t3 = b22 - b12
    t4 = t2 - b21
    m1 = fnp.matmul(a11, b11)
    m2 = fnp.matmul(a12, b21)
    m3 = fnp.matmul(s4, b22)
    m4 = fnp.matmul(a22, t4)
    m5 = fnp.matmul(s1, t1)
    m6 = fnp.matmul(s2, t2)
    m7 = fnp.matmul(s3, t3)
    BC = fnp.empty((48,) + (7,) * N + (2, 2, m0, n0), dtype=A.dtype)
    o11, o12, o21, o22 = _mq4(BC, N + 1)
    fnp.add(m1, m6, out=o22)
    fnp.add(o22, m7, out=o21)
    fnp.add(o22, m5, out=o12)
    fnp.add(o21, m5, out=o22)
    fnp.subtract(o21, m4, out=o21)
    fnp.add(o12, m3, out=o12)
    fnp.add(m1, m2, out=o11)
    for l in range(N - 1, -1, -1):
        sel = (slice(None),) * (l + 2) + (slice(0, 4),) * (N - 1 - l)
        c = fnp.unstack(_sv(BC, sel), axis=l + 1)
        fnp.add(c[0], c[5], out=c[5])
        fnp.add(c[5], c[6], out=c[6])
        fnp.add(c[5], c[4], out=c[5])
        fnp.add(c[0], c[1], out=c[0])
        fnp.add(c[5], c[2], out=c[1])
        fnp.subtract(c[6], c[3], out=c[2])
        fnp.add(c[6], c[4], out=c[3])
    OUT = fnp.empty((16,) + (4,) * N + (2, 2, m0, n0), dtype=A.dtype)
    _g48P(fnp.unstack(BC[q4], axis=0), fnp.unstack(OUT, axis=0))
    O = fnp.empty((m, n), dtype=A.dtype) if out is None else out
    Ov = fnp.transpose(fnp.reshape(OUT, [2, 2, 2, 2] + [2, 2] * N + [2, 2, m0, n0]), tp)
    fnp.positive(Ov, out=_mperm(O, m, n, L))
    return O


K487 = 1          # K487: the young transport and the one (2,1) read product unchunked, with TWO 4x4x4:48 levels
K487MIN = 2.0     # K487: only products of at least K487MIN * 1024^3
NPART = 2         # K487: the 48 x 48 product buffers split by the level-2 index (per-array cap)
K487CAP = 680000000


def _msm482(A, B, L):
    """K487: A @ B with TWO 4x4x4:48 levels (K478's straight-line programs; 48 x 48 block products for
    Winograd's 7^4 = 2401) on top of K480's nested in-place Winograd, unchunked. The level-2 program runs
    batched over the 48 level-1 products; its outputs land in the quadrant slots of NPART buffers split by the
    level-2 index, so no array passes the per-array cap and no program op is issued twice."""
    m, k = A.shape
    n = B.shape[1]
    N = L - 5
    m0, k0, n0 = m >> L, k >> L, n >> L
    tp = [0, 2, 1, 3, 4, 6, 5, 7] + list(range(8, 2 * L + 2))
    IA = fnp.reshape(fnp.transpose(_mperm(A, m, k, L), tp), [16, 16] + [4] * N + [2, 2, m0, k0])
    Bm = fnp.transpose(_mperm(B, k, n, L), tp)
    if N == 1 and K792:   # K792: slot 2x+y holds old[i = x ^ y, j = x]: x = 0 is the identity on i, x = 1 the flip; two copies, no gather
        _s8 = (slice(None),) * 8
        IB8 = fnp.empty((2,) * 8 + (4, 2, 2, k0, n0), dtype=B.dtype)
        fnp.positive(Bm[_s8 + (slice(None), 0)], out=IB8[_s8 + (slice(0, 2),)])
        fnp.positive(fnp.flip(Bm[_s8 + (slice(None), 1)], axis=8), out=IB8[_s8 + (slice(2, 4),)])
        IB = fnp.reshape(IB8, [16, 16, 4, 2, 2, k0, n0])
    else:
        if N:
            Bm = Bm[(slice(None),) * 8 + _k480_bidx(N + 1)]
        IB = fnp.reshape(Bm, [16, 16] + [4] * N + [2, 2, k0, n0])
    L1A = fnp.empty((48, 16) + (4,) * N + (2, 2, m0, k0), dtype=A.dtype)
    _g48L(fnp.unstack(IA, axis=0), fnp.unstack(L1A, axis=0))
    L1B = fnp.empty((48, 16) + (4,) * N + (2, 2, k0, n0), dtype=B.dtype)
    _g48R(fnp.unstack(IB, axis=0), fnp.unstack(L1B, axis=0))
    del IA, IB, Bm
    h2 = 48 // NPART
    q4 = (slice(None), slice(None)) + (slice(0, 4),) * N
    BAp = [fnp.empty((h2, 48) + (7,) * N + (2, 2, m0, k0), dtype=A.dtype) for _ in range(NPART)]
    BBp = [fnp.empty((h2, 48) + (7,) * N + (2, 2, k0, n0), dtype=B.dtype) for _ in range(NPART)]
    _g48L(fnp.unstack(L1A, axis=1), [v for P in BAp for v in fnp.unstack(P[q4], axis=0)])
    _g48R(fnp.unstack(L1B, axis=1), [v for P in BBp for v in fnp.unstack(P[q4], axis=0)])
    del L1A, L1B
    CP = []
    for BA, BB in zip(BAp, BBp):
        for l in range(N):
            sel = (slice(None),) * (l + 3) + (slice(0, 4),) * (N - 1 - l)
            a = fnp.unstack(_sv(BA, sel), axis=l + 2)
            fnp.add(a[2], a[3], out=a[4])
            fnp.subtract(a[4], a[0], out=a[5])
            fnp.subtract(a[0], a[2], out=a[6])
            fnp.subtract(a[1], a[5], out=a[2])
            b = fnp.unstack(_sv(BB, sel), axis=l + 2)
            fnp.subtract(b[3], b[0], out=b[4])
            fnp.subtract(b[2], b[4], out=b[5])
            fnp.subtract(b[2], b[3], out=b[6])
            fnp.subtract(b[5], b[1], out=b[3])
        a11, a12, a21, a22 = _mq4(BA, N + 2)
        b11, b12, b21, b22 = _mq4(BB, N + 2)
        s1 = a21 + a22
        s2 = s1 - a11
        s3 = a11 - a21
        s4 = a12 - s2
        t1 = b12 - b11
        t2 = b22 - t1
        t3 = b22 - b12
        t4 = t2 - b21
        m1 = fnp.matmul(a11, b11)
        m2 = fnp.matmul(a12, b21)
        m3 = fnp.matmul(s4, b22)
        m4 = fnp.matmul(a22, t4)
        m5 = fnp.matmul(s1, t1)
        m6 = fnp.matmul(s2, t2)
        m7 = fnp.matmul(s3, t3)
        del s1, s2, s3, s4, t1, t2, t3, t4
        BC = fnp.empty((h2, 48) + (7,) * N + (2, 2, m0, n0), dtype=A.dtype)
        o11, o12, o21, o22 = _mq4(BC, N + 2)
        fnp.add(m1, m6, out=o22)
        fnp.add(o22, m7, out=o21)
        fnp.add(o22, m5, out=o12)
        fnp.add(o21, m5, out=o22)
        fnp.subtract(o21, m4, out=o21)
        fnp.add(o12, m3, out=o12)
        fnp.add(m1, m2, out=o11)
        del m1, m2, m3, m4, m5, m6, m7
        for l in range(N - 1, -1, -1):
            sel = (slice(None),) * (l + 3) + (slice(0, 4),) * (N - 1 - l)
            c = fnp.unstack(_sv(BC, sel), axis=l + 2)
            fnp.add(c[0], c[5], out=c[5])
            fnp.add(c[5], c[6], out=c[6])
            fnp.add(c[5], c[4], out=c[5])
            fnp.add(c[0], c[1], out=c[0])
            fnp.add(c[5], c[2], out=c[1])
            fnp.subtract(c[6], c[3], out=c[2])
            fnp.add(c[6], c[4], out=c[3])
        CP.append(BC)
    del BAp, BBp
    L2C = fnp.empty((16, 48) + (4,) * N + (2, 2, m0, n0), dtype=A.dtype)
    _g48P([v for P in CP for v in fnp.unstack(P[q4], axis=0)], fnp.unstack(L2C, axis=0))
    del CP
    OUT = fnp.empty((16, 16) + (4,) * N + (2, 2, m0, n0), dtype=A.dtype)
    _g48P(fnp.unstack(L2C, axis=1), fnp.unstack(OUT, axis=0))
    O = fnp.empty((m, n), dtype=A.dtype)
    Ov = fnp.transpose(fnp.reshape(OUT, [2] * 8 + [2, 2] * N + [2, 2, m0, n0]), tp)
    fnp.positive(Ov, out=_mperm(O, m, n, L))
    return O


K794 = int(__import__('os').environ.get('K794', '1'))   # K794: K793's psi buffers with merged quadrant axes (0 = K793 exactly)
K793 = int(__import__('os').environ.get('K793', '1'))   # K793: _msm482 with an alternative-basis Strassen (12 additions per level) on its Winograd levels (0 = K792 exactly)


def _q4ax(X, ax):
    """the four quadrant views (11, 12, 21, 22) of the axis pair (ax, ax + 1)"""
    r0, r1 = fnp.unstack(X, axis=ax)
    q11, q12 = fnp.unstack(r0, axis=ax)
    q21, q22 = fnp.unstack(r1, axis=ax)
    return q11, q12, q21, q22


def _psi2(X, ax):
    """K793: psi on the axis pair (ax, ax+1): [[x11, x12 - x21 + x22], [x21 - x22, x12 + x22]] (Karstadt-Schwartz basis), new buffer"""
    Y = fnp.empty(tuple(int(s) for s in X.shape), dtype=X.dtype)
    x11, x12, x21, x22 = _q4ax(X, ax)
    y11, y12, y21, y22 = _q4ax(Y, ax)
    fnp.positive(x11, out=y11)
    fnp.subtract(x21, x22, out=y21)
    fnp.add(x12, x22, out=y22)
    fnp.subtract(y22, x21, out=y12)
    return Y


def _psi4(X, ax):
    """K794: _psi2 into a buffer whose quadrant pair is ONE axis of 4 at ax (natural order): one unstack instead of three"""
    sh = tuple(int(s) for s in X.shape)
    Y = fnp.empty(sh[:ax] + (4,) + sh[ax + 2:], dtype=X.dtype)
    x11, x12, x21, x22 = _q4ax(X, ax)
    y11, y12, y21, y22 = fnp.unstack(Y, axis=ax)
    fnp.positive(x11, out=y11)
    fnp.subtract(x21, x22, out=y21)
    fnp.add(x12, x22, out=y22)
    fnp.subtract(y22, x21, out=y12)
    return Y


def _psii4(X, ax):
    """K794: psi^-1 of a merged quadrant axis of 4 at ax into a buffer with the pair as two axes (ax, ax + 1)"""
    sh = tuple(int(s) for s in X.shape)
    Y = fnp.empty(sh[:ax] + (2, 2) + sh[ax + 1:], dtype=X.dtype)
    x11, x12, x21, x22 = fnp.unstack(X, axis=ax)
    y11, y12, y21, y22 = _q4ax(Y, ax)
    fnp.positive(x11, out=y11)
    fnp.add(x12, x21, out=y12)
    fnp.subtract(x22, x12, out=y21)
    fnp.subtract(y21, x21, out=y22)
    return Y


def _psii2(X, ax, Y=None):
    """K793: psi^-1 on the axis pair (ax, ax+1): [[x11, x12 + x21], [x22 - x12, x22 - x12 - x21]], into Y (new buffer if None)"""
    if Y is None:
        Y = fnp.empty(tuple(int(s) for s in X.shape), dtype=X.dtype)
    x11, x12, x21, x22 = _q4ax(X, ax)
    y11, y12, y21, y22 = _q4ax(Y, ax)
    fnp.positive(x11, out=y11)
    fnp.add(x12, x21, out=y12)
    fnp.subtract(x22, x12, out=y21)
    fnp.subtract(y21, x21, out=y22)
    return Y


K803 = int(__import__('os').environ.get('K803', '1'))   # K803: _msm482ks with NPART chosen per call (0 = K802 exactly)


def _msm482ks(A, B, L):
    """K793: _msm482 with its Winograd levels (the N nested ones and the final one) replaced by an alternative-basis
    Strassen variant found in Strassen's symmetry orbit: in the psi basis it needs 3 + 3 + 6 = 12 additions per level
    (Winograd 4 + 4 + 7), and its seven products pair the quadrants of BOTH operands in natural order, so B needs no
    slot reorder. psi acts on the Winograd bit levels only, which commute with the 48 programs on the top bits:
    A and B are transformed before them and C is transformed back while it is placed."""
    if K968 and K794 and K798 and K957:   # K968: grouped program calls, same values
        return _msm482k968(A, B, L)
    m, k = A.shape
    n = B.shape[1]
    N = L - 5
    m0, k0, n0 = m >> L, k >> L, n >> L
    tp = [0, 2, 1, 3, 4, 6, 5, 7] + list(range(8, 2 * L + 2))
    if K794:   # K794: the psi outputs keep each quadrant pair as one axis of 4 (fewer round trips, same arithmetic)
        Am = _psi4(_k957mpt(A, m, k, L, tp) if K957 else fnp.transpose(_mperm(A, m, k, L), tp), 8)   # K957 D4
        Bm = _psi4(_k957mpt(B, k, n, L, tp) if K957 else fnp.transpose(_mperm(B, k, n, L), tp), 8)
        for _j in range(N):   # K987k: every nested Winograd level (was N <= 1)
            Am, Bm = _psi4(Am, 9 + _j), _psi4(Bm, 9 + _j)
    else:
        Am = _psi2(fnp.transpose(_mperm(A, m, k, L), tp), 8)
        Bm = _psi2(fnp.transpose(_mperm(B, k, n, L), tp), 8)
        for _j in range(N):   # K987k
            Am, Bm = _psi2(Am, 10 + 2 * _j), _psi2(Bm, 10 + 2 * _j)
    IA = fnp.reshape(Am, [16, 16] + [4] * N + list(_FQ) + [m0, k0])
    IB = fnp.reshape(Bm, [16, 16] + [4] * N + list(_FQ) + [k0, n0])
    L1A = fnp.empty((48, 16) + (4,) * N + _FQ + (m0, k0), dtype=A.dtype)
    _g48L(fnp.unstack(IA, axis=0), fnp.unstack(L1A, axis=0))
    L1B = fnp.empty((48, 16) + (4,) * N + _FQ + (k0, n0), dtype=B.dtype)
    _g48R(fnp.unstack(IB, axis=0), fnp.unstack(L1B, axis=0))
    del IA, IB, Am, Bm
    NP = NPART
    if K803 and max(m0 * k0, k0 * n0, m0 * n0) * 48 * 48 * 7 ** N * 4 * 4 <= K487CAP:   # K803: one part when every buffer fits the per-array cap
        NP = 1
    h2 = 48 // NP
    q4 = (slice(None), slice(None)) + (slice(0, 4),) * N
    BAp = [fnp.empty((h2, 48) + (7,) * N + _FQ + (m0, k0), dtype=A.dtype) for _ in range(NP)]
    BBp = [fnp.empty((h2, 48) + (7,) * N + _FQ + (k0, n0), dtype=B.dtype) for _ in range(NP)]
    _g48L(fnp.unstack(L1A, axis=1), [v for P in BAp for v in fnp.unstack(P[q4], axis=0)])
    _g48R(fnp.unstack(L1B, axis=1), [v for P in BBp for v in fnp.unstack(P[q4], axis=0)])
    del L1A, L1B
    CP = []
    for BA, BB in zip(BAp, BBp):
        for l in range(N):   # nested levels: slots 0..3 = quadrants (natural order), 4..6 = the three sums
            sel = (slice(None),) * (l + 3) + (slice(0, 4),) * (N - 1 - l)
            a = fnp.unstack(_sv(BA, sel), axis=l + 2)
            fnp.subtract(a[1], a[3], out=a[4])
            fnp.add(a[1], a[2], out=a[5])
            fnp.subtract(a[0], a[1], out=a[6])
            b = fnp.unstack(_sv(BB, sel), axis=l + 2)
            fnp.subtract(b[1], b[0], out=b[4])
            fnp.subtract(b[3], b[1], out=b[5])
            fnp.add(b[1], b[2], out=b[6])
        a11, a12, a21, a22 = _q4f(BA, N + 2)
        b11, b12, b21, b22 = _q4f(BB, N + 2)
        e2, e3, e7 = a12 - a22, a12 + a21, a11 - a12
        f2, f3, f7 = b12 - b11, b22 - b12, b12 + b21
        m1 = fnp.matmul(a12, b12)
        m2 = fnp.matmul(e2, f2)
        m3 = fnp.matmul(e3, f3)
        m4 = fnp.matmul(a21, b21)
        m5 = fnp.matmul(a11, b11)
        m6 = fnp.matmul(a22, b22)
        m7 = fnp.matmul(e7, f7)
        del e2, e3, e7, f2, f3, f7
        BC = fnp.empty((h2, 48) + (7,) * N + _FQ + (m0, n0), dtype=A.dtype)
        o11, o12, o21, o22 = _q4f(BC, N + 2)
        fnp.add(m3, m5, out=o11)
        fnp.subtract(m1, m2, out=o12)
        fnp.add(o12, m3, out=o12)
        fnp.add(o12, m7, out=o12)
        fnp.subtract(m2, m4, out=o21)
        fnp.add(m6, m7, out=o22)
        del m1, m2, m3, m4, m5, m6, m7
        for l in range(N - 1, -1, -1):   # slots hold a11 b11, a12 b12, a21 b21, a22 b22, e2 f2, e3 f3, e7 f7
            sel = (slice(None),) * (l + 3) + (slice(0, 4),) * (N - 1 - l)
            c = fnp.unstack(_sv(BC, sel), axis=l + 2)
            fnp.add(c[0], c[5], out=c[0])
            fnp.subtract(c[1], c[4], out=c[1])
            fnp.add(c[1], c[5], out=c[1])
            fnp.add(c[1], c[6], out=c[1])
            fnp.subtract(c[4], c[2], out=c[2])
            fnp.add(c[3], c[6], out=c[3])
        CP.append(BC)
    del BAp, BBp
    L2C = fnp.empty((16, 48) + (4,) * N + _FQ + (m0, n0), dtype=A.dtype)
    _g48P([v for P in CP for v in fnp.unstack(P[q4], axis=0)], fnp.unstack(L2C, axis=0))
    del CP
    OUT = fnp.empty((16, 16) + (4,) * N + _FQ + (m0, n0), dtype=A.dtype)
    _g48P(fnp.unstack(L2C, axis=1), fnp.unstack(OUT, axis=0))
    if K794 and N:
        R = _psii4(fnp.reshape(OUT, [2] * 8 + [2, 2] * N + [4, m0, n0]), 8 + 2 * N)
        for _j in range(N - 1, 0, -1):   # K987k: the inner nested levels (N >= 2)
            R = _psii2(R, 8 + 2 * _j)
    else:
        R = fnp.reshape(OUT, [2] * 8 + [2, 2] * N + [2, 2, m0, n0])
        for _j in range(N, 0, -1):   # K987k
            R = _psii2(R, 8 + 2 * _j)
    O = fnp.empty((m, n), dtype=A.dtype)
    _psii2(fnp.transpose(R, tp), 8, Y=_mperm(O, m, n, L))
    return O


K968 = int(__import__('os').environ.get('K968', '1'))   # K968 (10-14, k968/build.py): exact call diet: the <4,4,4;48> programs of _msm482ks run as grouped calls over contiguous slot runs (same float32 op per element, same operands; 0 = the input file's path, bit-identical)
_K968BP = ((0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 1, 2), (0, 3, 2, 1), (1, 0, 2, 3), (1, 0, 3, 2), (1, 2, 0, 3), (1, 2, 3, 0), (1, 3, 0, 2), (1, 3, 2, 0), (2, 0, 1, 3), (2, 0, 3, 1), (2, 1, 0, 3), (2, 1, 3, 0), (2, 3, 0, 1), (2, 3, 1, 0), (3, 0, 1, 2), (3, 0, 2, 1), (3, 1, 0, 2), (3, 1, 2, 0), (3, 2, 0, 1), (3, 2, 1, 0))
_K968D = {(1, 0): {'nt': 14, 'pi': (0, 23, 47, 17, 46, 27, 5, 39, 30, 34, 9, 8, 33, 15, 36, 41, 43, 14, 21, 29, 22, 2, 44, 32, 20, 10, 24, 1, 31, 16, 40, 42, 26, 7, 6, 11, 45, 19, 4, 3, 28, 38, 18, 35, 13, 37, 25, 12), 'nps': (1,), 'pb': 23, 'pin': (0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15)}, (1, 1): {'nt': 12, 'pi': (0, 23, 47, 17, 46, 27, 5, 39, 30, 34, 9, 8, 33, 15, 36, 41, 43, 14, 21, 29, 22, 2, 44, 32, 20, 10, 24, 1, 31, 16, 40, 42, 26, 7, 6, 11, 45, 19, 4, 3, 28, 38, 18, 35, 13, 37, 25, 12), 'nps': (1,), 'pb': 17, 'pin': (0, 4, 8, 12, 2, 6, 10, 14, 1, 5, 9, 13, 3, 7, 11, 15)}, (1, 2): {'nt': 65, 'pi': (0, 23, 47, 17, 46, 27, 5, 39, 30, 34, 9, 8, 33, 15, 36, 41, 43, 14, 21, 29, 22, 2, 44, 32, 20, 10, 24, 1, 31, 16, 40, 42, 26, 7, 6, 11, 45, 19, 4, 3, 28, 38, 18, 35, 13, 37, 25, 12), 'nps': (1,), 'pb': 3, 'pout': (0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15)}, (2, 0): {'nt': 14, 'pi': (0, 23, 47, 17, 46, 27, 5, 39, 30, 34, 9, 8, 33, 15, 36, 41, 43, 14, 21, 29, 22, 2, 44, 32, 20, 10, 24, 1, 31, 16, 40, 42, 26, 7, 6, 11, 45, 19, 4, 3, 28, 38, 18, 35, 13, 37, 25, 12), 'nps': (1, 2), 'pb': 23, 'pin': (0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15)}, (2, 1): {'nt': 12, 'pi': (0, 23, 47, 17, 46, 27, 5, 39, 30, 34, 9, 8, 33, 15, 36, 41, 43, 14, 21, 29, 22, 2, 44, 32, 20, 10, 24, 1, 31, 16, 40, 42, 26, 7, 6, 11, 45, 19, 4, 3, 28, 38, 18, 35, 13, 37, 25, 12), 'nps': (1, 2), 'pb': 17, 'pin': (0, 4, 8, 12, 2, 6, 10, 14, 1, 5, 9, 13, 3, 7, 11, 15)}, (2, 2): {'nt': 65, 'pi': (0, 23, 47, 17, 46, 27, 5, 39, 30, 34, 9, 8, 33, 15, 36, 41, 43, 14, 21, 29, 22, 2, 44, 32, 20, 10, 24, 1, 31, 16, 40, 42, 26, 7, 6, 11, 45, 19, 4, 3, 28, 38, 18, 35, 13, 37, 25, 12), 'nps': (1, 2), 'pb': 3, 'pout': (0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15)}}


def _k968f_1_0_1(I0, W0):
    h = _c(0.5)
    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15 = fnp.split(I0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], axis=1)
    v16, v17, v18, v19, v20 = fnp.split(I0, [6, 8, 12, 14], axis=1)
    v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64 = fnp.split(W0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 33, 35, 36, 44, 46, 48, 49, 50, 51, 52, 54, 56, 57, 58, 59, 60, 61], axis=1)
    v65, v66, v67, v68, v69, v70, v71, v72, v73, v74, v75, v76, v77, v78, v79, v80, v81, v82, v83, v84, v85, v86, v87, v88, v89, v90, v91, v92, v93, v94 = fnp.split(W0, [2, 4, 6, 8, 10, 12, 14, 21, 23, 26, 28, 29, 31, 32, 33, 34, 35, 37, 38, 40, 42, 43, 44, 45, 49, 51, 56, 58, 60], axis=1)
    v95, v96, v97, v98, v99, v100, v101, v102, v103 = fnp.split(W0, [1, 3, 5, 9, 11, 13, 34, 36], axis=1)
    fnp.add(v0, v12, out=v21)
    fnp.add(v8, v6, out=v24)
    fnp.add(v2, v14, out=v23)
    fnp.add(v1, v13, out=v28)
    v104 = fnp.add(v8, v11)
    fnp.subtract(v6, v7, out=v27)
    fnp.subtract(v5, v68, out=v94)
    fnp.add(v9, v28, out=v79)
    fnp.subtract(v104, v10, out=v62)
    fnp.subtract(v104, v9, out=v56)
    fnp.subtract(v27, v4, out=v61)
    v105 = fnp.add(v21, v23)
    fnp.multiply(v105, h, out=v22)
    fnp.add(v8, v65, out=v35)
    fnp.subtract(v96, v6, out=v51)
    v106 = fnp.subtract(v63, v56)
    fnp.subtract(v22, v1, out=v36)
    v107 = fnp.subtract(v21, v22)
    fnp.add(v3, v107, out=v42)
    v108 = fnp.add(v24, v106)
    fnp.multiply(v108, h, out=v54)
    fnp.add(v15, v42, out=v26)
    fnp.subtract(v54, v7, out=v31)
    fnp.add(v11, v54, out=v34)
    fnp.add(v88, v54, out=v25)
    fnp.subtract(v31, v64, out=v55)
    fnp.subtract(v97, v90, out=v48)
    fnp.subtract(v80, v93, out=v100)
    fnp.subtract(v14, v33, out=v37)
    fnp.subtract(v12, v32, out=v41)
    fnp.subtract(v34, v37, out=v83)
    fnp.add(v37, v73, out=v69)
    fnp.subtract(v99, v41, out=v82)
    fnp.subtract(v81, v106, out=v40)
    fnp.subtract(v26, v102, out=v85)
    fnp.subtract(v69, v36, out=v92)
    fnp.subtract(v13, v29, out=v43)
    fnp.add(v40, v67, out=v75)
    fnp.add(v71, v60, out=v84)
    fnp.add(v107, v49, out=v76)
    fnp.subtract(v30, v59, out=v78)
    fnp.subtract(v22, v59, out=v87)
    fnp.add(v33, v46, out=v38)
    fnp.subtract(v32, v46, out=v39)
    fnp.subtract(v70, v78, out=v77)
    fnp.positive(v19, out=v57)
    fnp.positive(v11, out=v53)
    fnp.positive(v17, out=v52)
    fnp.positive(v20, out=v58)
    fnp.positive(v8, out=v44)
    fnp.positive(v1, out=v45)
    fnp.positive(v3, out=v86)


def _k968f_1_1_1(I0, W0):
    h = _c(0.5)
    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15 = fnp.split(I0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], axis=1)
    v16, v17, v18, v19, v20, v21, v22, v23 = fnp.split(I0, [3, 5, 7, 10, 12, 13, 15], axis=1)
    v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, v65, v66, v67, v68, v69, v70, v71, v72, v73 = fnp.split(W0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 25, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 39, 40, 41, 43, 45, 47, 48, 49, 51, 53, 54, 55, 56, 57, 58, 59], axis=1)
    v74, v75, v76, v77, v78, v79, v80, v81, v82, v83, v84, v85, v86, v87, v88, v89, v90, v91, v92, v93 = fnp.split(W0, [2, 6, 8, 10, 12, 14, 16, 18, 20, 24, 25, 29, 31, 34, 36, 42, 43, 47, 49], axis=1)
    v94, v95, v96, v97, v98, v99, v100 = fnp.split(W0, [1, 3, 5, 7, 9, 11], axis=1)
    v101 = fnp.subtract(v8, v11)
    v102 = fnp.subtract(v10, v1)
    fnp.subtract(v0, v3, out=v24)
    v103 = fnp.subtract(v4, v7)
    fnp.add(v10, v14, out=v28)
    fnp.subtract(v1, v13, out=v27)
    fnp.subtract(v10, v101, out=v56)
    fnp.subtract(v103, v5, out=v70)
    fnp.subtract(v6, v103, out=v71)
    fnp.subtract(v2, v28, out=v50)
    fnp.add(v96, v18, out=v88)
    fnp.subtract(v9, v27, out=v73)
    v104 = fnp.add(v101, v24)
    fnp.multiply(v104, h, out=v25)
    fnp.subtract(v74, v1, out=v49)
    v105 = fnp.subtract(v55, v54)
    fnp.subtract(v25, v10, out=v69)
    fnp.add(v4, v25, out=v53)
    fnp.subtract(v25, v101, out=v29)
    fnp.subtract(v12, v29, out=v43)
    v106 = fnp.subtract(v105, v102)
    fnp.multiply(v106, h, out=v63)
    fnp.subtract(v43, v15, out=v35)
    fnp.add(v102, v63, out=v64)
    fnp.subtract(v63, v22, out=v99)
    fnp.add(v92, v86, out=v76)
    fnp.subtract(v73, v64, out=v32)
    fnp.subtract(v33, v70, out=v51)
    fnp.subtract(v31, v3, out=v41)
    fnp.add(v11, v32, out=v52)
    fnp.subtract(v30, v51, out=v42)
    fnp.subtract(v78, v82, out=v65)
    fnp.add(v43, v41, out=v26)
    fnp.add(v52, v33, out=v72)
    v107 = fnp.subtract(v52, v41)
    fnp.subtract(v105, v42, out=v39)
    fnp.subtract(v53, v26, out=v37)
    fnp.add(v52, v26, out=v38)
    fnp.add(v7, v107, out=v44)
    fnp.add(v53, v107, out=v68)
    fnp.subtract(v80, v35, out=v66)
    fnp.subtract(v97, v80, out=v46)
    fnp.add(v31, v37, out=v36)
    fnp.subtract(v37, v34, out=v45)
    fnp.add(v68, v95, out=v60)
    fnp.subtract(v98, v84, out=v40)
    fnp.subtract(v90, v77, out=v61)
    fnp.positive(v7, out=v58)
    fnp.positive(v22, out=v62)
    fnp.positive(v1, out=v48)
    fnp.positive(v15, out=v67)
    fnp.positive(v17, out=v47)
    fnp.positive(v20, out=v57)
    fnp.positive(v12, out=v59)


def _k968f_1_2_1(I0, W0):
    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21 = fnp.split(I0, [2, 3, 5, 7, 8, 10, 11, 12, 13, 14, 15, 34, 36, 37, 38, 39, 40, 41, 43, 45, 47], axis=1)
    v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38 = fnp.split(I0, [14, 16, 17, 18, 19, 21, 22, 23, 24, 26, 27, 28, 30, 32, 33, 35], axis=1)
    v39, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, v65, v66, v67, v68, v69, v70, v71, v72, v73, v74, v75, v76, v77, v78, v79, v80, v81, v82, v83, v84, v85, v86, v87, v88, v89, v90, v91, v92, v93, v94, v95, v96, v97, v98, v99, v100, v101, v102, v103, v104, v105, v106 = fnp.split(W0, [1, 2, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 34, 35, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 48, 49, 50, 51, 53, 54, 55, 56, 58, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 71, 72, 74, 75, 76, 77, 79, 80], axis=1)
    v107, v108, v109, v110, v111, v112, v113, v114, v115, v116, v117, v118, v119, v120, v121, v122, v123, v124, v125, v126, v127, v128, v129, v130, v131, v132, v133, v134, v135, v136, v137 = fnp.split(W0, [2, 4, 5, 7, 9, 11, 12, 14, 16, 17, 19, 21, 23, 25, 27, 29, 31, 32, 34, 36, 38, 44, 46, 47, 49, 51, 57, 59, 60, 62], axis=1)
    v138, v139, v140, v141, v142, v143, v144, v145, v146, v147, v148, v149, v150, v151, v152, v153, v154, v155, v156, v157, v158, v159, v160, v161, v162, v163, v164, v165 = fnp.split(W0, [13, 15, 17, 18, 22, 24, 26, 28, 30, 33, 35, 37, 39, 41, 43, 45, 47, 48, 50, 52, 53, 55, 57, 58, 61, 63, 65], axis=1)
    v166 = fnp.subtract(v1, v7)
    fnp.add(v37, v12, out=v107)
    fnp.add(v34, v18, out=v114)
    fnp.subtract(v5, v34, out=v108)
    fnp.subtract(v8, v166, out=v68)
    v167 = fnp.subtract(v166, v40)
    v168 = fnp.add(v50, v41)
    v169 = fnp.subtract(v167, v168)
    v170 = fnp.subtract(v36, v169)
    fnp.add(v170, v35, out=v157)
    fnp.subtract(v168, v82, out=v71)
    fnp.subtract(v0, v6, out=v118)
    fnp.add(v25, v55, out=v46)
    fnp.add(v167, v55, out=v51)
    fnp.subtract(v27, v139, out=v72)
    fnp.add(v150, v19, out=v110)
    fnp.add(v43, v31, out=v121)
    v171 = fnp.add(v24, v46)
    fnp.subtract(v28, v40, out=v45)
    fnp.subtract(v111, v23, out=v112)
    fnp.add(v49, v39, out=v106)
    fnp.subtract(v47, v169, out=v62)
    fnp.subtract(v145, v112, out=v119)
    fnp.subtract(v20, v72, out=v146)
    fnp.subtract(v13, v41, out=v158)
    fnp.add(v83, v56, out=v117)
    fnp.add(v54, v57, out=v125)
    fnp.add(v26, v66, out=v78)
    v172 = fnp.add(v21, v66)
    fnp.add(v172, v39, out=v69)
    fnp.subtract(v30, v56, out=v76)
    fnp.subtract(v141, v69, out=v70)
    fnp.subtract(v3, v127, out=v79)
    fnp.add(v14, v155, out=v161)
    fnp.subtract(v154, v148, out=v140)
    fnp.add(v115, v2, out=v88)
    fnp.subtract(v63, v60, out=v77)
    fnp.add(v88, v153, out=v163)
    fnp.subtract(v67, v171, out=v94)
    fnp.subtract(v171, v44, out=v59)
    fnp.add(v53, v144, out=v98)
    fnp.add(v33, v10, out=v113)
    fnp.subtract(v90, v63, out=v97)
    fnp.subtract(v16, v7, out=v81)
    fnp.subtract(v132, v39, out=v159)
    fnp.subtract(v85, v4, out=v58)
    fnp.subtract(v143, v120, out=v152)
    fnp.subtract(v74, v29, out=v80)
    fnp.subtract(v44, v80, out=v96)
    fnp.add(v131, v48, out=v164)
    fnp.add(v93, v90, out=v103)
    v173 = fnp.add(v84, v161)
    fnp.subtract(v173, v64, out=v105)
    fnp.add(v32, v61, out=v89)
    v174 = fnp.add(v92, v9)
    fnp.add(v174, v52, out=v101)
    fnp.add(v17, v169, out=v109)
    fnp.subtract(v42, v134, out=v160)
    fnp.add(v87, v129, out=v100)
    fnp.subtract(v86, v80, out=v73)
    fnp.add(v136, v151, out=v65)
    fnp.subtract(v124, v64, out=v102)
    fnp.add(v123, v149, out=v104)
    fnp.add(v91, v68, out=v95)
    fnp.subtract(v75, v15, out=v99)


def _k968f_2_0_1(I0, W0, O0):
    h = _c(0.5)
    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15 = fnp.split(I0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], axis=0)
    v16, v17, v18, v19, v20 = fnp.split(I0, [6, 8, 12, 14], axis=0)
    v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50 = fnp.split(O0, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 19, 21, 22, 30, 32, 34, 35, 36, 37, 38, 40, 42, 43, 44, 45, 46, 47], axis=0)
    v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, v65, v66, v67, v68, v69, v70, v71, v72, v73 = fnp.split(O0, [7, 9, 12, 14, 15, 17, 18, 19, 20, 21, 23, 24, 26, 28, 29, 30, 31, 35, 37, 42, 44, 46], axis=0)
    v74, v75, v76 = fnp.split(O0, [20, 22], axis=0)
    v77, v78, v79, v80, v81, v82, v83, v84, v85, v86, v87, v88, v89, v90 = fnp.split(W0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], axis=0)
    v91, v92, v93, v94, v95, v96, v97 = fnp.split(W0, [2, 4, 6, 8, 10, 12], axis=0)
    v98, v99, v100, v101, v102, v103, v104 = fnp.split(W0, [1, 3, 5, 9, 11, 13], axis=0)
    fnp.add(v0, v12, out=v77)
    fnp.add(v8, v6, out=v80)
    fnp.add(v2, v14, out=v79)
    fnp.add(v1, v13, out=v84)
    v105 = fnp.add(v8, v11)
    fnp.subtract(v6, v7, out=v83)
    fnp.subtract(v5, v94, out=v73)
    fnp.add(v9, v84, out=v58)
    fnp.subtract(v105, v10, out=v48)
    fnp.subtract(v105, v9, out=v42)
    fnp.subtract(v83, v4, out=v47)
    v106 = fnp.add(v77, v79)
    fnp.multiply(v106, h, out=v78)
    fnp.add(v8, v91, out=v21)
    fnp.subtract(v99, v6, out=v37)
    v107 = fnp.subtract(v49, v42)
    fnp.subtract(v78, v1, out=v22)
    v108 = fnp.subtract(v77, v78)
    fnp.add(v3, v108, out=v28)
    v109 = fnp.add(v80, v107)
    fnp.multiply(v109, h, out=v40)
    fnp.add(v15, v28, out=v82)
    fnp.subtract(v40, v7, out=v87)
    fnp.add(v11, v40, out=v90)
    fnp.add(v67, v40, out=v81)
    fnp.subtract(v87, v50, out=v41)
    fnp.subtract(v100, v69, out=v34)
    fnp.subtract(v59, v72, out=v103)
    fnp.subtract(v14, v89, out=v23)
    fnp.subtract(v12, v88, out=v27)
    fnp.subtract(v90, v23, out=v62)
    fnp.add(v23, v52, out=v95)
    fnp.subtract(v102, v27, out=v61)
    fnp.subtract(v60, v107, out=v26)
    fnp.subtract(v82, v75, out=v64)
    fnp.subtract(v95, v22, out=v71)
    fnp.subtract(v13, v85, out=v29)
    fnp.add(v26, v93, out=v54)
    fnp.add(v97, v46, out=v63)
    fnp.add(v108, v35, out=v55)
    fnp.subtract(v86, v45, out=v57)
    fnp.subtract(v78, v45, out=v66)
    fnp.add(v89, v32, out=v24)
    fnp.subtract(v88, v32, out=v25)
    fnp.subtract(v96, v57, out=v56)
    fnp.positive(v19, out=v43)
    fnp.positive(v11, out=v39)
    fnp.positive(v17, out=v38)
    fnp.positive(v20, out=v44)
    fnp.positive(v8, out=v30)
    fnp.positive(v1, out=v31)
    fnp.positive(v3, out=v65)


def _k968f_2_0_2(I0, W0, O0, O1):
    h = _c(0.5)
    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15 = fnp.split(I0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], axis=0)
    v16, v17, v18, v19, v20 = fnp.split(I0, [6, 8, 12, 14], axis=0)
    v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36 = fnp.split(O0, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 19, 21, 22], axis=0)
    v37, v38, v39, v40, v41, v42, v43, v44, v45, v46, v47, v48 = fnp.split(O0, [7, 9, 12, 14, 15, 17, 18, 19, 20, 21, 23], axis=0)
    v49, v50, v51 = fnp.split(O0, [20, 22], axis=0)
    v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, v65, v66, v67 = fnp.split(O1, [2, 4, 5, 6, 7, 11, 13, 14, 16, 18, 19, 20, 21, 22, 23], axis=0)
    v68, v69, v70, v71, v72, v73, v74, v75, v76, v77 = fnp.split(O1, [6, 8, 10, 11, 12, 13, 18, 20, 22], axis=0)
    v78, v79, v80, v81, v82, v83, v84, v85, v86, v87, v88, v89, v90, v91 = fnp.split(W0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], axis=0)
    v92, v93, v94, v95, v96, v97, v98 = fnp.split(W0, [2, 4, 6, 8, 10, 12], axis=0)
    v99, v100, v101, v102, v103, v104, v105 = fnp.split(W0, [1, 3, 5, 9, 11, 13], axis=0)
    fnp.add(v0, v12, out=v78)
    fnp.add(v8, v6, out=v81)
    fnp.add(v2, v14, out=v80)
    fnp.add(v1, v13, out=v85)
    v106 = fnp.add(v8, v11)
    fnp.subtract(v6, v7, out=v84)
    fnp.subtract(v5, v95, out=v77)
    fnp.add(v9, v85, out=v44)
    fnp.subtract(v106, v10, out=v65)
    fnp.subtract(v106, v9, out=v59)
    fnp.subtract(v84, v4, out=v64)
    v107 = fnp.add(v78, v80)
    fnp.multiply(v107, h, out=v79)
    fnp.add(v8, v92, out=v21)
    fnp.subtract(v100, v6, out=v69)
    v108 = fnp.subtract(v66, v59)
    fnp.subtract(v79, v1, out=v22)
    v109 = fnp.subtract(v78, v79)
    fnp.add(v3, v109, out=v28)
    v110 = fnp.add(v81, v108)
    fnp.multiply(v110, h, out=v72)
    fnp.add(v15, v28, out=v83)
    fnp.subtract(v72, v7, out=v88)
    fnp.add(v11, v72, out=v91)
    fnp.add(v56, v72, out=v82)
    fnp.subtract(v88, v67, out=v73)
    fnp.subtract(v101, v58, out=v34)
    fnp.subtract(v45, v76, out=v104)
    fnp.subtract(v14, v90, out=v23)
    fnp.subtract(v12, v89, out=v27)
    fnp.subtract(v91, v23, out=v48)
    fnp.add(v23, v38, out=v96)
    fnp.subtract(v103, v27, out=v47)
    fnp.subtract(v46, v108, out=v26)
    fnp.subtract(v83, v50, out=v53)
    fnp.subtract(v96, v22, out=v75)
    fnp.subtract(v13, v86, out=v29)
    fnp.add(v26, v94, out=v40)
    fnp.add(v98, v63, out=v52)
    fnp.add(v109, v35, out=v41)
    fnp.subtract(v87, v62, out=v43)
    fnp.subtract(v79, v62, out=v55)
    fnp.add(v90, v32, out=v24)
    fnp.subtract(v89, v32, out=v25)
    fnp.subtract(v97, v43, out=v42)
    fnp.positive(v19, out=v60)
    fnp.positive(v11, out=v71)
    fnp.positive(v17, out=v70)
    fnp.positive(v20, out=v61)
    fnp.positive(v8, out=v30)
    fnp.positive(v1, out=v31)
    fnp.positive(v3, out=v54)


def _k968f_2_1_1(I0, W0, O0):
    h = _c(0.5)
    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15 = fnp.split(I0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], axis=0)
    v16, v17, v18, v19, v20, v21, v22, v23 = fnp.split(I0, [3, 5, 7, 10, 12, 13, 15], axis=0)
    v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61 = fnp.split(O0, [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13, 15, 16, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 31, 33, 35, 36, 37, 39, 41, 42, 43, 44, 45, 46, 47], axis=0)
    v62, v63, v64, v65, v66, v67, v68, v69, v70, v71, v72, v73, v74, v75, v76 = fnp.split(O0, [2, 4, 6, 8, 12, 13, 17, 19, 22, 24, 30, 31, 35, 37], axis=0)
    v77, v78, v79, v80, v81, v82, v83, v84, v85, v86, v87, v88 = fnp.split(W0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], axis=0)
    v89, v90, v91, v92, v93 = fnp.split(W0, [2, 6, 8, 10], axis=0)
    v94, v95, v96, v97, v98, v99, v100 = fnp.split(W0, [1, 3, 5, 7, 9, 11], axis=0)
    v101 = fnp.subtract(v8, v11)
    v102 = fnp.subtract(v10, v1)
    fnp.subtract(v0, v3, out=v77)
    v103 = fnp.subtract(v4, v7)
    fnp.add(v10, v14, out=v81)
    fnp.subtract(v1, v13, out=v80)
    fnp.subtract(v10, v101, out=v44)
    fnp.subtract(v103, v5, out=v58)
    fnp.subtract(v6, v103, out=v59)
    fnp.subtract(v2, v81, out=v38)
    fnp.add(v96, v18, out=v71)
    fnp.subtract(v9, v80, out=v61)
    v104 = fnp.add(v101, v77)
    fnp.multiply(v104, h, out=v78)
    fnp.subtract(v89, v1, out=v37)
    v105 = fnp.subtract(v43, v42)
    fnp.subtract(v78, v10, out=v57)
    fnp.add(v4, v78, out=v41)
    fnp.subtract(v78, v101, out=v82)
    fnp.subtract(v12, v82, out=v31)
    v106 = fnp.subtract(v105, v102)
    fnp.multiply(v106, h, out=v51)
    fnp.subtract(v31, v15, out=v88)
    fnp.add(v102, v51, out=v52)
    fnp.subtract(v51, v22, out=v99)
    fnp.add(v75, v69, out=v91)
    fnp.subtract(v61, v52, out=v85)
    fnp.subtract(v86, v58, out=v39)
    fnp.subtract(v84, v3, out=v29)
    fnp.add(v11, v85, out=v40)
    fnp.subtract(v83, v39, out=v30)
    fnp.subtract(v93, v65, out=v53)
    fnp.add(v31, v29, out=v79)
    fnp.add(v40, v86, out=v60)
    v107 = fnp.subtract(v40, v29)
    fnp.subtract(v105, v30, out=v27)
    fnp.subtract(v41, v79, out=v25)
    fnp.add(v40, v79, out=v26)
    fnp.add(v7, v107, out=v32)
    fnp.add(v41, v107, out=v56)
    fnp.subtract(v63, v88, out=v54)
    fnp.subtract(v97, v63, out=v34)
    fnp.add(v84, v25, out=v24)
    fnp.subtract(v25, v87, out=v33)
    fnp.add(v56, v95, out=v48)
    fnp.subtract(v98, v67, out=v28)
    fnp.subtract(v73, v92, out=v49)
    fnp.positive(v7, out=v46)
    fnp.positive(v22, out=v50)
    fnp.positive(v1, out=v36)
    fnp.positive(v15, out=v55)
    fnp.positive(v17, out=v35)
    fnp.positive(v20, out=v45)
    fnp.positive(v12, out=v47)


def _k968f_2_1_2(I0, W0, O0, O1):
    h = _c(0.5)
    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15 = fnp.split(I0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], axis=0)
    v16, v17, v18, v19, v20, v21, v22, v23 = fnp.split(I0, [3, 5, 7, 10, 12, 13, 15], axis=0)
    v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43 = fnp.split(O0, [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13, 15, 16, 18, 19, 20, 21, 22, 23], axis=0)
    v44, v45, v46, v47, v48, v49, v50, v51, v52, v53 = fnp.split(O0, [2, 4, 6, 8, 12, 13, 17, 19, 22], axis=0)
    v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, v65, v66, v67, v68, v69, v70, v71 = fnp.split(O1, [1, 3, 4, 5, 7, 9, 11, 12, 13, 15, 17, 18, 19, 20, 21, 22, 23], axis=0)
    v72, v73, v74, v75, v76 = fnp.split(O1, [6, 7, 11, 13], axis=0)
    v77, v78, v79, v80, v81, v82, v83, v84, v85, v86, v87, v88 = fnp.split(W0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], axis=0)
    v89, v90, v91, v92, v93 = fnp.split(W0, [2, 6, 8, 10], axis=0)
    v94, v95, v96, v97, v98, v99, v100 = fnp.split(W0, [1, 3, 5, 7, 9, 11], axis=0)
    v101 = fnp.subtract(v8, v11)
    v102 = fnp.subtract(v10, v1)
    fnp.subtract(v0, v3, out=v77)
    v103 = fnp.subtract(v4, v7)
    fnp.add(v10, v14, out=v81)
    fnp.subtract(v1, v13, out=v80)
    fnp.subtract(v10, v101, out=v54)
    fnp.subtract(v103, v5, out=v68)
    fnp.subtract(v6, v103, out=v69)
    fnp.subtract(v2, v81, out=v38)
    fnp.add(v96, v18, out=v53)
    fnp.subtract(v9, v80, out=v71)
    v104 = fnp.add(v101, v77)
    fnp.multiply(v104, h, out=v78)
    fnp.subtract(v89, v1, out=v37)
    v105 = fnp.subtract(v43, v42)
    fnp.subtract(v78, v10, out=v67)
    fnp.add(v4, v78, out=v41)
    fnp.subtract(v78, v101, out=v82)
    fnp.subtract(v12, v82, out=v31)
    v106 = fnp.subtract(v105, v102)
    fnp.multiply(v106, h, out=v61)
    fnp.subtract(v31, v15, out=v88)
    fnp.add(v102, v61, out=v62)
    fnp.subtract(v61, v22, out=v99)
    fnp.add(v75, v51, out=v91)
    fnp.subtract(v71, v62, out=v85)
    fnp.subtract(v86, v68, out=v39)
    fnp.subtract(v84, v3, out=v29)
    fnp.add(v11, v85, out=v40)
    fnp.subtract(v83, v39, out=v30)
    fnp.subtract(v93, v47, out=v63)
    fnp.add(v31, v29, out=v79)
    fnp.add(v40, v86, out=v70)
    v107 = fnp.subtract(v40, v29)
    fnp.subtract(v105, v30, out=v27)
    fnp.subtract(v41, v79, out=v25)
    fnp.add(v40, v79, out=v26)
    fnp.add(v7, v107, out=v32)
    fnp.add(v41, v107, out=v66)
    fnp.subtract(v45, v88, out=v64)
    fnp.subtract(v97, v45, out=v34)
    fnp.add(v84, v25, out=v24)
    fnp.subtract(v25, v87, out=v33)
    fnp.add(v66, v95, out=v58)
    fnp.subtract(v98, v49, out=v28)
    fnp.subtract(v73, v92, out=v59)
    fnp.positive(v7, out=v56)
    fnp.positive(v22, out=v60)
    fnp.positive(v1, out=v36)
    fnp.positive(v15, out=v65)
    fnp.positive(v17, out=v35)
    fnp.positive(v20, out=v55)
    fnp.positive(v12, out=v57)


def _k968f_2_2_1(I0, W0):
    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21 = fnp.split(I0, [2, 3, 5, 7, 8, 10, 11, 12, 13, 14, 15, 34, 36, 37, 38, 39, 40, 41, 43, 45, 47], axis=0)
    v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38 = fnp.split(I0, [14, 16, 17, 18, 19, 21, 22, 23, 24, 26, 27, 28, 30, 32, 33, 35], axis=0)
    v39, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, v65, v66, v67, v68, v69, v70, v71, v72, v73, v74, v75, v76, v77, v78, v79, v80, v81, v82, v83, v84, v85, v86, v87, v88, v89, v90, v91, v92, v93, v94, v95, v96, v97, v98, v99, v100, v101, v102, v103, v104, v105, v106 = fnp.split(W0, [1, 2, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 34, 35, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 48, 49, 50, 51, 53, 54, 55, 56, 58, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 71, 72, 74, 75, 76, 77, 79, 80], axis=0)
    v107, v108, v109, v110, v111, v112, v113, v114, v115, v116, v117, v118, v119, v120, v121, v122, v123, v124, v125, v126, v127, v128, v129, v130, v131, v132, v133, v134, v135, v136, v137 = fnp.split(W0, [2, 4, 5, 7, 9, 11, 12, 14, 16, 17, 19, 21, 23, 25, 27, 29, 31, 32, 34, 36, 38, 44, 46, 47, 49, 51, 57, 59, 60, 62], axis=0)
    v138, v139, v140, v141, v142, v143, v144, v145, v146, v147, v148, v149, v150, v151, v152, v153, v154, v155, v156, v157, v158, v159, v160, v161, v162, v163, v164, v165 = fnp.split(W0, [13, 15, 17, 18, 22, 24, 26, 28, 30, 33, 35, 37, 39, 41, 43, 45, 47, 48, 50, 52, 53, 55, 57, 58, 61, 63, 65], axis=0)
    v166 = fnp.subtract(v1, v7)
    fnp.add(v37, v12, out=v107)
    fnp.add(v34, v18, out=v114)
    fnp.subtract(v5, v34, out=v108)
    fnp.subtract(v8, v166, out=v68)
    v167 = fnp.subtract(v166, v40)
    v168 = fnp.add(v50, v41)
    v169 = fnp.subtract(v167, v168)
    v170 = fnp.subtract(v36, v169)
    fnp.add(v170, v35, out=v157)
    fnp.subtract(v168, v82, out=v71)
    fnp.subtract(v0, v6, out=v118)
    fnp.add(v25, v55, out=v46)
    fnp.add(v167, v55, out=v51)
    fnp.subtract(v27, v139, out=v72)
    fnp.add(v150, v19, out=v110)
    fnp.add(v43, v31, out=v121)
    v171 = fnp.add(v24, v46)
    fnp.subtract(v28, v40, out=v45)
    fnp.subtract(v111, v23, out=v112)
    fnp.add(v49, v39, out=v106)
    fnp.subtract(v47, v169, out=v62)
    fnp.subtract(v145, v112, out=v119)
    fnp.subtract(v20, v72, out=v146)
    fnp.subtract(v13, v41, out=v158)
    fnp.add(v83, v56, out=v117)
    fnp.add(v54, v57, out=v125)
    fnp.add(v26, v66, out=v78)
    v172 = fnp.add(v21, v66)
    fnp.add(v172, v39, out=v69)
    fnp.subtract(v30, v56, out=v76)
    fnp.subtract(v141, v69, out=v70)
    fnp.subtract(v3, v127, out=v79)
    fnp.add(v14, v155, out=v161)
    fnp.subtract(v154, v148, out=v140)
    fnp.add(v115, v2, out=v88)
    fnp.subtract(v63, v60, out=v77)
    fnp.add(v88, v153, out=v163)
    fnp.subtract(v67, v171, out=v94)
    fnp.subtract(v171, v44, out=v59)
    fnp.add(v53, v144, out=v98)
    fnp.add(v33, v10, out=v113)
    fnp.subtract(v90, v63, out=v97)
    fnp.subtract(v16, v7, out=v81)
    fnp.subtract(v132, v39, out=v159)
    fnp.subtract(v85, v4, out=v58)
    fnp.subtract(v143, v120, out=v152)
    fnp.subtract(v74, v29, out=v80)
    fnp.subtract(v44, v80, out=v96)
    fnp.add(v131, v48, out=v164)
    fnp.add(v93, v90, out=v103)
    v173 = fnp.add(v84, v161)
    fnp.subtract(v173, v64, out=v105)
    fnp.add(v32, v61, out=v89)
    v174 = fnp.add(v92, v9)
    fnp.add(v174, v52, out=v101)
    fnp.add(v17, v169, out=v109)
    fnp.subtract(v42, v134, out=v160)
    fnp.add(v87, v129, out=v100)
    fnp.subtract(v86, v80, out=v73)
    fnp.add(v136, v151, out=v65)
    fnp.subtract(v124, v64, out=v102)
    fnp.add(v123, v149, out=v104)
    fnp.add(v91, v68, out=v95)
    fnp.subtract(v75, v15, out=v99)


def _k968f_2_2_2(I0, I1, W0):
    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11 = fnp.split(I0, [2, 3, 5, 7, 8, 10, 11, 12, 13, 14, 15], axis=0)
    v12, v13, v14, v15, v16, v17, v18, v19, v20 = fnp.split(I0, [14, 16, 17, 18, 19, 21, 22, 23], axis=0)
    v21, v22, v23, v24, v25, v26, v27, v28 = fnp.split(I1, [2, 3, 4, 6, 8, 9, 11], axis=0)
    v29, v30, v31, v32, v33, v34, v35, v36, v37, v38, v39 = fnp.split(I1, [10, 12, 13, 14, 15, 16, 17, 19, 21, 23], axis=0)
    v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63, v64, v65, v66, v67, v68, v69, v70, v71, v72, v73, v74, v75, v76, v77, v78, v79, v80, v81, v82, v83, v84, v85, v86, v87, v88, v89, v90, v91, v92, v93, v94, v95, v96, v97, v98, v99, v100, v101, v102, v103, v104, v105, v106, v107 = fnp.split(W0, [1, 2, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 34, 35, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 48, 49, 50, 51, 53, 54, 55, 56, 58, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 71, 72, 74, 75, 76, 77, 79, 80], axis=0)
    v108, v109, v110, v111, v112, v113, v114, v115, v116, v117, v118, v119, v120, v121, v122, v123, v124, v125, v126, v127, v128, v129, v130, v131, v132, v133, v134, v135, v136, v137, v138 = fnp.split(W0, [2, 4, 5, 7, 9, 11, 12, 14, 16, 17, 19, 21, 23, 25, 27, 29, 31, 32, 34, 36, 38, 44, 46, 47, 49, 51, 57, 59, 60, 62], axis=0)
    v139, v140, v141, v142, v143, v144, v145, v146, v147, v148, v149, v150, v151, v152, v153, v154, v155, v156, v157, v158, v159, v160, v161, v162, v163, v164, v165, v166 = fnp.split(W0, [13, 15, 17, 18, 22, 24, 26, 28, 30, 33, 35, 37, 39, 41, 43, 45, 47, 48, 50, 52, 53, 55, 57, 58, 61, 63, 65], axis=0)
    v167 = fnp.subtract(v1, v7)
    fnp.add(v27, v30, out=v108)
    fnp.add(v24, v36, out=v115)
    fnp.subtract(v5, v24, out=v109)
    fnp.subtract(v8, v167, out=v69)
    v168 = fnp.subtract(v167, v41)
    v169 = fnp.add(v51, v42)
    v170 = fnp.subtract(v168, v169)
    v171 = fnp.subtract(v26, v170)
    fnp.add(v171, v25, out=v158)
    fnp.subtract(v169, v83, out=v72)
    fnp.subtract(v0, v6, out=v119)
    fnp.add(v15, v56, out=v47)
    fnp.add(v168, v56, out=v52)
    fnp.subtract(v17, v140, out=v73)
    fnp.add(v151, v37, out=v111)
    fnp.add(v44, v21, out=v122)
    v172 = fnp.add(v14, v47)
    fnp.subtract(v18, v41, out=v46)
    fnp.subtract(v112, v13, out=v113)
    fnp.add(v50, v40, out=v107)
    fnp.subtract(v48, v170, out=v63)
    fnp.subtract(v146, v113, out=v120)
    fnp.subtract(v38, v73, out=v147)
    fnp.subtract(v31, v42, out=v159)
    fnp.add(v84, v57, out=v118)
    fnp.add(v55, v58, out=v126)
    fnp.add(v16, v67, out=v79)
    v173 = fnp.add(v39, v67)
    fnp.add(v173, v40, out=v70)
    fnp.subtract(v20, v57, out=v77)
    fnp.subtract(v142, v70, out=v71)
    fnp.subtract(v3, v128, out=v80)
    fnp.add(v32, v156, out=v162)
    fnp.subtract(v155, v149, out=v141)
    fnp.add(v116, v2, out=v89)
    fnp.subtract(v64, v61, out=v78)
    fnp.add(v89, v154, out=v164)
    fnp.subtract(v68, v172, out=v95)
    fnp.subtract(v172, v45, out=v60)
    fnp.add(v54, v145, out=v99)
    fnp.add(v23, v10, out=v114)
    fnp.subtract(v91, v64, out=v98)
    fnp.subtract(v34, v7, out=v82)
    fnp.subtract(v133, v40, out=v160)
    fnp.subtract(v86, v4, out=v59)
    fnp.subtract(v144, v121, out=v153)
    fnp.subtract(v75, v19, out=v81)
    fnp.subtract(v45, v81, out=v97)
    fnp.add(v132, v49, out=v165)
    fnp.add(v94, v91, out=v104)
    v174 = fnp.add(v85, v162)
    fnp.subtract(v174, v65, out=v106)
    fnp.add(v22, v62, out=v90)
    v175 = fnp.add(v93, v9)
    fnp.add(v175, v53, out=v102)
    fnp.add(v35, v170, out=v110)
    fnp.subtract(v43, v135, out=v161)
    fnp.add(v88, v130, out=v101)
    fnp.subtract(v87, v81, out=v74)
    fnp.add(v137, v152, out=v66)
    fnp.subtract(v125, v65, out=v103)
    fnp.add(v124, v150, out=v105)
    fnp.add(v92, v69, out=v96)
    fnp.subtract(v76, v33, out=v100)

_K968F = {(1, 0, 1): _k968f_1_0_1, (1, 1, 1): _k968f_1_1_1, (1, 2, 1): _k968f_1_2_1, (2, 0, 1): _k968f_2_0_1, (2, 0, 2): _k968f_2_0_2, (2, 1, 1): _k968f_2_1_1, (2, 1, 2): _k968f_2_1_2, (2, 2, 1): _k968f_2_2_1, (2, 2, 2): _k968f_2_2_2}


def _k968n(shape):
    n = 4
    for s in shape:
        n *= int(s)
    return n


def _k968tp(pa1, pa2, L):
    """K968: Morton axis order of an operand: the four level-2 bit axes first (bit order pa2), then the level-1 ones (pa1)"""
    l1, l2 = (0, 2, 1, 3), (4, 6, 5, 7)
    return [l2[t] for t in _K968BP[pa2]] + [l1[t] for t in _K968BP[pa1]] + list(range(8, 2 * L + 2))


def _k968tpo(L):
    """K968: transpose of the result blocks (l2 bits in P's level-2 output order, then l1 bits) back to Morton order"""
    l1, l2 = (0, 2, 1, 3), (4, 6, 5, 7)
    mort = [l2[t] for t in _K968BP[_K968D[(2, 2)]['pb']]] + [l1[t] for t in _K968BP[_K968D[(1, 2)]['pb']]]
    return [mort.index(q) for q in range(8)] + list(range(8, 2 * L + 2))


def _k968l1(side, IX, dt):
    """K968: level-1 L (side 0) or R (side 1) on IX (lead, 16 l1 blocks, ...): the products (lead, 48, ...)"""
    d = _K968D[(1, side)]
    nt = d['nt']
    sh = tuple(int(x) for x in IX.shape)
    if sh[0] * (nt + 48) * _k968n(sh[2:]) > K487CAP:
        O = fnp.empty(sh[:1] + (48,) + sh[2:], dtype=dt)
        Iv, Ov = fnp.unstack(IX, axis=1), fnp.unstack(O, axis=1)
        (_g48R if side else _g48L)([Iv[s] for s in d['pin']], [Ov[s] for s in d['pi']])
        return O
    W = fnp.empty(sh[:1] + (nt + 48,) + sh[2:], dtype=dt)
    _K968F[(1, side, 1)](IX, W)
    return W[:, nt:]


def _k968l2(side, I2, Oq, dt):
    """K968: level-2 L/R from I2 (16 l2 blocks, ...) into the product parts Oq (q4 views, (48 / NP, ...))"""
    d = _K968D[(2, side)]
    nt = d['nt']
    rest = tuple(int(x) for x in I2.shape[1:])
    if len(Oq) not in d['nps'] or nt * _k968n(rest) > K487CAP:
        Iv = fnp.unstack(I2, axis=0)
        Ov = [v for P in Oq for v in fnp.unstack(P, axis=0)]
        (_g48R if side else _g48L)([Iv[s] for s in d['pin']], [Ov[s] for s in d['pi']])
        return
    _K968F[(2, side, len(Oq))](I2, fnp.empty((nt,) + rest, dtype=dt) if nt else None, *Oq)


def _k968p2(CPq, dt):
    """K968: level-2 P from the product parts CPq (q4 views): L2C (16 l2 blocks, ...)"""
    d = _K968D[(2, 2)]
    nt = d['nt']
    rest = tuple(int(x) for x in CPq[0].shape[1:])
    if len(CPq) not in d['nps'] or (nt + 16) * _k968n(rest) > K487CAP:
        L2C = fnp.empty((16,) + rest, dtype=dt)
        Iv = [v for P in CPq for v in fnp.unstack(P, axis=0)]
        Ov = fnp.unstack(L2C, axis=0)
        _g48P([Iv[s] for s in d['pi']], [Ov[s] for s in d['pout']])
        return L2C
    W = fnp.empty((nt + 16,) + rest, dtype=dt)
    _K968F[(2, 2, len(CPq))](*CPq, W)
    return W[nt:]


def _k968p1(L2C, dt):
    """K968: level-1 P on L2C (lead, 48, ...): the result blocks (lead, 16 l1 blocks, ...)"""
    d = _K968D[(1, 2)]
    nt = d['nt']
    sh = tuple(int(x) for x in L2C.shape)
    if sh[0] * (nt + 16) * _k968n(sh[2:]) > K487CAP:
        OUT = fnp.empty(sh[:1] + (16,) + sh[2:], dtype=dt)
        Iv, Ov = fnp.unstack(L2C, axis=1), fnp.unstack(OUT, axis=1)
        _g48P([Iv[s] for s in d['pi']], [Ov[s] for s in d['pout']])
        return OUT
    W = fnp.empty(sh[:1] + (nt + 16,) + sh[2:], dtype=dt)
    _K968F[(1, 2, 1)](L2C, W)
    return W[:, nt:]


def _k968blk(X, R, C, rows, cols, L, bits):
    """K968: _k950blk with the eight level-1 / level-2 bit axes in the order bits (0..3 = i1 i2 j1 j2, 4..7 = i3 i4 j3 j4):
    the same reshape and one free transpose"""
    v = fnp.reshape(X, [R] + [2] * L + [rows >> L] + [C] + [2] * L + [cols >> L])
    ax = (1, 2, L + 3, L + 4, 3, 4, L + 5, L + 6)
    return fnp.transpose(v, [0, L + 2] + [ax[b] for b in bits] + [5, L + 7, L + 1, 2 * L + 3])


def _k968bits(lv1, lv2, swap=False):
    """K968: bit order of an operand view: level-1 bits in design order lv1, level-2 bits in order lv2 (l2 first if swap)"""
    b1 = [t for t in _K968BP[lv1]]
    b2 = [4 + t for t in _K968BP[lv2]]
    return b2 + b1 if swap else b1 + b2


def _msm482k968(A, B, L):
    """K968: _msm482ks (K794, K798, K957 paths) with the six <4,4,4;48> program runs grouped (_k968l1/_k968l2/_k968p2/
    _k968p1). Operand blocks are laid out level-2 bits first so each level's slot axis is a plain axis; the products
    sit at the design's slots (pi), the same for L, R and P, so every product, every C block and every output element
    is the same float32 value as in _msm482ks."""
    m, k = A.shape
    n = B.shape[1]
    N = L - 5
    m0, k0, n0 = m >> L, k >> L, n >> L
    tpa = _k968tp(_K968D[(1, 0)]['pb'], _K968D[(2, 0)]['pb'], L)
    tpb = _k968tp(_K968D[(1, 1)]['pb'], _K968D[(2, 1)]['pb'], L)
    Am = _psi4(_k957mpt(A, m, k, L, tpa), 8)
    Bm = _psi4(_k957mpt(B, k, n, L, tpb), 8)
    for _j in range(N):   # K987k: every nested Winograd level (was N <= 1)
        Am, Bm = _psi4(Am, 9 + _j), _psi4(Bm, 9 + _j)
    ra, rb, rc = (4,) * N + _FQ + (m0, k0), (4,) * N + _FQ + (k0, n0), (4,) * N + _FQ + (m0, n0)
    I2A = _k968l1(0, fnp.reshape(Am, [16, 16] + list(ra)), A.dtype)
    I2B = _k968l1(1, fnp.reshape(Bm, [16, 16] + list(rb)), B.dtype)
    del Am, Bm
    NP = NPART
    if K803 and max(m0 * k0, k0 * n0, m0 * n0) * 48 * 48 * 7 ** N * 4 * 4 <= K487CAP:
        NP = 1
    h2 = 48 // NP
    q4 = (slice(None), slice(None)) + (slice(0, 4),) * N
    BAp = [fnp.empty((h2, 48) + (7,) * N + _FQ + (m0, k0), dtype=A.dtype) for _ in range(NP)]
    BBp = [fnp.empty((h2, 48) + (7,) * N + _FQ + (k0, n0), dtype=B.dtype) for _ in range(NP)]
    _k968l2(0, I2A, [P[q4] for P in BAp], A.dtype)
    _k968l2(1, I2B, [P[q4] for P in BBp], B.dtype)
    del I2A, I2B
    CP = []
    for BA, BB in zip(BAp, BBp):
        for l in range(N):
            sel = (slice(None),) * (l + 3) + (slice(0, 4),) * (N - 1 - l)
            a = fnp.unstack(_sv(BA, sel), axis=l + 2)
            fnp.subtract(a[1], a[3], out=a[4])
            fnp.add(a[1], a[2], out=a[5])
            fnp.subtract(a[0], a[1], out=a[6])
            b = fnp.unstack(_sv(BB, sel), axis=l + 2)
            fnp.subtract(b[1], b[0], out=b[4])
            fnp.subtract(b[3], b[1], out=b[5])
            fnp.add(b[1], b[2], out=b[6])
        a11, a12, a21, a22 = _q4f(BA, N + 2)
        b11, b12, b21, b22 = _q4f(BB, N + 2)
        e2, e3, e7 = a12 - a22, a12 + a21, a11 - a12
        f2, f3, f7 = b12 - b11, b22 - b12, b12 + b21
        m1 = fnp.matmul(a12, b12)
        m2 = fnp.matmul(e2, f2)
        m3 = fnp.matmul(e3, f3)
        m4 = fnp.matmul(a21, b21)
        m5 = fnp.matmul(a11, b11)
        m6 = fnp.matmul(a22, b22)
        m7 = fnp.matmul(e7, f7)
        del e2, e3, e7, f2, f3, f7
        BC = fnp.empty((h2, 48) + (7,) * N + _FQ + (m0, n0), dtype=A.dtype)
        o11, o12, o21, o22 = _q4f(BC, N + 2)
        fnp.add(m3, m5, out=o11)
        fnp.subtract(m1, m2, out=o12)
        fnp.add(o12, m3, out=o12)
        fnp.add(o12, m7, out=o12)
        fnp.subtract(m2, m4, out=o21)
        fnp.add(m6, m7, out=o22)
        del m1, m2, m3, m4, m5, m6, m7
        for l in range(N - 1, -1, -1):
            sel = (slice(None),) * (l + 3) + (slice(0, 4),) * (N - 1 - l)
            c = fnp.unstack(_sv(BC, sel), axis=l + 2)
            fnp.add(c[0], c[5], out=c[0])
            fnp.subtract(c[1], c[4], out=c[1])
            fnp.add(c[1], c[5], out=c[1])
            fnp.add(c[1], c[6], out=c[1])
            fnp.subtract(c[4], c[2], out=c[2])
            fnp.add(c[3], c[6], out=c[3])
        CP.append(BC)
    del BAp, BBp
    L2C = _k968p2([P[q4] for P in CP], A.dtype)
    del CP
    OUT = _k968p1(L2C, A.dtype)
    del L2C
    if N:
        R = _psii4(fnp.reshape(OUT, [2] * 8 + [2, 2] * N + [4, m0, n0]), 8 + 2 * N)
        for _j in range(N - 1, 0, -1):   # K987k: the inner nested levels (N >= 2)
            R = _psii2(R, 8 + 2 * _j)
    else:
        R = fnp.reshape(OUT, [2] * 8 + [2, 2, m0, n0])
    O = fnp.empty((m, n), dtype=A.dtype)
    _psii2(fnp.transpose(R, _k968tpo(L)), 8, Y=_mperm(O, m, n, L))
    return O


def _msm40k968(A, B, kp, np_, f336, mp=None):
    """K950: A @ B with one rank-40 Smirnov DPS-accurate root (PLinOpt; f336 = 0: <3,6,3;40>, K927's read root;
    f336 = 1: <3,3,6;40>, its cyclic rotation, for N-heavy products such as the young transport) in grouped form
    (10 groups of 4 products factor with one Sylvester H4 on all three sides), on top of _msm482ks' structure at
    L = 5 (two 4x4x4:48 levels and the final Karstadt-Schwartz level), every level batched over the 40 products.
    psi and the 444 programs act within blocks, so they commute with the root; the 1/8 is one exact pass on C."""
    m, k = A.shape
    n = B.shape[1]
    L = 5
    if f336:
        (ra, ca), (rb, cb), (rc, cc) = (3, 3), (3, 6), (3, 6)
        pl, pr, pp, zl = (_g336hLf if K955 else _g336hL), (_g336hRf if K955 else _g336hR), _g336hP, 1
    else:
        (ra, ca), (rb, cb), (rc, cc) = (3, 6), (6, 3), (3, 3)
        pl, pr, pp, zl = (_g363hLf if K955 else _g363hL), (_g363hRf if K955 else _g363hR), _g363hP, 0
    mp = m if mp is None else mp   # K953: M zero-padded to mp rows
    mb, kb, nb = mp // ra, kp // ca, np_ // cb
    m0, k0, n0 = mb >> L, kb >> L, nb >> L
    if kp > k or mp > m:   # K953: the zero rows of a padded M ride in the same copy
        Ap = fnp.zeros((mp, kp), dtype=A.dtype)
        fnp.positive(A, out=Ap[:m, :k] if mp > m else Ap[:, :k])
        A = Ap
    if kp > k or np_ > n:
        Bp = fnp.zeros((kp, np_), dtype=B.dtype)
        fnp.positive(B, out=Bp[:k, :n])
        B = Bp
    Am = _psi4(_k968blk(A, ra, ca, mb, kb, L, _k968bits(_K968D[(1, 0)]['pb'], _K968D[(2, 0)]['pb'])), 10)   # K968
    Bm = _psi4(_k968blk(B, rb, cb, kb, nb, L, _k968bits(_K968D[(1, 1)]['pb'], _K968D[(2, 1)]['pb'])), 10)
    IA = fnp.reshape(Am, [ra * ca, 16, 16, 4, m0, k0])
    IB = fnp.reshape(Bm, [rb * cb, 16, 16, 4, k0, n0])
    del Am, Bm
    bs = (10, 4)
    nd = 2
    L0A = _k950root(IA, (16,) + bs + (16, 4, m0, k0), pl, zl)
    L0B = _k950root(IB, (16,) + bs + (16, 4, k0, n0), pr, 0)
    del IA, IB
    L1A = fnp.transpose(_k968l1(0, L0A, A.dtype), (3, 1, 0, 2, 4, 5, 6))   # K968: (16 l2 blocks, 48, 10, 4, 4, m0, k0)
    L1B = fnp.transpose(_k968l1(1, L0B, B.dtype), (3, 1, 0, 2, 4, 5, 6))
    del L0A, L0B
    big = max(m0 * k0, k0 * n0, m0 * n0) * 48 * 48 * 40 * 4 * 4
    NP = next(p for p in (1, 2, 3, 4, 6, 8, 12, 16, 24, 48) if big // p <= K487CAP)
    h2 = 48 // NP
    BAp = [fnp.empty((h2, 48) + bs + (4, m0, k0), dtype=A.dtype) for _ in range(NP)]
    BBp = [fnp.empty((h2, 48) + bs + (4, k0, n0), dtype=B.dtype) for _ in range(NP)]
    _k968l2(0, L1A, BAp, A.dtype)   # K968
    _k968l2(1, L1B, BBp, B.dtype)
    del L1A, L1B
    CP = []
    for BA, BB in zip(BAp, BBp):
        a11, a12, a21, a22 = fnp.unstack(BA, axis=2 + nd)
        b11, b12, b21, b22 = fnp.unstack(BB, axis=2 + nd)
        e2, e3, e7 = a12 - a22, a12 + a21, a11 - a12
        f2, f3, f7 = b12 - b11, b22 - b12, b12 + b21
        m1 = fnp.matmul(a12, b12)
        m2 = fnp.matmul(e2, f2)
        m3 = fnp.matmul(e3, f3)
        m4 = fnp.matmul(a21, b21)
        m5 = fnp.matmul(a11, b11)
        m6 = fnp.matmul(a22, b22)
        m7 = fnp.matmul(e7, f7)
        del e2, e3, e7, f2, f3, f7
        BC = fnp.empty((h2, 48) + bs + (4, m0, n0), dtype=A.dtype)
        o11, o12, o21, o22 = fnp.unstack(BC, axis=2 + nd)
        fnp.add(m3, m5, out=o11)
        fnp.subtract(m1, m2, out=o12)
        fnp.add(o12, m3, out=o12)
        fnp.add(o12, m7, out=o12)
        fnp.subtract(m2, m4, out=o21)
        fnp.add(m6, m7, out=o22)
        del m1, m2, m3, m4, m5, m6, m7
        CP.append(BC)
    del BAp, BBp
    L2C = _k968p2(CP, A.dtype)   # K968
    del CP
    OUT = _k968p1(L2C, A.dtype)   # K968: (16 l2 blocks, 16 l1 blocks, 10, 4, 4, m0, n0)
    del L2C
    CN = fnp.empty((rc * cc, 16, 16, 4, m0, n0), dtype=A.dtype)
    E0, E1, E2, E3 = fnp.unstack(OUT, axis=3)   # r_(g,c) = sum_s H[s,c] E_(g,s): one butterfly for all 10 groups
    v0, v1, v2, v3 = E0 + E1, E0 - E1, E2 + E3, E2 - E3
    del E0, E1, E2, E3, OUT
    RB = fnp.empty((4, 16, 16, 10, 4, m0, n0), dtype=A.dtype)
    rb_ = fnp.unstack(RB, axis=0)
    fnp.add(v0, v2, out=rb_[0]); fnp.add(v1, v3, out=rb_[1]); fnp.subtract(v0, v2, out=rb_[2]); fnp.subtract(v1, v3, out=rb_[3])
    del v0, v1, v2, v3
    pp([v for x in rb_ for v in fnp.unstack(x, axis=2)], fnp.unstack(CN, axis=0))
    fnp.multiply(CN, 0.125, out=CN)
    R = fnp.reshape(CN, [rc, cc] + [2] * 8 + [2, 2, m0, n0])
    O = fnp.empty((mp, np_), dtype=A.dtype)
    _psii2(R, 10, Y=_k968blk(O, rc, cc, mb, nb, L, _k968bits(_K968D[(1, 2)]['pb'], _K968D[(2, 2)]['pb'], True)))   # K968
    return O[:m, :n] if mp > m else (O[:, :n] if np_ > n else O)   # K953


def _k987pad(m, k, n, lev):
    """K987: the 128-padded shape when depth lev + 1 pays on it (no root, buffer cap kept), else None"""
    q = 2 << lev
    mp, kp, np_ = -(-m // q) * q, -(-k // q) * q, -(-n // q) * q
    if min(mp, kp, np_) >> (lev + 1) < LEAF:
        return None
    L = lev + 1; N = L - 5
    big = max((48 // NPART) * 48 * 7 ** N * 4 * (mp >> L) * max(kp >> L, np_ >> L) * 4, (48 // NPART) * 48 * 7 ** N * 4 * (mp >> L) * (np_ >> L) * 4,
              (48 // NPART) * 48 * 7 ** N * 4 * (kp >> L) * (np_ >> L) * 4)
    if big > K487CAP:
        return None
    if K1031 and _K1031[0]:   # K1031: a slow predict takes no new depth-7 product (a wall stage 1 always follows a K1031 trip)
        return None
    if K987T > 0:   # K987: wall guard (the roots' clock): no new depth-7 product after K987T s of predict
        t = _k950now()
        if t < 0 or _K950S[0] < 0 or t - _K950S[0] > K987T:
            return None
    if K950:
        s1, s2 = _K950S[1], _K950S[2]
        g = _k950gate(m, k, n, lev)
        _K950S[1], _K950S[2] = s1, s2
        if g is not None:
            return None
    c6 = _k950cur(m, k, n, lev)
    c7 = (_k950cur(mp, kp, np_, L) + (m * k if (mp > m or kp > k) else 0) + (k * n if (kp > k or np_ > n) else 0)
          + (m * n if (mp > m or np_ > n) else 0))
    if K987LOG:
        print(f'K987 {m} {k} {n} -> {mp} {kp} {np_} c6 {c6:.4e} c7 {c7:.4e} {c7 < (1.0 - K987MIN) * c6}', flush=True)
    return (mp, kp, np_) if c7 < (1.0 - K987MIN) * c6 else None


def _k987z(X, r, c):
    """K987: X zero-padded to r x c"""
    Z = fnp.zeros((r, c), dtype=X.dtype)
    fnp.positive(X, out=Z[:int(X.shape[0]), :int(X.shape[1])])
    return Z


def mm2(A, B, cap=None):
    if _K1022[1] and not _K1032[0]:   # K1022 stage 2: plain product (K1032S: a capped stage 2 takes the normal path at the capped depth)
        return A @ B
    """K487: mm with the two-level 4x4x4:48 path for big unchunked products; mm otherwise"""
    m, k = A.shape
    n = B.shape[1]
    if K487:
        lev = 0
        top = LEV if cap is None else cap
        if _K1032[0]:   # K1032: depth-cap stage
            top = min(top, _K1032[0])
        while (lev < top and m % (2 << lev) == 0 and k % (2 << lev) == 0
               and n % (2 << lev) == 0 and min(m, k, n) >> (lev + 1) >= LEAF):
            lev += 1
        if K987 and lev == top and top == 6 and m * k * n >= K487MIN * 1073741824:   # K987
            _p7 = _k987pad(m, k, n, lev)
            if _p7 is not None:
                mp7, kp7, np7 = _p7
                Ap = A if (mp7 == m and kp7 == k) else _k987z(A, mp7, kp7)
                Bp = B if (kp7 == k and np7 == n) else _k987z(B, kp7, np7)
                C7 = (_msm482ks if K793 else _msm482)(Ap, Bp, lev + 1)
                return C7 if (mp7 == m and np7 == n) else C7[:m, :n]
        if lev >= 5 and m * k * n >= K487MIN * 1073741824 and not _K1022[0]:   # K1022: not once the wall guard has tripped
            N = lev - 5
            big = (48 // NPART) * 48 * 7 ** N * 4 * (m >> lev) * max(k >> lev, n >> lev) * 4 * max(1, (k >> lev) and 1)
            big = max(big, (48 // NPART) * 48 * 7 ** N * 4 * (m >> lev) * (n >> lev) * 4,
                      (48 // NPART) * 48 * 7 ** N * 4 * (k >> lev) * (n >> lev) * 4)
            if big <= K487CAP:
                if K950:   # K950: a rank-40 root where it pays (gate, wall guard, call budget)
                    _g = _k950gate(m, k, n, lev)
                    if _g is not None:
                        return _msm40(A, B, *_g)
                return (_msm482ks if K793 else _msm482)(A, B, lev)
    return mm(A, B, cap)


K950 = int(__import__('os').environ.get('K950', '1'))   # K950 (10-13, kit/k995_k972.py): rank-40 roots on big mm2 products (1 = <3,6,3;40> or <3,3,6;40>, whichever the model prefers; 2 = 336 only; 3 = 363 only; 0 = bit-identical to the base)
K950MIN = float(__import__('os').environ.get('K950MIN', '0.02'))   # K950: modelled bill saving needed to take a root (fraction of the current mm2 bill)
K950T = float(__import__('os').environ.get('K950T', '90'))   # K950: wall guard, no new root once this many seconds of predict have elapsed (0 = no guard)
K950CB = int(__import__('os').environ.get('K950CB', '2000'))   # K950: extra server-call budget of the roots per predict (0 = no cap)
K950SZ = float(__import__('os').environ.get('K950SZ', '2.0'))   # K950: only products of at least K950SZ * 1024^3
K987 = int(__import__('os').environ.get('K987', '1'))   # K987 (10-14): Strassen depth 7 on zero-padded operands where it pays and no root takes the product; 0 = off, bit-identical
K987MIN = float(__import__('os').environ.get('K987MIN', '0.02'))   # K987: modelled saving needed (fraction of the depth-6 bill)
K987LOG = int(__import__('os').environ.get('K987LOG', '0'))   # K987: print each decision
K987T = float(__import__('os').environ.get('K987T', '0'))   # K987: wall guard in predict seconds (0 = none)
K950LOG = int(__import__('os').environ.get('K950LOG', '0'))   # K950: research only, print every gated product
_K950OPS = (67, 67, 90, 45, 57, 63, 60, 59, 33)   # K950: block passes of _g48L/R/P, _g336hL/R/P, _g363hL/R/P (counted by k950/build.py)
_K950X = (182, 200)   # K950: extra server calls per root, (363, 336), rounded up from the replica (k950/RESULT.md)


# ---- K927 generated by fmmnew/gen363h.py (grouped <3,6,3;40> DPS-accurate root; do not edit by hand)

def _g363hL(I, O):
    (i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15, i16, i17,) = I
    (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15, o16, o17, o18, o19, o20, o21, o22, o23, o24, o25, o26, o27, o28, o29, o30, o31, o32, o33, o34, o35, o36, o37, o38, o39,) = O
    t0 = fnp.add(i11, i2)
    t1 = fnp.subtract(i15, i4)
    t2 = fnp.add(i10, i13)
    t3 = fnp.add(i14, i6)
    t4 = fnp.subtract(i1, i9)
    t5 = fnp.subtract(i0, i17)
    t6 = fnp.subtract(t2, t3)
    t7 = fnp.add(t0, t4)
    t8 = fnp.subtract(t1, t5)
    _x = fnp.negative(t0)
    fnp.positive(_x, out=o0)
    fnp.positive(t1, out=o1)
    fnp.positive(t2, out=o2)
    _x = fnp.add(i5, i8)
    fnp.subtract(_x, i16, out=o3)
    fnp.add(i13, i14, out=o4)
    _x = fnp.negative(i0)
    fnp.subtract(_x, i4, out=o5)
    fnp.subtract(i6, i10, out=o6)
    fnp.subtract(i12, i16, out=o7)
    fnp.subtract(i3, i5, out=o8)
    fnp.add(i7, i8, out=o9)
    _x = fnp.add(i7, i16)
    fnp.subtract(_x, i3, out=o10)
    _x = fnp.add(i5, i7)
    fnp.subtract(_x, i12, out=o11)
    fnp.add(i1, i11, out=o12)
    fnp.subtract(i15, i0, out=o13)
    fnp.add(i15, i17, out=o14)
    _x = fnp.negative(t6)
    fnp.positive(_x, out=o15)
    fnp.add(i9, i11, out=o16)
    fnp.positive(t7, out=o17)
    fnp.add(i1, i2, out=o18)
    fnp.add(i6, i10, out=o19)
    fnp.positive(t3, out=o20)
    fnp.subtract(i9, i2, out=o21)
    fnp.subtract(i17, i4, out=o22)
    fnp.subtract(i13, i6, out=o23)
    _x = fnp.negative(i12)
    fnp.subtract(_x, i16, out=o24)
    fnp.subtract(i1, i2, out=o25)
    fnp.subtract(i7, i8, out=o26)
    fnp.subtract(i13, i14, out=o27)
    _x = fnp.negative(t6)
    fnp.positive(_x, out=o28)
    fnp.positive(t8, out=o29)
    fnp.positive(t5, out=o30)
    fnp.subtract(i14, i10, out=o31)
    _x = fnp.add(i8, i12)
    fnp.subtract(_x, i3, out=o32)
    _x = fnp.negative(t4)
    fnp.positive(_x, out=o33)
    _x = fnp.negative(t7)
    fnp.positive(_x, out=o34)
    fnp.add(i3, i5, out=o35)
    fnp.positive(t8, out=o36)
    fnp.subtract(i17, i15, out=o37)
    fnp.subtract(i0, i4, out=o38)
    fnp.subtract(i11, i9, out=o39)


def _g363hR(I, O):
    (i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15, i16, i17,) = I
    (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15, o16, o17, o18, o19, o20, o21, o22, o23, o24, o25, o26, o27, o28, o29, o30, o31, o32, o33, o34, o35, o36, o37, o38, o39,) = O
    t0 = fnp.add(i12, i5)
    t1 = fnp.add(i1, i17)
    t2 = fnp.add(i0, i8)
    t3 = fnp.subtract(i15, i4)
    t4 = fnp.add(i7, i9)
    t5 = fnp.add(i11, i13)
    t6 = fnp.add(t3, t4)
    t7 = fnp.subtract(t1, t5)
    t8 = fnp.add(t0, t2)
    fnp.positive(t0, out=o0)
    fnp.positive(t1, out=o1)
    _x = fnp.negative(t2)
    fnp.positive(_x, out=o2)
    fnp.subtract(i17, i13, out=o3)
    fnp.positive(t6, out=o4)
    fnp.subtract(i7, i4, out=o5)
    fnp.positive(t7, out=o6)
    fnp.positive(t6, out=o7)
    fnp.add(i4, i7, out=o8)
    fnp.add(i0, i12, out=o9)
    _x = fnp.negative(t5)
    fnp.positive(_x, out=o10)
    _x = fnp.negative(i6)
    _x = fnp.subtract(_x, i10)
    fnp.subtract(_x, i14, out=o11)
    fnp.positive(t4, out=o12)
    _x = fnp.subtract(i10, i2)
    fnp.subtract(_x, i3, out=o13)
    _x = fnp.negative(i2)
    fnp.subtract(_x, i14, out=o14)
    _x = fnp.negative(i10)
    fnp.subtract(_x, i16, out=o15)
    fnp.subtract(i3, i6, out=o16)
    fnp.subtract(i2, i14, out=o17)
    fnp.subtract(i10, i16, out=o18)
    fnp.add(i3, i6, out=o19)
    fnp.subtract(i9, i4, out=o20)
    fnp.positive(t3, out=o21)
    fnp.subtract(i1, i11, out=o22)
    fnp.add(i7, i15, out=o23)
    fnp.add(i11, i17, out=o24)
    fnp.add(i1, i13, out=o25)
    fnp.add(i9, i15, out=o26)
    fnp.subtract(i17, i11, out=o27)
    fnp.subtract(i1, i13, out=o28)
    fnp.subtract(i15, i9, out=o29)
    _x = fnp.add(i2, i6)
    fnp.add(_x, i16, out=o30)
    fnp.add(i0, i5, out=o31)
    _x = fnp.subtract(i16, i3)
    fnp.subtract(_x, i14, out=o32)
    fnp.add(i8, i12, out=o33)
    fnp.add(i5, i8, out=o34)
    fnp.positive(t8, out=o35)
    fnp.subtract(i0, i12, out=o36)
    fnp.subtract(i5, i8, out=o37)
    fnp.positive(t8, out=o38)
    _x = fnp.negative(t7)
    fnp.positive(_x, out=o39)


def _g363hP(I, O):
    (i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15, i16, i17, i18, i19, i20, i21, i22, i23, i24, i25, i26, i27, i28, i29, i30, i31, i32, i33, i34, i35, i36, i37, i38, i39,) = I
    (o0, o1, o2, o3, o4, o5, o6, o7, o8,) = O
    t0 = fnp.subtract(i22, i31)
    t1 = fnp.subtract(i23, i30)
    t2 = fnp.add(i0, i11)
    t3 = fnp.add(i12, i3)
    t4 = fnp.subtract(i10, i32)
    t5 = fnp.add(i21, i33)
    _x = fnp.subtract(t1, i24)
    _x = fnp.subtract(_x, i29)
    _x = fnp.subtract(_x, i35)
    fnp.subtract(_x, t0, out=o0)
    fnp.subtract(i18, i25, out=o1)
    _x = fnp.add(i28, i39)
    _x = fnp.add(_x, t2)
    _x = fnp.add(_x, t3)
    fnp.subtract(_x, i4, out=o2)
    fnp.add(i19, i36, out=o3)
    _x = fnp.add(i6, i8)
    _x = fnp.add(_x, t0)
    _x = fnp.add(_x, t1)
    fnp.subtract(_x, i7, out=o4)
    _x = fnp.add(i37, i38)
    _x = fnp.add(_x, t4)
    _x = fnp.add(_x, t5)
    fnp.subtract(_x, i9, out=o5)
    _x = fnp.add(i5, i14)
    _x = fnp.add(_x, i16)
    _x = fnp.add(_x, t4)
    fnp.subtract(_x, t5, out=o6)
    _x = fnp.add(i15, i26)
    _x = fnp.add(_x, t3)
    _x = fnp.subtract(_x, i27)
    fnp.subtract(_x, t2, out=o7)
    fnp.add(i17, i34, out=o8)


# ---- K950 generated by k950/gen336.py (grouped <3,3,6;40> DPS-accurate root; do not edit by hand)

_K950SC = 0.125   # K950: the global scale of the root (one exact power-of-2 pass on C)

_K950ZL = [10, 13, 21, 32]   # K950: A-side partial-sum slots that are identically zero (zero-filled buffer)

def _g336hL(I, O):
    (i0, i1, i2, i3, i4, i5, i6, i7, i8,) = I
    (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15, o16, o17, o18, o19, o20, o21, o22, o23, o24, o25, o26, o27, o28, o29, o30, o31, o32, o33, o34, o35, o36, o37, o38, o39,) = O
    t0 = fnp.add(i0, i4)
    t1 = fnp.subtract(i0, i4)
    t2 = fnp.add(i2, i7)
    t3 = fnp.subtract(i5, i6)
    t4 = fnp.add(i5, i6)
    t5 = fnp.subtract(i2, i7)
    fnp.positive(t0, out=o0)
    _x = fnp.negative(t1)
    fnp.positive(_x, out=o1)
    _x = fnp.negative(t1)
    fnp.positive(_x, out=o2)
    fnp.positive(t2, out=o3)
    fnp.positive(i0, out=o4)
    fnp.positive(i0, out=o5)
    fnp.positive(i4, out=o6)
    fnp.positive(i8, out=o7)
    fnp.positive(i4, out=o8)
    fnp.positive(i3, out=o9)
    fnp.positive(t3, out=o11)
    fnp.positive(t4, out=o12)
    fnp.positive(i6, out=o14)
    fnp.positive(i6, out=o15)
    fnp.positive(i6, out=o16)
    fnp.positive(i7, out=o17)
    fnp.positive(i1, out=o18)
    fnp.positive(i0, out=o19)
    _x = fnp.negative(t5)
    fnp.positive(_x, out=o20)
    fnp.positive(t2, out=o22)
    fnp.positive(t0, out=o23)
    fnp.positive(i2, out=o24)
    fnp.positive(i1, out=o25)
    fnp.positive(i7, out=o26)
    fnp.positive(i5, out=o27)
    fnp.positive(i2, out=o28)
    fnp.positive(i2, out=o29)
    fnp.positive(t4, out=o30)
    fnp.positive(t5, out=o31)
    fnp.positive(t3, out=o33)
    fnp.positive(i8, out=o34)
    fnp.positive(i7, out=o35)
    fnp.positive(i3, out=o36)
    fnp.positive(i4, out=o37)
    fnp.positive(i5, out=o38)
    fnp.positive(i5, out=o39)


def _g336hR(I, O):
    (i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15, i16, i17,) = I
    (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15, o16, o17, o18, o19, o20, o21, o22, o23, o24, o25, o26, o27, o28, o29, o30, o31, o32, o33, o34, o35, o36, o37, o38, o39,) = O
    t0 = fnp.add(i10, i15)
    t1 = fnp.add(i3, i5)
    t2 = fnp.subtract(i7, i8)
    t3 = fnp.add(i17, i6)
    t4 = fnp.add(i0, i4)
    t5 = fnp.add(i13, i14)
    t6 = fnp.subtract(t1, t2)
    t7 = fnp.subtract(t0, t3)
    t8 = fnp.add(t4, t5)
    fnp.positive(t0, out=o0)
    _x = fnp.add(i2, i9)
    fnp.add(_x, i16, out=o1)
    fnp.subtract(i6, i15, out=o2)
    fnp.subtract(i17, i10, out=o3)
    fnp.positive(t6, out=o4)
    fnp.add(i9, i11, out=o5)
    _x = fnp.negative(t7)
    fnp.positive(_x, out=o6)
    fnp.positive(t6, out=o7)
    fnp.add(i7, i8, out=o8)
    fnp.positive(t4, out=o9)
    fnp.add(i4, i13, out=o10)
    fnp.positive(t3, out=o11)
    _x = fnp.add(i1, i16)
    fnp.subtract(_x, i11, out=o12)
    _x = fnp.subtract(i9, i1)
    fnp.subtract(_x, i12, out=o13)
    _x = fnp.negative(t5)
    fnp.positive(_x, out=o14)
    fnp.add(i6, i10, out=o15)
    fnp.subtract(i1, i2, out=o16)
    fnp.subtract(i14, i13, out=o17)
    fnp.subtract(i9, i11, out=o18)
    _x = fnp.negative(t7)
    fnp.positive(_x, out=o19)
    fnp.subtract(i7, i3, out=o20)
    fnp.subtract(i7, i5, out=o21)
    fnp.add(i3, i8, out=o22)
    fnp.add(i5, i8, out=o23)
    fnp.add(i15, i17, out=o24)
    fnp.positive(t2, out=o25)
    fnp.positive(t1, out=o26)
    fnp.subtract(i17, i15, out=o27)
    fnp.subtract(i6, i10, out=o28)
    fnp.subtract(i5, i3, out=o29)
    _x = fnp.add(i2, i11)
    fnp.add(_x, i12, out=o30)
    fnp.add(i0, i13, out=o31)
    fnp.add(i0, i14, out=o32)
    fnp.add(i4, i14, out=o33)
    fnp.add(i12, i16, out=o34)
    fnp.positive(t8, out=o35)
    fnp.subtract(i0, i4, out=o36)
    fnp.subtract(i16, i12, out=o37)
    fnp.positive(t8, out=o38)
    _x = fnp.negative(i1)
    fnp.subtract(_x, i2, out=o39)


def _g336hP(I, O):
    (i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15, i16, i17, i18, i19, i20, i21, i22, i23, i24, i25, i26, i27, i28, i29, i30, i31, i32, i33, i34, i35, i36, i37, i38, i39,) = I
    (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15, o16, o17,) = O
    t0 = fnp.subtract(i19, i36)
    t1 = fnp.subtract(i34, i7)
    t2 = fnp.subtract(i15, i28)
    t3 = fnp.subtract(i10, t0)
    t4 = fnp.add(i12, t1)
    t5 = fnp.add(i1, t1)
    t6 = fnp.add(i31, t0)
    t7 = fnp.subtract(i0, t2)
    t8 = fnp.add(i2, t2)
    _x = fnp.add(i35, i38)
    _x = fnp.subtract(_x, i13)
    fnp.subtract(_x, t3, out=o0)
    _x = fnp.add(i5, i18)
    _x = fnp.subtract(_x, i33)
    fnp.subtract(_x, t4, out=o1)
    _x = fnp.add(i18, i30)
    _x = fnp.subtract(_x, i5)
    fnp.subtract(_x, t5, out=o2)
    _x = fnp.add(i8, i25)
    _x = fnp.subtract(_x, i20)
    fnp.subtract(_x, i22, out=o3)
    _x = fnp.add(i32, i35)
    _x = fnp.add(_x, t6)
    fnp.subtract(_x, i38, out=o4)
    _x = fnp.add(i3, i21)
    _x = fnp.add(_x, i25)
    fnp.subtract(_x, i8, out=o5)
    _x = fnp.add(i6, i9)
    _x = fnp.add(_x, t7)
    fnp.subtract(_x, i23, out=o6)
    _x = fnp.add(i20, i21)
    _x = fnp.add(_x, i26)
    fnp.subtract(_x, i39, out=o7)
    _x = fnp.add(i3, i22)
    _x = fnp.subtract(_x, i26)
    fnp.subtract(_x, i39, out=o8)
    _x = fnp.add(i16, i33)
    _x = fnp.add(_x, t5)
    fnp.subtract(_x, i29, out=o9)
    _x = fnp.add(i9, i11)
    _x = fnp.add(_x, t8)
    fnp.subtract(_x, i6, out=o10)
    _x = fnp.add(i16, i29)
    _x = fnp.add(_x, i30)
    fnp.subtract(_x, t4, out=o11)
    _x = fnp.add(i4, i22)
    _x = fnp.subtract(_x, i21)
    fnp.subtract(_x, i37, out=o12)
    _x = fnp.add(i23, t8)
    _x = fnp.subtract(_x, i17)
    fnp.subtract(_x, i24, out=o13)
    _x = fnp.add(i17, t7)
    _x = fnp.subtract(_x, i11)
    fnp.subtract(_x, i24, out=o14)
    _x = fnp.add(i13, i14)
    _x = fnp.subtract(_x, i27)
    fnp.subtract(_x, t6, out=o15)
    _x = fnp.add(i4, i20)
    _x = fnp.add(_x, i37)
    fnp.subtract(_x, i3, out=o16)
    _x = fnp.add(i14, i27)
    _x = fnp.add(_x, t3)
    fnp.subtract(_x, i32, out=o17)


_K950S = [0.0, 0, 0]   # K950: predict start (os.times elapsed s), roots taken, extra server calls charged


K955 = int(__import__('os').environ.get('K955', '1'))   # K955 (10-13): call-trimmed rank-40 root programs (exact, same values; 0 = kit/k950_ship.py bit-identical)


def _g336hLf(I, O):   # K955: call-trimmed _g336hL (k955/slp_fuse.py; 5 temporaries into outputs, 4 negations fused)
    (i0, i1, i2, i3, i4, i5, i6, i7, i8,) = I
    (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15, o16, o17, o18, o19, o20, o21, o22, o23, o24, o25, o26, o27, o28, o29, o30, o31, o32, o33, o34, o35, o36, o37, o38, o39,) = O
    fnp.add(i0, i4, out=o0)
    fnp.add(i2, i7, out=o3)
    fnp.subtract(i5, i6, out=o11)
    fnp.add(i5, i6, out=o12)
    fnp.subtract(i2, i7, out=o31)
    fnp.subtract(i4, i0, out=o1)
    fnp.positive(o1, out=o2)
    fnp.positive(i0, out=o4)
    fnp.positive(i0, out=o5)
    fnp.positive(i4, out=o6)
    fnp.positive(i8, out=o7)
    fnp.positive(i4, out=o8)
    fnp.positive(i3, out=o9)
    fnp.positive(i6, out=o14)
    fnp.positive(i6, out=o15)
    fnp.positive(i6, out=o16)
    fnp.positive(i7, out=o17)
    fnp.positive(i1, out=o18)
    fnp.positive(i0, out=o19)
    fnp.negative(o31, out=o20)
    fnp.positive(o3, out=o22)
    fnp.positive(o0, out=o23)
    fnp.positive(i2, out=o24)
    fnp.positive(i1, out=o25)
    fnp.positive(i7, out=o26)
    fnp.positive(i5, out=o27)
    fnp.positive(i2, out=o28)
    fnp.positive(i2, out=o29)
    fnp.positive(o12, out=o30)
    fnp.positive(o11, out=o33)
    fnp.positive(i8, out=o34)
    fnp.positive(i7, out=o35)
    fnp.positive(i3, out=o36)
    fnp.positive(i4, out=o37)
    fnp.positive(i5, out=o38)
    fnp.positive(i5, out=o39)


def _g336hRf(I, O):   # K955: call-trimmed _g336hR (k955/slp_fuse.py; 7 temporaries into outputs, 4 negations fused)
    (i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15, i16, i17,) = I
    (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15, o16, o17, o18, o19, o20, o21, o22, o23, o24, o25, o26, o27, o28, o29, o30, o31, o32, o33, o34, o35, o36, o37, o38, o39,) = O
    fnp.add(i10, i15, out=o0)
    fnp.add(i3, i5, out=o26)
    fnp.subtract(i7, i8, out=o25)
    fnp.add(i17, i6, out=o11)
    fnp.add(i0, i4, out=o9)
    t5 = fnp.add(i13, i14)
    fnp.subtract(o26, o25, out=o4)
    fnp.add(o9, t5, out=o35)
    _x = fnp.add(i2, i9)
    fnp.add(_x, i16, out=o1)
    fnp.subtract(i6, i15, out=o2)
    fnp.subtract(i17, i10, out=o3)
    fnp.add(i9, i11, out=o5)
    fnp.subtract(o11, o0, out=o6)
    fnp.positive(o4, out=o7)
    fnp.add(i7, i8, out=o8)
    fnp.add(i4, i13, out=o10)
    _x = fnp.add(i1, i16)
    fnp.subtract(_x, i11, out=o12)
    _x = fnp.subtract(i9, i1)
    fnp.subtract(_x, i12, out=o13)
    fnp.negative(t5, out=o14)
    fnp.add(i6, i10, out=o15)
    fnp.subtract(i1, i2, out=o16)
    fnp.subtract(i14, i13, out=o17)
    fnp.subtract(i9, i11, out=o18)
    fnp.positive(o6, out=o19)
    fnp.subtract(i7, i3, out=o20)
    fnp.subtract(i7, i5, out=o21)
    fnp.add(i3, i8, out=o22)
    fnp.add(i5, i8, out=o23)
    fnp.add(i15, i17, out=o24)
    fnp.subtract(i17, i15, out=o27)
    fnp.subtract(i6, i10, out=o28)
    fnp.subtract(i5, i3, out=o29)
    _x = fnp.add(i2, i11)
    fnp.add(_x, i12, out=o30)
    fnp.add(i0, i13, out=o31)
    fnp.add(i0, i14, out=o32)
    fnp.add(i4, i14, out=o33)
    fnp.add(i12, i16, out=o34)
    fnp.subtract(i0, i4, out=o36)
    fnp.subtract(i16, i12, out=o37)
    fnp.positive(o35, out=o38)
    _x = fnp.negative(i1)
    fnp.subtract(_x, i2, out=o39)


def _g363hLf(I, O):   # K955: call-trimmed _g363hL (k955/slp_fuse.py; 6 temporaries into outputs, 6 negations fused)
    (i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15, i16, i17,) = I
    (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15, o16, o17, o18, o19, o20, o21, o22, o23, o24, o25, o26, o27, o28, o29, o30, o31, o32, o33, o34, o35, o36, o37, o38, o39,) = O
    t0 = fnp.add(i11, i2)
    fnp.subtract(i15, i4, out=o1)
    fnp.add(i10, i13, out=o2)
    fnp.add(i14, i6, out=o20)
    t4 = fnp.subtract(i1, i9)
    fnp.subtract(i0, i17, out=o30)
    fnp.add(t0, t4, out=o17)
    fnp.subtract(o1, o30, out=o29)
    fnp.negative(t0, out=o0)
    _x = fnp.add(i5, i8)
    fnp.subtract(_x, i16, out=o3)
    fnp.add(i13, i14, out=o4)
    _x = fnp.negative(i0)
    fnp.subtract(_x, i4, out=o5)
    fnp.subtract(i6, i10, out=o6)
    fnp.subtract(i12, i16, out=o7)
    fnp.subtract(i3, i5, out=o8)
    fnp.add(i7, i8, out=o9)
    _x = fnp.add(i7, i16)
    fnp.subtract(_x, i3, out=o10)
    _x = fnp.add(i5, i7)
    fnp.subtract(_x, i12, out=o11)
    fnp.add(i1, i11, out=o12)
    fnp.subtract(i15, i0, out=o13)
    fnp.add(i15, i17, out=o14)
    fnp.subtract(o20, o2, out=o15)
    fnp.add(i9, i11, out=o16)
    fnp.add(i1, i2, out=o18)
    fnp.add(i6, i10, out=o19)
    fnp.subtract(i9, i2, out=o21)
    fnp.subtract(i17, i4, out=o22)
    fnp.subtract(i13, i6, out=o23)
    _x = fnp.negative(i12)
    fnp.subtract(_x, i16, out=o24)
    fnp.subtract(i1, i2, out=o25)
    fnp.subtract(i7, i8, out=o26)
    fnp.subtract(i13, i14, out=o27)
    fnp.positive(o15, out=o28)
    fnp.subtract(i14, i10, out=o31)
    _x = fnp.add(i8, i12)
    fnp.subtract(_x, i3, out=o32)
    fnp.negative(t4, out=o33)
    fnp.negative(o17, out=o34)
    fnp.add(i3, i5, out=o35)
    fnp.positive(o29, out=o36)
    fnp.subtract(i17, i15, out=o37)
    fnp.subtract(i0, i4, out=o38)
    fnp.subtract(i11, i9, out=o39)


def _g363hRf(I, O):   # K955: call-trimmed _g363hR (k955/slp_fuse.py; 7 temporaries into outputs, 3 negations fused)
    (i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15, i16, i17,) = I
    (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15, o16, o17, o18, o19, o20, o21, o22, o23, o24, o25, o26, o27, o28, o29, o30, o31, o32, o33, o34, o35, o36, o37, o38, o39,) = O
    fnp.add(i12, i5, out=o0)
    fnp.add(i1, i17, out=o1)
    t2 = fnp.add(i0, i8)
    fnp.subtract(i15, i4, out=o21)
    fnp.add(i7, i9, out=o12)
    t5 = fnp.add(i11, i13)
    fnp.add(o21, o12, out=o4)
    fnp.subtract(o1, t5, out=o6)
    fnp.add(o0, t2, out=o35)
    fnp.negative(t2, out=o2)
    fnp.subtract(i17, i13, out=o3)
    fnp.subtract(i7, i4, out=o5)
    fnp.positive(o4, out=o7)
    fnp.add(i4, i7, out=o8)
    fnp.add(i0, i12, out=o9)
    fnp.negative(t5, out=o10)
    _x = fnp.negative(i6)
    _x = fnp.subtract(_x, i10)
    fnp.subtract(_x, i14, out=o11)
    _x = fnp.subtract(i10, i2)
    fnp.subtract(_x, i3, out=o13)
    _x = fnp.negative(i2)
    fnp.subtract(_x, i14, out=o14)
    _x = fnp.negative(i10)
    fnp.subtract(_x, i16, out=o15)
    fnp.subtract(i3, i6, out=o16)
    fnp.subtract(i2, i14, out=o17)
    fnp.subtract(i10, i16, out=o18)
    fnp.add(i3, i6, out=o19)
    fnp.subtract(i9, i4, out=o20)
    fnp.subtract(i1, i11, out=o22)
    fnp.add(i7, i15, out=o23)
    fnp.add(i11, i17, out=o24)
    fnp.add(i1, i13, out=o25)
    fnp.add(i9, i15, out=o26)
    fnp.subtract(i17, i11, out=o27)
    fnp.subtract(i1, i13, out=o28)
    fnp.subtract(i15, i9, out=o29)
    _x = fnp.add(i2, i6)
    fnp.add(_x, i16, out=o30)
    fnp.add(i0, i5, out=o31)
    _x = fnp.subtract(i16, i3)
    fnp.subtract(_x, i14, out=o32)
    fnp.add(i8, i12, out=o33)
    fnp.add(i5, i8, out=o34)
    fnp.subtract(i0, i12, out=o36)
    fnp.subtract(i5, i8, out=o37)
    fnp.positive(o35, out=o38)
    fnp.negative(o6, out=o39)



_K1032 = [0]   # K1032: Strassen depth cap in force (0 = none)
K1032D = int(__import__('os').environ.get('K1032D', '0'))   # K1032 DIAGNOSTIC: cap forced on even predicts (0 = off)
K1032DL = int(__import__('os').environ.get('K1032DL', '6'))   # K1032 DIAGNOSTIC: from this layer, with stage 1
_K1032N = [0]   # K1032 DIAGNOSTIC: predicts run by this worker process
K1032C = int(__import__('os').environ.get('K1032C', '4'))   # K1032S (10-18): Strassen depth cap of a wall stage 2 (0 = plain products, the input file exactly)
K1032X = float(__import__('os').environ.get('K1032X', '0.55'))   # K1032S: conservative wall factor of a capped layer (of the speed so far): entry and short-window escalation
K1032E = float(__import__('os').environ.get('K1032E', '113'))   # K1032S: cap only if elapsed + (1 - share) x projected x K1032X < K1032E at the first wall stage-2 trip
K1032E2 = float(__import__('os').environ.get('K1032E2', '116'))   # K1032S: plain once elapsed + (1 - share) x the capped speed > K1032E2
_K1032S = [0, 0.0, 0.0, 0.0]   # K1032S: state (0 none, 1 capped stage 2, 2 escalated to plain, 3 the residual guard forced plain), elapsed, share, projected total at entry
_K1022 = [False, False]   # K1022: stage 1 (no new 48-scheme / roots) and stage 2 (plain products) have tripped in this predict
K1028 = float(__import__('os').environ.get('K1028', '116'))   # K1028: release a WALL-tripped stage 2 once the rest ends under this many seconds (0 = latch, the parent)
K1029 = int(__import__('os').environ.get('K1029', '1'))   # K1029: two consecutive check layers before a wall stage 1 / wall stage 2 / residual emergency trip (0 = immediate, the parent)
_K1029 = [0, 0, 0, 0, 0]   # (K1031: slot 4 = the K987 cut) K1029: consecutive layers over the threshold: wall stage 1, wall stage 2, residual emergency, residual second chance
def _k1029(i, over, li):   # K1029: count consecutive over-threshold checks; trip on the second (or at the last layer)
    _K1029[i] = _K1029[i] + 1 if over else 0
    return over and (not K1029 or _K1029[i] >= 2 or li >= 15)
K1029X = float(__import__('os').environ.get('K1029X', '0.48'))   # K1029X: residual emergency at once above this projection (x1.34 slow; a 30 ms start blip reads 0.468)
K1029R = int(__import__('os').environ.get('K1029R', '1'))   # K1029R: residual stage-2 trips need the recent-window projection too (0 = K1029)
_K1029R = [-1.0]   # K1029R: live residual at the layer-6 check (start of the recent window)
def _k1029late(li, r):   # K1029R: projected final residual from the recent window (current regime); None before layer 8
    if not K1029R:
        return 1e9
    if _K1029R[0] < 0 or li < 8 or _K1024F[li] - _K1024F[6] <= 0.05:
        return None
    return r + (1.0 - _K1024F[li]) * (r - _K1029R[0]) / (_K1024F[li] - _K1024F[6])
K1031 = int(__import__('os').environ.get('K1031', '1'))   # K1031 (10-18): K987 off once the predict projects slow, and with stage 1 (0 = the parent exactly)
K1031P = float(__import__('os').environ.get('K1031P', '110'))   # K1031: projected predict seconds that turn K987 off (0 = only with stage 1)
K1031L = int(__import__('os').environ.get('K1031L', '5'))   # K1031: first layer checked (the K1022 share projection)
K1031N = int(__import__('os').environ.get('K1031N', '1'))   # K1031: consecutive over-threshold checks needed (1 = at once: a false trip costs only ~0.6% FLOPs)
_K1031 = [False]   # K1031: K987 is off for the rest of this predict
K1028W = int(__import__('os').environ.get('K1028W', '1'))   # K1028W: post-release speed over >= 0.12 of the wall share (0 = one layer)
_K1028 = [0, 0, 0.0, 0.0, 0.0, 0.0]   # K1028: state (0 none, 1 wall stage 2, 2 released, 3 latched), trip layer, projected total at the trip, elapsed and share at the release, residual per unit of _K1024F at the trip
K1022P = float(__import__('os').environ.get('K1022P', '114'))
K1022P2 = float(__import__('os').environ.get('K1022P2', '117'))   # K1022 stage 2: projected seconds that switch to plain products (0 = off)   # K1022: projected predict seconds that trip the guard (0 = off, the parent exactly)
K1024R = float(__import__('os').environ.get('K1024R', '0.388'))   # K1024: projected predict RESIDUAL (s) that trips K1022 stage 1 (0 = off)
K1024R2 = float(__import__('os').environ.get('K1024R2', '0.435'))   # K1024: projected residual that trips stage 2 (plain products)
K1024R3 = float(__import__('os').environ.get('K1024R3', '0.392'))   # K1024: stage 1 on and its own projection above this -> stage 2
_K1024Q = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.8399, 0.8285, 0.8152, 0.8125, 0.824, 0.8293, 0.8344, 0.8474, 0.8535, 0.8108]   # K1024: share of the remaining calls stage 1 still makes after layer li (stage-1 trace nt/stress/s1f6_x1025e.log, 10-17)
_K1024S = [0.0]   # K1024: live residual at predict start (the projection is of the residual accrued inside predict)
_K1024F = [0.0007, 0.0118, 0.0477, 0.0993, 0.1522, 0.2107, 0.2691, 0.3385, 0.4105, 0.5025, 0.5798, 0.6746, 0.7508, 0.8229, 0.8952, 0.9689]   # K1024: max(residual share, call share) before layer li (unguarded replica trace nt/stress/cal_x1025e.log, 10-17)


K1024D = int(__import__('os').environ.get('K1024D', '1'))   # K1024D: direct residual fallback (0 = off, the parent)
_K1024D = [0, 0]   # K1024D: perf-counter and dispatch-counter readings at predict start
def _k1024res():
    """K1024: the live residual (flopscope's own client measurement of participant Python outside flopscope calls, the quantity the
    grader caps at 0.400 s), read without a round trip; -1 when unavailable (in-process harness, no open budget context)"""
    try:
        c = flops._budget._active_context
        r = None if c is None else c.residual_wall_time_s
        if r is not None:
            return float(r)
    except Exception:
        pass
    if K1024D and _K1024D[0] > 0:   # K1024D: the client's formula directly: wall minus dispatch since predict start
        try:
            return ((flops._dispatch._now_ns() - _K1024D[0]) - (flops._dispatch.total_dispatch_ns() - _K1024D[1])) / 1e9
        except Exception:
            pass
    return -1.0


_K1022F = [0.0, 0.004, 0.027, 0.063, 0.120, 0.192, 0.256, 0.364, 0.425, 0.489, 0.573, 0.655, 0.747, 0.807, 0.876, 0.969]   # K1022: measured share of predict WALL elapsed before layer li (X1018P billed run, 10-17)


def _k950now():
    """K950: elapsed wall seconds (os.times, no server round trip); -1 if the clock is unavailable (no roots then)"""
    try:
        return float(__import__('os').times()[4])
    except Exception:
        return -1.0


def _k950cur(m, k, n, L):
    """K950: modelled bill of mm2's _msm482ks at L levels (two 444 levels, L - 5 nested and one final KS level)"""
    N = L - 5
    sa = sum(6.75 * 1.75 ** l for l in range(N + 1))
    return (2.0 * m * k * n * 2304 * 7 ** (N + 1) / 8.0 ** L + m * k * (3 + N + _K950OPS[0] / 4 + sa)
            + k * n * (3 + N + _K950OPS[1] / 4 + sa) + m * n * (3 + N + _K950OPS[2] / 4 + 2 * sa))


def _k950cost(f336, m, k, n, kp, np_):
    """K950: modelled bill of _msm40: K / N zero padding copies, psi, the grouped root programs (partial sums plus
    80 block passes of batched butterflies per side), two 444 levels on the 40 products, the final KS level, the
    scale pass and the placement"""
    na, nb, nc = (9, 18, 18) if f336 else (18, 18, 9)
    cl, cr, cp = _K950OPS[3:6] if f336 else _K950OPS[6:9]
    ra, rb, rc = 40.0 / na, 40.0 / nb, 40.0 / nc
    return (2.0 * m * kp * np_ * 40 / 54 * 16128 / 32768
            + (m * k if kp > k else 0) + (k * n if (kp > k or np_ > n) else 0)
            + m * kp * (3 + (cl + 80) / na + ra * _K950OPS[0] / 4 + ra * 6.75)
            + kp * np_ * (3 + (cr + 80) / nb + rb * _K950OPS[1] / 4 + rb * 6.75)
            + m * np_ * (rc * 13.5 + rc * _K950OPS[2] / 4 + (cp + 80) / nc + 4))


def _k950gate(m, k, n, lev):
    """K950: (kernel, kp, np_, f336) when a rank-40 root pays on this mm2 product: M splits into 3 row blocks of
    32-multiples (leaves >= LEAF), K and N pad to the scheme's split x 32, the modelled bill beats the current
    _msm482ks bill by K950MIN, and the wall guard and the call budget allow one more root"""
    mp = m
    if K953Z and m % 96:   # K953: M zero-padded to the next multiple of 96 (at most K953ZP * m extra rows)
        mp = -(-m // 96) * 96
        if mp - m > K953ZP * m:
            return None
    if mp % 96 or (mp // 3) >> 5 < LEAF or m * k * n < K950SZ * 1073741824:
        return None
    cur = _k950cur(m, k, n, lev)
    best = None
    for f336 in ((0, 1) if K950 == 1 else (1,) if K950 == 2 else (0,) if K950 == 3 else ()):
        if f336:
            kp, np_ = -(-k // 96) * 96, -(-n // 192) * 192
            ok = (kp // 3) >> 5 >= LEAF and (np_ // 6) >> 5 >= LEAF
        else:
            kp, np_ = -(-k // 192) * 192, -(-n // 96) * 96
            ok = (kp // 6) >> 5 >= LEAF and (np_ // 3) >> 5 >= LEAF
        if not ok:
            continue
        c = _k950cost(f336, m, k, n, kp, np_) if mp == m else _k953cost(f336, m, k, n, kp, np_, mp)   # K953
        if c < (1.0 - K950MIN) * cur and (best is None or c < best[0]):
            best = (c, f336, kp, np_)
    if K950LOG:
        print(f"K950GATE {m} {k} {n} lev {lev} cur {cur:.4e} best {best} t {_k950now() - _K950S[0]:.2f} roots {_K950S[1]} calls {_K950S[2]}", flush=True)
    if best is None:
        return None
    if K953PC and cur - best[0] < K953PC * _K950X[best[1]]:   # K953: modelled saving per extra server call too small
        return None
    x = _K950X[best[1]]
    if K950CB and _K950S[2] + x > K950CB:
        return None
    if K953CB and _K950S[2] + x > K953CB:   # K953: tighter per-predict cap on the roots' extra server calls
        return None
    if _K1022[0]:   # K1022: no new root once the adaptive wall guard has tripped
        return None
    if K950T > 0:
        t = _k950now()
        if t < 0 or _K950S[0] < 0 or t - _K950S[0] > K950T:
            return None
    _K950S[1] += 1
    _K950S[2] += x
    return (best[2], best[3], best[1]) if mp == m else (best[2], best[3], best[1], mp)   # K953: padded M


def _k950blk(X, R, C, rows, cols, L):
    """K950 (= K927's _k927blk): (R, C, i1, i2, j1, j2, i3, i4, j3, j4, i5, j5, r, c) view of a (R rows x C cols)
    block grid with L = 5 Morton bit levels per block: one reshape plus one free transpose"""
    v = fnp.reshape(X, [R] + [2] * L + [rows >> L] + [C] + [2] * L + [cols >> L])
    i = lambda t: t
    j = lambda t: L + 2 + t
    return fnp.transpose(v, [0, L + 2, i(1), i(2), j(1), j(2), i(3), i(4), j(3), j(4), i(5), j(5), L + 1, 2 * L + 3])


def _k950root(I, shape, prog, zero):
    """K950 (K927's grouped root): input blocks -> the 40 products as (10 groups, 4), after the group partial sums
    (slot 10 c + g) and one batched 4-point butterfly. zero: some partial sums are empty, so their slots start at 0"""
    if K957:   # K957 D7: P as (40, ...) with slot 10 s + g (the order prog writes), O as (10, 16, ...): same values
        O = fnp.empty((shape[1], shape[0]) + shape[2:], dtype=I.dtype)
        P = (fnp.zeros if zero else fnp.empty)((4 * shape[1],) + shape[:1] + shape[3:], dtype=I.dtype)
        prog(fnp.unstack(I, axis=0), fnp.unstack(P, axis=0))
        pv = fnp.split(P, 4, axis=0)
        del P
    else:
        O = fnp.empty(shape, dtype=I.dtype)
        P = (fnp.zeros if zero else fnp.empty)((4,) + shape[:2] + shape[3:], dtype=I.dtype)
        pv = fnp.unstack(P, axis=0)
        pv1 = [fnp.unstack(x, axis=1) for x in pv]
        del P
        prog(fnp.unstack(I, axis=0), [v for x in pv1 for v in x])
        del pv1
    u0, u1, u2, u3 = pv[0] + pv[1], pv[0] - pv[1], pv[2] + pv[3], pv[2] - pv[3]
    o = fnp.unstack(O, axis=2)
    fnp.add(u0, u2, out=o[0]); fnp.add(u1, u3, out=o[1]); fnp.subtract(u0, u2, out=o[2]); fnp.subtract(u1, u3, out=o[3])
    return O


def _msm40(A, B, kp, np_, f336, mp=None):
    """K950: A @ B with one rank-40 Smirnov DPS-accurate root (PLinOpt; f336 = 0: <3,6,3;40>, K927's read root;
    f336 = 1: <3,3,6;40>, its cyclic rotation, for N-heavy products such as the young transport) in grouped form
    (10 groups of 4 products factor with one Sylvester H4 on all three sides), on top of _msm482ks' structure at
    L = 5 (two 4x4x4:48 levels and the final Karstadt-Schwartz level), every level batched over the 40 products.
    psi and the 444 programs act within blocks, so they commute with the root; the 1/8 is one exact pass on C."""
    if K968 and K957:   # K968: grouped program calls, same values
        return _msm40k968(A, B, kp, np_, f336, mp)
    m, k = A.shape
    n = B.shape[1]
    L = 5
    if f336:
        (ra, ca), (rb, cb), (rc, cc) = (3, 3), (3, 6), (3, 6)
        pl, pr, pp, zl = (_g336hLf if K955 else _g336hL), (_g336hRf if K955 else _g336hR), _g336hP, 1
    else:
        (ra, ca), (rb, cb), (rc, cc) = (3, 6), (6, 3), (3, 3)
        pl, pr, pp, zl = (_g363hLf if K955 else _g363hL), (_g363hRf if K955 else _g363hR), _g363hP, 0
    mp = m if mp is None else mp   # K953: M zero-padded to mp rows
    mb, kb, nb = mp // ra, kp // ca, np_ // cb
    m0, k0, n0 = mb >> L, kb >> L, nb >> L
    if kp > k or mp > m:   # K953: the zero rows of a padded M ride in the same copy
        Ap = fnp.zeros((mp, kp), dtype=A.dtype)
        fnp.positive(A, out=Ap[:m, :k] if mp > m else Ap[:, :k])
        A = Ap
    if kp > k or np_ > n:
        Bp = fnp.zeros((kp, np_), dtype=B.dtype)
        fnp.positive(B, out=Bp[:k, :n])
        B = Bp
    Am = _psi4(_k950blk(A, ra, ca, mb, kb, L), 10)
    Bm = _psi4(_k950blk(B, rb, cb, kb, nb, L), 10)
    IA = fnp.reshape(Am, [ra * ca, 16, 16, 4, m0, k0])
    IB = fnp.reshape(Bm, [rb * cb, 16, 16, 4, k0, n0])
    del Am, Bm
    bs = (10, 4)
    nd = 2
    L0A = _k950root(IA, (16,) + bs + (16, 4, m0, k0), pl, zl)
    L0B = _k950root(IB, (16,) + bs + (16, 4, k0, n0), pr, 0)
    del IA, IB
    L1A = fnp.empty((48,) + bs + (16, 4, m0, k0), dtype=A.dtype)
    _g48L(fnp.unstack(L0A, axis=1 if K957 else 0), fnp.unstack(L1A, axis=0))   # K957 D7: L0A is (10, 16, ...)
    L1B = fnp.empty((48,) + bs + (16, 4, k0, n0), dtype=B.dtype)
    _g48R(fnp.unstack(L0B, axis=1 if K957 else 0), fnp.unstack(L1B, axis=0))   # K957 D7
    del L0A, L0B
    big = max(m0 * k0, k0 * n0, m0 * n0) * 48 * 48 * 40 * 4 * 4
    NP = next(p for p in (1, 2, 3, 4, 6, 8, 12, 16, 24, 48) if big // p <= K487CAP)
    h2 = 48 // NP
    BAp = [fnp.empty((h2, 48) + bs + (4, m0, k0), dtype=A.dtype) for _ in range(NP)]
    BBp = [fnp.empty((h2, 48) + bs + (4, k0, n0), dtype=B.dtype) for _ in range(NP)]
    _g48L(fnp.unstack(L1A, axis=1 + nd), [v for P in BAp for v in fnp.unstack(P, axis=0)])
    _g48R(fnp.unstack(L1B, axis=1 + nd), [v for P in BBp for v in fnp.unstack(P, axis=0)])
    del L1A, L1B
    CP = []
    for BA, BB in zip(BAp, BBp):
        a11, a12, a21, a22 = fnp.unstack(BA, axis=2 + nd)
        b11, b12, b21, b22 = fnp.unstack(BB, axis=2 + nd)
        e2, e3, e7 = a12 - a22, a12 + a21, a11 - a12
        f2, f3, f7 = b12 - b11, b22 - b12, b12 + b21
        m1 = fnp.matmul(a12, b12)
        m2 = fnp.matmul(e2, f2)
        m3 = fnp.matmul(e3, f3)
        m4 = fnp.matmul(a21, b21)
        m5 = fnp.matmul(a11, b11)
        m6 = fnp.matmul(a22, b22)
        m7 = fnp.matmul(e7, f7)
        del e2, e3, e7, f2, f3, f7
        BC = fnp.empty((h2, 48) + bs + (4, m0, n0), dtype=A.dtype)
        o11, o12, o21, o22 = fnp.unstack(BC, axis=2 + nd)
        fnp.add(m3, m5, out=o11)
        fnp.subtract(m1, m2, out=o12)
        fnp.add(o12, m3, out=o12)
        fnp.add(o12, m7, out=o12)
        fnp.subtract(m2, m4, out=o21)
        fnp.add(m6, m7, out=o22)
        del m1, m2, m3, m4, m5, m6, m7
        CP.append(BC)
    del BAp, BBp
    L2C = fnp.empty((16, 48) + bs + (4, m0, n0), dtype=A.dtype)
    _g48P([v for P in CP for v in fnp.unstack(P, axis=0)], fnp.unstack(L2C, axis=0))
    del CP
    OUT = fnp.empty((16, 16) + bs + (4, m0, n0), dtype=A.dtype)
    _g48P(fnp.unstack(L2C, axis=1), fnp.unstack(OUT, axis=0))
    del L2C
    CN = fnp.empty((rc * cc, 16, 16, 4, m0, n0), dtype=A.dtype)
    E0, E1, E2, E3 = fnp.unstack(OUT, axis=3)   # r_(g,c) = sum_s H[s,c] E_(g,s): one butterfly for all 10 groups
    v0, v1, v2, v3 = E0 + E1, E0 - E1, E2 + E3, E2 - E3
    del E0, E1, E2, E3, OUT
    RB = fnp.empty((4, 16, 16, 10, 4, m0, n0), dtype=A.dtype)
    rb_ = fnp.unstack(RB, axis=0)
    fnp.add(v0, v2, out=rb_[0]); fnp.add(v1, v3, out=rb_[1]); fnp.subtract(v0, v2, out=rb_[2]); fnp.subtract(v1, v3, out=rb_[3])
    del v0, v1, v2, v3
    pp([v for x in rb_ for v in fnp.unstack(x, axis=2)], fnp.unstack(CN, axis=0))
    fnp.multiply(CN, 0.125, out=CN)
    R = fnp.reshape(CN, [rc, cc] + [2] * 8 + [2, 2, m0, n0])
    O = fnp.empty((mp, np_), dtype=A.dtype)
    _psii2(R, 10, Y=_k950blk(O, rc, cc, mb, nb, L))
    return O[:m, :n] if mp > m else (O[:, :n] if np_ > n else O)   # K953


K953Z = int(__import__('os').environ.get('K953Z', '1'))   # K953 (10-13, kit/k995_k950.py + K957 + K955): the K950 gate may zero-pad M to the next multiple of 96 (0 = K950 exactly)
K953ZP = float(__import__('os').environ.get('K953ZP', '0.0625'))   # K953: largest M padding (fraction of m) K953Z admits
K953RT = int(__import__('os').environ.get('K953RT', '0'))   # K953: young transport rows padded to 96 when a root then pays (1 = fewer rows only, 2 = also more, 3 = more only; 0 = off)
K953RK = int(__import__('os').environ.get('K953RK', '0'))   # K953: (2,1) read kink rows padded to 96 when a root then pays (1 = fewer rows only, 2 = also more, 3 = more only; 0 = off)
K953PC = float(__import__('os').environ.get('K953PC', '0'))   # K953: a root needs at least this modelled flop saving per extra server call (0 = no bar)
K953CB = int(__import__('os').environ.get('K953CB', '1910'))   # K953: per-predict cap on the roots' charged extra server calls, applied on top of K950CB (0 = K950CB only)
K953RN = int(__import__('os').environ.get('K953RN', '0'))   # K953: at most this many row-set changes per predict (0 = no cap)
K953LOG = int(__import__('os').environ.get('K953LOG', '0'))   # K953: research only, print every row decision
_K953N = [0]   # K953: row-set changes taken in this predict


def _k953cost(f336, m, k, n, kp, np_, mp):
    """K953: _k950cost with M zero-padded to mp rows (the root bills the padded rows; one copy of A)"""
    na, nb, nc = (9, 18, 18) if f336 else (18, 18, 9)
    cl, cr, cp = _K950OPS[3:6] if f336 else _K950OPS[6:9]
    ra, rb, rc = 40.0 / na, 40.0 / nb, 40.0 / nc
    return (2.0 * mp * kp * np_ * 40 / 54 * 16128 / 32768
            + (m * k if (kp > k or mp > m) else 0) + (k * n if (kp > k or np_ > n) else 0)
            + mp * kp * (3 + (cl + 80) / na + ra * _K950OPS[0] / 4 + ra * 6.75)
            + kp * np_ * (3 + (cr + 80) / nb + rb * _K950OPS[1] / 4 + rb * 6.75)
            + mp * np_ * (rc * 13.5 + rc * _K950OPS[2] / 4 + (cp + 80) / nc + 4))


def _k953lev(m, k, n, top):
    """K953: the Strassen depth mm2 picks for an m x k x n product (same loop as mm2)"""
    lev = 0
    while (lev < top and m % (2 << lev) == 0 and k % (2 << lev) == 0
           and n % (2 << lev) == 0 and min(m, k, n) >> (lev + 1) >= LEAF):
        lev += 1
    return lev


def _k953rows(raw, p64, n, k, nc, top, mode, what):
    """K953: row count of a thresholded row set: the multiple of 96 at or above raw (capped at n) instead of p64 when
    mode allows it (1: only fewer rows, 2: fewer or more, 3: only more) and a rank-40 root then takes the product: the K950 gate is
    asked dry (guard and call budget included, no counter moves) and the root's modelled bill must also beat the
    64-padded product's current bill by K950MIN. Otherwise p64."""
    p96 = min(n, -(-raw // 96) * 96)
    ok = False
    if p96 != p64 and p96 < n and (mode == 2 or (p96 < p64) == (mode == 1)) and m953ok(p96, k, nc):
        l64, l96 = _k953lev(p64, k, nc, top), _k953lev(p96, k, nc, top)
        if l96 >= 5 and p96 * k * nc >= K487MIN * 1073741824:
            s1, s2 = _K950S[1], _K950S[2]
            g = _k950gate(p96, k, nc, l96)
            _K950S[1], _K950S[2] = s1, s2
            if g is not None:
                c = _k950cost(g[2], p96, k, nc, g[0], g[1])
                c64 = _k950cur(p64, k, nc, l64)
                ok = c < (1.0 - K950MIN) * c64 and (not K953PC or c64 - c >= K953PC * _K950X[g[2]])
    if ok and K953RN and _K953N[0] >= K953RN:   # K953: at most K953RN row-set changes per predict
        ok = False
    if ok:
        _K953N[0] += 1
    if K953LOG:
        print(f"K953ROWS {what} raw {raw} p64 {p64} p96 {p96} k {k} n {nc} -> {p96 if ok else p64}", flush=True)
    return p96 if ok else p64


def m953ok(m, k, n):
    """K953: the shapes a dry gate check can take (rows a multiple of 96, inner and output sides non-empty)"""
    return m % 96 == 0 and k > 0 and n > 0


def _msm_top(A, B, lev, out=None):
    """A @ B by Morton Winograd: level 1 reads the operands through Morton views and the top upward pass writes
    through a Morton view of the row-major output. Extra bill: the three top reshapes (m k + k n + m n)."""
    m, k = A.shape
    n = B.shape[1]
    if lev <= 1:
        return _bsm2(A[None], B[None], lev)[0]
    if S48 and lev >= 3 and m * k * n >= S48MIN * 1073741824 and not _K1022[0]:   # K481 (K1022: not once the wall guard has tripped)
        return _msm48n(A, B, lev, out)
    if K480 and (lev >= K480MIN or (lev >= 3 and (1.75 ** (lev - 1) - 1) * (m * k + k * n)
                                    > 2 * m * k + 3 * k * n + 2 * m * n)):   # K482: L = 3, 4 only where it pays
        return _msmN4(A, B, lev, out)
    O = fnp.empty((m, n), dtype=A.dtype)
    (_msmN3 if MUNSTACK else _msmN)(_mperm(A, m, k, lev), _mperm(B, k, n, lev), 0, lev, out=_mperm(O, m, n, lev))
    return O


# ---------------------------------------------------------------- Wick table
def _wick(m, s, a, phi, Phi, aa=None):
    """E[d^k relu(Z)^p] for the (k, p) the step uses, Z ~ N(m, s^2), a = m/s.
    Closed forms of mlp_kprop.wick.relu_wick_coef (polynomials generated from it)."""
    if K797:   # K797: the same closed forms with shared powers (fewer ops)
        a2 = a * a if aa is None else aa   # K813: a*a from the caller
        _am1, _am3, _ap1, _ap2, _ap3, _ap5, _ap6, _am6 = fnp.unstack(a2 + _k929c('c8', lambda: fnp.asarray([[-1.0], [-3.0], [1.0], [2.0], [3.0], [5.0], [6.0], [-6.0]], dtype=f32)))   # K929
        _K929L['am1'] = ((a,), _am1); _K929L['am6'] = ((a,), _am6)   # K929: a2 - 1 and a2 - 6 for _k859x and the K522 term
        inv = fnp.divide(_c(1.0), s)
        inv2 = inv * inv
        pinv = phi * inv
        aphi = a * phi
        _K929L['aphi'] = ((a, phi), aphi)   # K929
        aPhi = a * Phi
        s2 = s * s
        sp = s * (phi + aPhi)
        w = _W820() if K820 else {}
        if K820:
            w['sp'] = sp
        if K940 or K940G or K940X or K943G2 or K943G3:   # K940, K943: 1/v for the dress (inv2 is formed above: no new op)
            w['iv'] = inv2
        w[(0, 1)] = s * phi + m * Phi
        w[(1, 1)] = Phi
        w[(2, 1)] = pinv
        w[(3, 1)] = -(aphi * inv2)
        w[(4, 1)] = _am1 * pinv * inv2
        w[(5, 1)] = -(_am3 * aphi) * (inv2 * inv2)
        w[(0, 2)] = s2 * (aphi + _ap1 * Phi)
        w[(1, 2)] = sp * _c(2.0)
        if not K820:   # K820: (k, 2) = 2 (k - 1, 1) for k = 2..5, formed only on demand (_W820)
            w[(2, 2)] = Phi * _c(2.0)
            w[(3, 2)] = w[(2, 1)] * _c(2.0)
            w[(4, 2)] = w[(3, 1)] * _c(2.0)
            w[(5, 2)] = w[(4, 1)] * _c(2.0)
        w[(0, 3)] = s2 * s * (_ap2 * phi + _ap3 * aPhi)
        w[(3, 3)] = Phi * _c(6.0)
        w[(4, 3)] = w[(2, 1)] * _c(6.0)
        w[(0, 4)] = s2 * s2 * (_ap5 * aphi + (_ap6 * a2 + _c(3.0)) * Phi)
        w[(3, 4)] = sp * _c(24.0)
        w[(4, 4)] = Phi * _c(24.0)
        return w
    a2 = a * a
    inv = fnp.divide(_c(1.0), s)
    w = {}
    w[(0, 1)] = s * phi + m * Phi
    w[(1, 1)] = Phi
    w[(2, 1)] = phi * inv
    w[(3, 1)] = -(a * phi) * inv * inv
    w[(4, 1)] = (a2 - _c(1.0)) * phi * inv * inv * inv
    w[(5, 1)] = -((a2 - _c(3.0)) * a) * phi * inv * inv * inv * inv
    s2 = s * s
    w[(0, 2)] = s2 * (a * phi + (a2 + _c(1.0)) * Phi)
    w[(1, 2)] = s * (phi + a * Phi) * _c(2.0)
    w[(2, 2)] = Phi * _c(2.0)
    w[(3, 2)] = w[(2, 1)] * _c(2.0)
    w[(4, 2)] = w[(3, 1)] * _c(2.0)
    w[(5, 2)] = w[(4, 1)] * _c(2.0)
    w[(0, 3)] = s2 * s * ((a2 + _c(2.0)) * phi + (a2 + _c(3.0)) * a * Phi)
    w[(3, 3)] = Phi * _c(6.0)
    w[(4, 3)] = w[(2, 1)] * _c(6.0)
    w[(0, 4)] = s2 * s2 * ((a2 + _c(5.0)) * a * phi + ((a2 + _c(6.0)) * a2 + _c(3.0)) * Phi)
    w[(3, 4)] = s * (phi + a * Phi) * _c(24.0)
    w[(4, 4)] = Phi * _c(24.0)
    return w


def _omega(n, k, off=0.0):
    """Deterministic probe, O(nk) once."""
    i = fnp.arange(n, dtype=f32)[:, None]
    j = fnp.arange(1, k + 1, dtype=f32)[None, :]
    return fnp.cos(i * j * _c(0.6180339887) + j + _c(off))


def _proj(n):
    """P_{>=1} on degree 4 is P1 L + P2 L^2: the organisers' proj_coef sums, built in
    float32 as mlp_kprop.harmonic.proj_coef does (exact: 1/(2n+8), -1/(8(n+2)(n+4)))."""
    def coef(d, r, j):
        c = d - r + n / 2 - 1
        return ((-1) ** r * (c - r) / 4 ** j / math.factorial(r) / math.factorial(j - r)
                / c / math.prod([1 - c + m for m in range(j)]))
    return _c(coef(4, 1, 1)), _c(coef(4, 1, 2)) + _c(coef(4, 2, 2))


def _lam(n, li):
    """regen lambda of layer li at width n: the width-1024 table scaled as 1024/n;
    widths under 64 fall back to lam = 0 (diagonal core only)"""
    if n < 64:
        return 0.0
    return (0.82 * (1.0 + 0.0 * (li - 7.5) / 7.5)
            * (LAMN / n) * LAM[min(li, len(LAM) - 1)])


SMET = 0   # h-space kappa4 metric diag(var_h): core diag from the STANDARDIZED kappa4, z metric sum_a var_a W_ai^2
SMETFLOOR = 0.01
LAMDUMP = ''
LAMADAPT = 1
ADAPTB = 1.0
LAMREF = tuple(float(x) for x in '0.00654585,0.00820435,0.00851704,0.00843251,0.00821493,0.00786291,0.00751155,0.00708816,0.00679247,0.0064501,0.00618099,0.00608227,0.00599042,0.00587739,0.00560064'.split(",") if x)
_RL = []
BETAADAPT = 0.0
_BF = [1.0]
LAMV = 0.0     # K430
FEEDV = 0.0   # K430
FEEDR = 0.0   # K432
PROJAGE = 0   # K433
YEARLY = 0   # K436
YSWITCH = 0   # K436
LATER = 0   # K434: old-tier rank in the last NOAGE layers (0 = unchanged)
PROJKEEP = 0   # K433: extra young blocks kept before projection aging
SYMMM = 0       # symmetric sandwich products by upper block triangle
SYMLEAF = 128
DFSTOP = 0   # K462: top Winograd level depth-first for products wider than CHUNK
AREUSE = 0   # K458: column chunks share one A-side Winograd build
ARENA = 0   # K456: Strassen stack buffers from one LIFO arena (bit-identical)
INPLACEL = 0   # K453: leaf-level Winograd temporaries in stacked buffers (bit-identical)
LEVREAD = 6   # K452b: Strassen depth cap of the young read (0 = LEV)
INPLACEU = 1   # K452: Winograd u-temporaries written into the output quadrants (bit-identical)
KINKT = 0.0   # K444: zero s21 rows with phi(a)/phi(0) < KINKT (0 = off)
K560 = 1   # K560: the (2,1) read's output columns and the X_h W inner dimension skip the always-off inputs of K557 (0 = off)
K978 = float(__import__('os').environ.get('K978', '1.8'))   # K978 (10-14): the (2,1) read's input columns a > -K978 (tighter than TOFF; 0 = off, bit-identical)
K979 = float(__import__('os').environ.get('K979', '0'))   # K979 (10-14): (2,1) read rows with a >= K979 join the far rows (positive-side cut, mk1981 READ_POS_CUT; 0 = off, bit-identical)
K980 = float(__import__('os').environ.get('K980', '1.9'))   # K980 (10-14): young-leg transport inputs a > -K980 (tighter than TOFF; C/U/MM keep TOFF; 0 = off, bit-identical)
K988U = int(__import__('os').environ.get('K988U', '1'))   # K988U (10-14): K978/K980 cuts also when the padded TOFF set is the whole layer (0 = off, bit-identical)
K982 = float(__import__('os').environ.get('K982', '2.3'))   # K982 (10-14): KINKR for the read rows at layers >= K982L (0 = off)
K982L = int(__import__('os').environ.get('K982L', '12'))
K983 = int(__import__('os').environ.get('K983', '0'))   # K983 (10-14): read kink-row floor at layers >= K982L (0 = off)
K978D = float(__import__('os').environ.get('K978D', '0'))   # K984 (10-14): K978 at layers >= K984L (0 = K978)
K980D = float(__import__('os').environ.get('K980D', '0'))   # K984: K980 at layers >= K984L (0 = K980)
K984L = int(__import__('os').environ.get('K984L', '10'))
K588 = 1   # K588
RON589 = 2.5   # K589: 0 = off
K594TRIM = int(__import__('os').environ.get('K594TRIM', '1'))
K594EARLY = int(__import__('os').environ.get('K594EARLY', '1'))   # K594b: full-width blocks drop dead hubs after one layer (0 = off)   # K594: trim the newest block's padding hubs after one layer (0 = off)
K594T2 = float(__import__('os').environ.get('K594T2', '0'))   # 10-09: after one layer the newest block keeps hubs with birth a > -K594T2 (0 = off)


def _actset2(a, T, n, ron):
    """K786: _actset with the alive hubs ordered [a < ron (read), a >= ron (always-on at birth)], then the dead padding"""
    on = (a > _c(-T)).astype(f32)
    non = int(float(fnp.sum(on)))
    k = min(n, -(-non // 64) * 64)
    if k >= n:
        return None, None
    rd = on * (a < _c(ron)).astype(f32)
    ai = fnp.concatenate([fnp.nonzero(rd > _c(0.5))[0], (lambda _o: _o[fnp.argsort(a[_o])])(fnp.nonzero((on - rd) > _c(0.5))[0])])
    rest = fnp.nonzero(on < _c(0.5))[0]; rest = rest[fnp.argsort(-a[rest])]
    pd = k - non
    idx = fnp.concatenate([ai, rest[:pd]]) if pd else ai
    return idx, fnp.minimum(fnp.argsort(fnp.concatenate([idx, rest[pd:]])), k)


def _keep64(mask, key=None):
    """K589: indices where mask holds, padded with the first others to a multiple of 64 (at most len(mask))"""
    kept = fnp.nonzero(mask)[0]
    k = int(kept.shape[0]); m = int(mask.shape[0]); kp = min(m, -(-k // 64) * 64)
    if kp > k:
        _rs = fnp.nonzero(fnp.logical_not(mask))[0]; _rs = _rs[fnp.argsort(key[_rs])] if key is not None else _rs; kept = fnp.concatenate([kept, _rs[:kp - k]])
    return kept


TDEAD = 2.4   # K570: young blocks keep only hubs alive at birth (a > -TDEAD, padded to 64 like K557; must equal TOFF); 0 = off
TOUT = 2.9   # K558: the young legs' transport forms only output rows with a > -TOUT (inner layers) or |a| < TOUT (last layer); 0 = off
K703U = 1   # K703: newest block's hubs mapped onto the read's input rows (TDEAD may be < TOFF)
TOFF = 2.8   # K557: transport inputs of always-off neurons (previous layer a < -TOFF; every leg row there is scaled by w1 = Phi(a)) are left out of the inner dimension (0 = off)
KINKR = 2.4   # K555: the (2,1) read forms only rows with |a| < KINKR (padded to 64); far rows reach the kurtosis core as rank-one aggregates (0 = off)
FARPRUNE = 0.0   # K446: zero NEWBORN components with phi(a)/phi(0) < FARPRUNE (0 = off)
FARRES = 0   # K446b: 1 = far components keep their residual row
RESFAR = 0.0   # K448: zero far rows of ds21 (phi(a)/phi(0) < RESFAR) before the residual fit (0 = off)
W2FLOOR = 0.0   # K447: fold the extra legs only where w2 > W2FLOOR * max(w2) (0 = off)
FARFEED = 1   # K446: 1 = far components keep their FEED row, 0 = drop it too (consistently in M2)


def _symmm(At, Y):
    """At @ Y for a product KNOWN to be symmetric (At = W', Y = S W with S symmetric): only the upper block
    triangle is multiplied, recursively, the off-diagonal block through mm (Strassen); exactly symmetric.
    K411: 0.73 units at n = 1024, leaf 128, against 1.10 for mm and 1.00 for the symmetric einsum."""
    m = At.shape[0]
    if m <= SYMLEAF or m % 2:
        L = mm(At, Y)
        return (L + L.T) * _c(0.5)
    h = m // 2
    X11 = _symmm(At[:h], Y[:, :h])
    X22 = _symmm(At[h:], Y[:, h:])
    X12 = mm(At[:h], Y[:, h:])
    return fnp.concatenate([fnp.concatenate([X11, X12], axis=1),
                            fnp.concatenate([X12.T, X22], axis=1)], axis=0)


SYMB = 1            # K472: symmetric products as ONE batched Morton Strassen call
K999E = int(__import__('os').environ.get('K999E', '1'))   # K999E (10-15): C/U/MM's C block on the TOFF input columns too
K999D = int(__import__('os').environ.get('K999D', '1'))   # K999D (10-15): Cz only on the rows the next layer uses
K999DT = float(__import__('os').environ.get('K999DT', '2.9'))
K999C = int(__import__('os').environ.get('K999C', '1'))   # K999C (10-15): Cz's second product over the TOFF input set too
SYMBQ = 4          # blocks per side (upper triangle: q(q+1)/2 products)
SYMBLEV = 4      # Strassen depth of the batched call


K802 = int(__import__('os').environ.get('K802', '1'))   # K802: _symb's batched product on the in-place nested scheme (_msmB4) + d2 row vectors broadcast without views (0 = K801 exactly)


def _msmB6(A, B, L, out=None):
    """K806: _msmB4 with the leaf level in place and one batched matmul (see _msmN6). Bit-identical to _msmB4."""
    P, m, k = (int(s) for s in A.shape)
    n = int(B.shape[2])
    m0, k0, n0 = m >> L, k >> L, n >> L
    q4 = (slice(None),) + (slice(0, 4),) * L
    BA = fnp.empty((P,) + (7,) * L + (m0, k0), dtype=A.dtype)
    fnp.positive(_mperm3(A, m, k, L), out=fnp.reshape(BA[q4], [P] + [2, 2] * L + [m0, k0]))
    BB = fnp.empty((P,) + (7,) * L + (k0, n0), dtype=B.dtype)
    G = _mperm3(B, k, n, L)[(slice(None),) + _k480_bidx(L + 1)]
    fnp.positive(fnp.reshape(G, [P] + [4] * L + [k0, n0]), out=BB[q4])
    for l in range(L):
        sel = (slice(None),) * (l + 2) + (slice(0, 4),) * (L - 1 - l)
        a = fnp.unstack(_sv(BA, sel), axis=l + 1)
        fnp.add(a[2], a[3], out=a[4])
        fnp.subtract(a[4], a[0], out=a[5])
        fnp.subtract(a[0], a[2], out=a[6])
        fnp.subtract(a[1], a[5], out=a[2])
    for l in range(L):
        sel = (slice(None),) * (l + 2) + (slice(0, 4),) * (L - 1 - l)
        b = fnp.unstack(_sv(BB, sel), axis=l + 1)
        fnp.subtract(b[3], b[0], out=b[4])
        fnp.subtract(b[2], b[4], out=b[5])
        fnp.subtract(b[2], b[3], out=b[6])
        fnp.subtract(b[5], b[1], out=b[3])
    M = fnp.matmul(BA, BB)
    for l in range(L - 1, -1, -1):
        sel = (slice(None),) * (l + 2) + (slice(0, 4),) * (L - 1 - l)
        c = fnp.unstack(_sv(M, sel), axis=l + 1)
        fnp.add(c[0], c[5], out=c[5])
        fnp.add(c[5], c[6], out=c[6])
        fnp.add(c[5], c[4], out=c[5])
        fnp.add(c[0], c[1], out=c[0])
        fnp.add(c[5], c[2], out=c[1])
        fnp.subtract(c[6], c[3], out=c[2])
        fnp.add(c[6], c[4], out=c[3])
    O = fnp.empty((P, m, n), dtype=A.dtype) if out is None else out
    fnp.positive(fnp.reshape(M[q4], [P] + [2, 2] * L + [m0, n0]), out=_mperm3(O, m, n, L))
    return O


def _msmB4(A, B, L, out=None):
    """K802: _msmN4 for stacks (P, m, k) @ (P, k, n): the batch axis rides in front of every slot buffer. Same Winograd
    arithmetic as _msmN3/_msmN4 (slots 4..6 computed in place, B quadrants in K480 order), no per-level operand copies."""
    P, m, k = (int(s) for s in A.shape)
    n = int(B.shape[2])
    if K806 and P * 7 ** L * max(m * k, k * n, m * n) * 4 <= K806CAP << (2 * L):
        return _msmB6(A, B, L, out)
    N = L - 1
    m0, k0, n0 = m >> L, k >> L, n >> L
    q4 = (slice(None),) + (slice(0, 4),) * N
    BA = fnp.empty((P,) + (7,) * N + _FQ + (m0, k0), dtype=A.dtype)
    fnp.positive(_mperm3(A, m, k, L), out=fnp.reshape(BA[q4], [P] + [2, 2] * N + [2, 2, m0, k0]))
    BB = fnp.empty((P,) + (7,) * N + _FQ + (k0, n0), dtype=B.dtype)
    G = _mperm3(B, k, n, L)[(slice(None),) + _k480_bidx(L)]
    fnp.positive(fnp.reshape(G, [P] + [4] * N + list(_FQ) + [k0, n0]), out=BB[q4])
    for l in range(N):
        sel = (slice(None),) * (l + 2) + (slice(0, 4),) * (N - 1 - l)
        a = fnp.unstack(_sv(BA, sel), axis=l + 1)
        fnp.add(a[2], a[3], out=a[4])
        fnp.subtract(a[4], a[0], out=a[5])
        fnp.subtract(a[0], a[2], out=a[6])
        fnp.subtract(a[1], a[5], out=a[2])
    for l in range(N):
        sel = (slice(None),) * (l + 2) + (slice(0, 4),) * (N - 1 - l)
        b = fnp.unstack(_sv(BB, sel), axis=l + 1)
        fnp.subtract(b[3], b[0], out=b[4])
        fnp.subtract(b[2], b[4], out=b[5])
        fnp.subtract(b[2], b[3], out=b[6])
        fnp.subtract(b[5], b[1], out=b[3])
    a11, a12, a21, a22 = _q4f(BA, N + 1)
    s1 = a21 + a22
    s2 = s1 - a11
    s3 = a11 - a21
    s4 = a12 - s2
    b11, b12, b21, b22 = _q4f(BB, N + 1)
    t1 = b12 - b11
    t2 = b22 - t1
    t3 = b22 - b12
    t4 = t2 - b21
    m1 = fnp.matmul(a11, b11)
    m2 = fnp.matmul(a12, b21)
    m3 = fnp.matmul(s4, b22)
    m4 = fnp.matmul(a22, t4)
    m5 = fnp.matmul(s1, t1)
    m6 = fnp.matmul(s2, t2)
    m7 = fnp.matmul(s3, t3)
    BC = fnp.empty((P,) + (7,) * N + _FQ + (m0, n0), dtype=A.dtype)
    o11, o12, o21, o22 = _q4f(BC, N + 1)
    fnp.add(m1, m6, out=o22)
    fnp.add(o22, m7, out=o21)
    fnp.add(o22, m5, out=o12)
    fnp.add(o21, m5, out=o22)
    fnp.subtract(o21, m4, out=o21)
    fnp.add(o12, m3, out=o12)
    fnp.add(m1, m2, out=o11)
    for l in range(N - 1, -1, -1):
        sel = (slice(None),) * (l + 2) + (slice(0, 4),) * (N - 1 - l)
        c = fnp.unstack(_sv(BC, sel), axis=l + 1)
        fnp.add(c[0], c[5], out=c[5])
        fnp.add(c[5], c[6], out=c[6])
        fnp.add(c[5], c[4], out=c[5])
        fnp.add(c[0], c[1], out=c[0])
        fnp.add(c[5], c[2], out=c[1])
        fnp.subtract(c[6], c[3], out=c[2])
        fnp.add(c[6], c[4], out=c[3])
    O = fnp.empty((P, m, n), dtype=A.dtype) if out is None else out
    fnp.positive(fnp.reshape(BC[q4], [P] + [2, 2] * N + [2, 2, m0, n0]), out=_mperm3(O, m, n, L))
    return O


K813 = int(__import__('os').environ.get('K813', '1'))   # K813: bit-identical round-trip cleanups (shared masks, mirrored terms, reused powers, cached H views) (0 = K811 exactly)
_K813T = {}
K810 = int(__import__('os').environ.get('K810', '1'))   # K810: aging operands padded to a multiple of 32; absorb_ls Gram in the same product (0 = K808 exactly)
K808 = int(__import__('os').environ.get('K808', '1'))   # K808: newest block's B-leg read merged into the (2,1) read; kcc sees the merged read (0 = K807 exactly)
K807 = int(__import__('os').environ.get('K807', '1'))   # K807: _symb operands by one repeat + one concatenate, output blocks by two scatters (0 = K806 exactly)
_K807IX = {}


def _symb7(At, Y, q, b, k, L, pairs):
    """K807: the same q(q+1)/2 block products as _symb, operands stacked in two ops (repeat bills 1 flop per element, like
    the copies it replaces), the result placed by two put_along_axis scatters into a block-major buffer (row q*q is a dump
    row) and turned row-major by one copy. Same products, same symmetrization: bit-identical."""
    m = q * b
    P = len(pairs)
    As = fnp.repeat(fnp.reshape(At, (q, b, k)), [q - i for i in range(q)], axis=0)
    Y3 = fnp.transpose(fnp.reshape(Y, (k, q, b)), (1, 0, 2))
    Ys = fnp.concatenate([Y3] + [Y3[i:] for i in range(1, q)], axis=0)
    Os = _msmB4(As, Ys, L)
    ix = _K807IX.get(q)
    if ix is None:   # index arrays made once per predict (the cache is cleared with _PV)
        ix = _K807IX[q] = (fnp.array([[[q * i + j]] for (i, j) in pairs]), fnp.array([[[q * j + i if i != j else q * q]] for (i, j) in pairs]))
    up, lo = ix
    Rb = fnp.empty((q * q + 1, b, b), dtype=At.dtype)
    fnp.put_along_axis(Rb, up, Os, axis=0)
    fnp.put_along_axis(Rb, lo, fnp.transpose(Os, (0, 2, 1)), axis=0)
    D = Rb[0:q * q:q + 1]
    fnp.add(D, fnp.transpose(D, (0, 2, 1)), out=D)
    fnp.multiply(D, _c(0.5), out=D)
    R = fnp.empty((m, m), dtype=At.dtype)
    fnp.positive(fnp.transpose(fnp.reshape(Rb[:q * q], (q, q, b, b)), (0, 2, 1, 3)), out=fnp.reshape(R, (q, b, q, b)))
    return R


def _k999d(Wt, CW, an, apos, ton, n, vc=None):   # K999D (10-15): Cz on the rows with a > -K999DT only (padded to 64), the rest zero but the diagonal
    o = (an > _c(-K999DT)).astype(f32)
    no = int(float(fnp.sum(o)))
    t = min(n, -(-no // 64) * 64)
    if t >= n:
        return None
    oi = fnp.nonzero(o > _c(0.5))[0]
    of = fnp.nonzero(o < _c(0.5))[0]; of = of[fnp.argsort(-an[of])]
    r = fnp.concatenate([oi, of[:t - no]]) if t > no else oi
    p = fnp.minimum(fnp.argsort(fnp.concatenate([r, of[t - no:]])), t)
    At = _gatr(_gatc(Wt, apos, ton) if apos is not None else Wt, p, t)
    Y = _gatc(_gatr(CW, apos, ton) if apos is not None else CW, p, t)
    B = _symb(At, Y)
    Z = fnp.zeros((n, n), dtype=f32)
    fnp.put_along_axis(Z, _pv(r, 1), _scatr(B, r, n), axis=1)
    drop = (p >= t).astype(f32)   # 1 on the rows left out (p = t there)
    return Z + fnp.diag((fnp.sum(CW * fnp.transpose(Wt), axis=0) if vc is None else vc) * drop)


def _symb(At, Y):
    """At @ Y for a product KNOWN to be symmetric: the q(q+1)/2 upper-triangle blocks in one batched Morton Winograd
    call, the lower triangle by transposition, diagonal blocks symmetrized. Falls back to mm when shapes do not tile."""
    m, k = At.shape
    q = SYMBQ
    b = m // q
    L = SYMBLEV
    if m % q or b % (1 << L) or k % (1 << L) or Y.shape[1] != m:
        return mm(At, Y)
    pairs = [(i, j) for i in range(q) for j in range(i, q)]
    P = len(pairs)
    if K807:
        return _symb7(At, Y, q, b, k, L, pairs)
    arow = fnp.unstack(fnp.reshape(At, (q, b, k)), axis=0)
    ycol = fnp.unstack(fnp.reshape(Y, (k, q, b)), axis=1)
    As = fnp.empty((P, b, k), dtype=At.dtype)
    Ys = fnp.empty((P, k, b), dtype=Y.dtype)
    asl = fnp.unstack(As, axis=0)
    ysl = fnp.unstack(Ys, axis=0)
    for t, (i, j) in enumerate(pairs):
        fnp.positive(arow[i], out=asl[t])
        fnp.positive(ycol[j], out=ysl[t])
    Os = fnp.empty((P, b, b), dtype=At.dtype)
    if K802:
        _msmB4(As, Ys, L, out=Os)
    else:
        _msmN3(_mperm3(As, b, k, L), _mperm3(Ys, k, b, L), 1, L, out=_mperm3(Os, b, b, L))
    osl = fnp.unstack(Os, axis=0)
    R = fnp.empty((m, m), dtype=At.dtype)
    rrow = fnp.unstack(fnp.reshape(R, (q, b, q, b)), axis=0)
    rb = [fnp.unstack(r, axis=1) for r in rrow]
    for t, (i, j) in enumerate(pairs):
        if i == j:
            fnp.add(osl[t], osl[t].T, out=rb[i][i])
            fnp.multiply(rb[i][i], _c(0.5), out=rb[i][i])
        else:
            fnp.positive(osl[t], out=rb[i][j])
            fnp.positive(osl[t].T, out=rb[j][i])
    return R



def _symbm(At, Yl):
    """K488: _symb for several right operands in ONE batched Morton call (list in, list out).
    At @ Y for a product KNOWN to be symmetric: the q(q+1)/2 upper-triangle blocks in one batched Morton Winograd
    call, the lower triangle by transposition, diagonal blocks symmetrized. Falls back to mm when shapes do not tile."""
    m, k = At.shape
    q = SYMBQ
    b = m // q
    L = SYMBLEV
    if m % q or b % (1 << L) or k % (1 << L) or any(Y.shape[1] != m for Y in Yl):
        return [_symb(At, Y) for Y in Yl]
    pairs = [(i, j) for i in range(q) for j in range(i, q)]
    P0 = len(pairs)
    nY = len(Yl)
    P = P0 * nY
    arow = fnp.unstack(fnp.reshape(At, (q, b, k)), axis=0)
    ycols = [fnp.unstack(fnp.reshape(Y, (k, q, b)), axis=1) for Y in Yl]
    As = fnp.empty((P, b, k), dtype=At.dtype)
    Ys = fnp.empty((P, k, b), dtype=Yl[0].dtype)
    asl = fnp.unstack(As, axis=0)
    ysl = fnp.unstack(Ys, axis=0)
    for y in range(nY):
        for t, (i, j) in enumerate(pairs):
            fnp.positive(arow[i], out=asl[y * P0 + t])
            fnp.positive(ycols[y][j], out=ysl[y * P0 + t])
    Os = fnp.empty((P, b, b), dtype=At.dtype)
    if K802:
        _msmB4(As, Ys, L, out=Os)
    else:
        _msmN3(_mperm3(As, b, k, L), _mperm3(Ys, k, b, L), 1, L, out=_mperm3(Os, b, b, L))
    osl = fnp.unstack(Os, axis=0)
    out = []
    for y in range(nY):
        R = fnp.empty((m, m), dtype=At.dtype)
        rrow = fnp.unstack(fnp.reshape(R, (q, b, q, b)), axis=0)
        rb = [fnp.unstack(r, axis=1) for r in rrow]
        for t, (i, j) in enumerate(pairs):
            o = osl[y * P0 + t]
            if i == j:
                fnp.add(o, o.T, out=rb[i][i])
                fnp.multiply(rb[i][i], _c(0.5), out=rb[i][i])
            else:
                fnp.positive(o, out=rb[i][j])
                fnp.positive(o.T, out=rb[j][i])
        out.append(R)
    return out

def _mperm3(X, rows, cols, L):
    """_mperm for a stack (bt, rows, cols): Morton view (bt, i1, j1, ..., iL, jL, r, c)"""
    bt = X.shape[0]
    v = fnp.reshape(X, [bt] + [2] * L + [rows >> L] + [2] * L + [cols >> L])
    perm = [0]
    for t in range(L):
        perm += [1 + t, L + 2 + t]
    return fnp.transpose(v, perm + [L + 1, 2 * L + 2])


def _wdw(W, e):
    """W' diag(e) W by the symmetric einsum (bills n^3). e is prescaled by an exact
    power of two so the float32 result stays small enough for flopscope's symmetry
    check; if the check still refuses, a plain product is used."""
    em = float(fnp.max(fnp.abs(e)))
    if not (em > 0.0) or not math.isfinite(em):
        return mm(W.T, e[:, None] * W)
    sc = 2.0 ** min(100, max(-100, math.floor(math.log2(0.01 / em))))
    try:
        return fnp.einsum("ai,a,aj->ij", W, e * _c(sc), W) * _c(1.0 / sc)
    except Exception:
        return mm(W.T, e[:, None] * W)


LRPOW = 1   # K772: power iterations in _lowrank (pick A: 2)
LRP = 4   # K773: probe oversampling in _lowrank (pick A: 8)


def _lowrank(Y, k):
    """rank-k factors P (n, k), Rt (k, n) with Y ~ P @ Rt: cos probe of width
    min(k + 8, n), two QR-stabilised power iterations, eigh of the small Gram."""
    n = Y.shape[0]
    p = min(k + LRP, n)   # K773: oversampling knob
    Z = Y @ _k929c(('om', n, p), lambda: _omega(n, p, 0.71))   # K929: the same deterministic probe every layer, once per predict
    for _ in range(LRPOW):   # K772: one QR-stabilised power iteration (was 2)
        Z, _r = fnp.linalg.qr(Z)
        Z = Y @ (Y.T @ Z)
    Qz, _r = fnp.linalg.qr(Z)
    Bm = Qz.T @ Y
    ev, V = fnp.linalg.eigh(Bm @ Bm.T)
    Vk = V[:, p - k:]
    return Qz @ Vk, Vk.T @ Bm


def _slices(A, B, X, Y, al, be, de, need21, gh=None):
    """d3 and the pre-transpose (2,1) factors of a stack of pair components, with the
    third legs X (residual) and Y (slots) materialised. The caller forms
    LB @ B' + LA @ A' + (AA @ X' + AB @ Y') / 3."""
    AA = A * A
    AB = A * B
    if K790 and need21:   # K790: d3 = rowsum(B LB + A LA) + (sum X AA + sum Y AB) / 3, exact, from the (2,1) factors formed anyway
        BB = B * B
        Y3 = Y * _c(1.0 / 3.0)
        LB = AB * (al * _c(2.0 / 3.0)) + AA * (be * _c(1.0 / 3.0)) + A * Y3
        LA = (BB * (al * _c(1.0 / 3.0)) + AB * (be * _c(2.0 / 3.0))
              + AA * de + (X * _c(2.0 / 3.0)) * A + B * Y3)
        if gh is not None:
            G, H, S, K, rag = gh
            T1 = (_rahxl if rag else _ahxl)(AA, H)
            T2 = (_rahxl if rag else _ahxl)(AB, K)
            r3 = fnp.sum(G * T1, axis=1) + fnp.sum(S * T2, axis=1)
        else:
            T1 = T2 = None
            r3 = fnp.sum(X * AA, axis=1) + fnp.sum(Y * AB, axis=1)
        d3 = fnp.sum(B * LB + A * LA, axis=1) + r3 * _c(1.0 / 3.0)
        return d3, LB, LA, AA, AB, T1, T2
    if gh is not None:   # K777: X = G H per block, so sum(X * AA) = sum(G * (AA H')) on the thin factors the read needs anyway
        G, H, S, K, rag = gh
        T1 = (_rahxl if rag else _ahxl)(AA, H)
        T2 = (_rahxl if rag else _ahxl)(AB, K)
        d3 = ((AB * B) @ al + (AB * A) @ be + (AA * A) @ de
              + fnp.sum(G * T1, axis=1) + fnp.sum(S * T2, axis=1))
    else:
        T1 = T2 = None
        d3 = ((AB * B) @ al + (AB * A) @ be + (AA * A) @ de
              + fnp.sum(X * AA, axis=1) + fnp.sum(Y * AB, axis=1))
    if not need21:
        return d3, None, None, AA, AB, T1, T2
    BB = B * B
    Y3 = Y * _c(1.0 / 3.0)   # K776: the 1/3, 2 and 3 factors folded into the coefficient vectors and the third legs
    LB = AB * (al * _c(2.0 / 3.0)) + AA * (be * _c(1.0 / 3.0)) + A * Y3
    LA = (BB * (al * _c(1.0 / 3.0)) + AB * (be * _c(2.0 / 3.0))
          + AA * de + (X * _c(2.0 / 3.0)) * A + B * Y3)
    return d3, LB, LA, AA, AB, T1, T2


def _actset(a, T, n):
    """K557/K570: indices of neurons with a > -T padded with the first others to a multiple of 64 (None: all n)"""
    on = (a > _c(-T)).astype(f32)
    non = int(float(fnp.sum(on)))
    k = min(n, -(-non // 64) * 64)
    if k >= n:
        return None, None
    ai = fnp.nonzero(on > _c(0.5))[0]
    rest = fnp.nonzero(on < _c(0.5))[0]; rest = rest[fnp.argsort(-a[rest])]
    pd = k - non
    idx = fnp.concatenate([ai, rest[:pd]]) if pd else ai
    return idx, fnp.minimum(fnp.argsort(fnp.concatenate([idx, rest[pd:]])), k)


def _scolx(X, pos, ids, n):   # K822: _scol as a scatter of the k hub columns onto their neurons (ids = the inverse of pos): bills r k, not ~4 r n
    if pos is None:
        return X
    if not K822 or ids is None:
        return _scol(X, pos)
    Z = fnp.zeros((int(X.shape[0]), n), dtype=f32)
    fnp.put_along_axis(Z, _pv(ids, 1), X, axis=1)
    return Z


def _scol(X, pos):
    """K570: (r, k) ragged columns back to (r, n); pos[c] = column of hub c, k = absent (zero)"""
    return X if pos is None else fnp.concatenate([X, fnp.zeros((int(X.shape[0]), 1), dtype=f32)], axis=1)[:, pos]


K790 = int(__import__('os').environ.get('K790', '1'))   # K790: _slices' d3 from LB, LA (0 = K789 exactly)
K788 = int(__import__('os').environ.get('K788', '1'))   # K788: per-block on-count cached once per block (it is fixed at birth); split the full arrays (0 = K787 exactly)
_ONC = {}


def _oncnt(x, ron):
    """K788: number of birth activations below ron in one block's abir (cached by object identity, the object kept alive)"""
    e = _ONC.get(id(x))
    if e is None or e[0] is not x:
        e = (x, int(float(fnp.sum((x < _c(ron)).astype(f32)))))
        _ONC[id(x)] = e
    return e[1]


K786 = int(__import__('os').environ.get('K786', '1'))   # K786: hubs born ordered [read, always-on at birth, dead pad]; the (2,1) read takes per-block prefixes (0 = K785 exactly)
K785RF = int(__import__('os').environ.get('K785RF', '1'))   # K785: old-tier lazy read kept on the compact K600 rows (0 = K784 exactly)
K784ST = int(__import__('os').environ.get('K784ST', '1'))   # K784: shared Bz*Bz in the kappa4 star terms (0 = K783 exactly)
K783ABS = int(__import__('os').environ.get('K783ABS', '1'))   # K783: absorb without forming the residual Rn (0 = K777 exactly)
K600 = float(__import__('os').environ.get('K600', '2.9'))   # K600: old-tier leg expansion only on rows with |a| < K600 (0 = all rows)


def _rowset(mask, n, key=None):
    """K600: row indices where mask holds padded to a multiple of 64, and positions of every row (absent -> k); None if all"""
    ki = fnp.nonzero(mask)[0]; k = int(ki.shape[0]); kp = min(n, -(-k // 64) * 64)
    if kp >= n:
        return None
    fo = fnp.nonzero(fnp.logical_not(mask))[0]; fo = fo[fnp.argsort(key[fo])] if key is not None else fo; pd = kp - k
    rows = fnp.concatenate([ki, fo[:pd]]) if pd else ki
    return rows, fnp.minimum(fnp.argsort(fnp.concatenate([rows, fo[pd:]])), kp)


def _srow(X, pos):
    """K600: (k, c) rows back to (n, c); pos[i] = row of neuron i, k = absent (zero)"""
    return fnp.concatenate([X, fnp.zeros((1, int(X.shape[1])), dtype=f32)], axis=0)[pos]


def _svec(v, pos):
    return v if pos is None else fnp.concatenate([v, _k929z1()])[pos]   # K929: the zero row once per predict


def _rxstack(G, H, m):
    """K570 ragged _xstack: G (n, nb m), H list of (m, k_l) -> (n, sum k_l)"""
    if K824:   # K824: each block's thin product written straight into its columns (no concatenation copy; same GEMM per block)
        ws = [int(h.shape[1]) for h in H]
        O = fnp.empty((int(G.shape[0]), sum(ws)), dtype=f32)
        ov = fnp.split(O, _cum825(ws), axis=1) if (K825 and len(ws) > 1) else None   # K825: all column views in one call
        c = 0
        gv = _k957cols(G, [l * m for l in range(1, len(H) + 1)]) if (K957 and len(H) > 1) else None   # K957 D5
        for l in range(len(H)):
            w = ws[l]
            fnp.matmul(gv[l] if gv is not None else G[:, l * m:(l + 1) * m], H[l], out=ov[l] if ov is not None else O[:, c:c + w])
            c += w
        return O
    return fnp.concatenate([G[:, l * m:(l + 1) * m] @ H[l] for l in range(len(H))], axis=1)


def _k813x(X):   # K813: X + X' (the mirrored term of k22 is exactly X')
    return X + X.T


def _k813t(h):   # K813: one transposed view per H block per predict (blocks are fixed once trimmed)
    e = _K813T.get(id(h))
    if e is None or e[0] is not h:
        e = _K813T[id(h)] = (h, h.T)
    return e[1]


def _rahxl(AA, H):
    """K570 ragged _ahxl: AA (n, sum k_l), H list of (m, k_l) -> (n, nb m)"""
    out, o = [], 0
    av = None
    if K957 and len(H) > 1:   # K957 D6: every block's column view of AA from one split
        ks = [int(h.shape[1]) for h in H]
        av = _k957cols(AA, _cum825(ks) + [sum(ks)])
    for l, h in enumerate(H):
        k = int(h.shape[1])
        out.append((av[l] if av is not None else AA[:, o:o + k]) @ (_k813t(h) if K813 else h.T))
        o += k
    return fnp.concatenate(out, axis=1)


def _xstack(G, H):
    """X for a stack of blocks: G (n, k m), H (k, m, n) -> (n, k n)."""
    kb = H.shape[0]
    n = G.shape[0]
    G3 = fnp.transpose(fnp.reshape(G, (n, kb, G.shape[1] // kb)), (1, 0, 2))
    X3 = fnp.matmul(G3, H)                               # (k, n, w); K785: n may be the compact row count, w = H's last axis
    return fnp.reshape(fnp.transpose(X3, (1, 0, 2)), (n, kb * int(H.shape[2])))


def _ahxl(AA, H):
    """K486: the left factor T of _ahx(AA, G, H) = T @ G.T"""
    kb = H.shape[0]
    n = AA.shape[0]
    AA3 = fnp.transpose(fnp.reshape(AA, (n, kb, int(H.shape[2]))), (1, 0, 2))
    T3 = fnp.matmul(AA3, fnp.transpose(H, (0, 2, 1)))
    return fnp.reshape(fnp.transpose(T3, (1, 0, 2)), (n, kb * H.shape[1]))


def _ahx(AA, G, H):
    """sum_b (AA_b @ H_b') @ G_b' for a stack: AA (n, k n), G (n, k m), H (k, m, n)."""
    kb = H.shape[0]
    n = AA.shape[0]
    AA3 = fnp.transpose(fnp.reshape(AA, (n, kb, int(H.shape[2]))), (1, 0, 2))   # (k, n, n)
    T3 = fnp.matmul(AA3, fnp.transpose(H, (0, 2, 1)))             # (k, n, m)
    T = fnp.reshape(fnp.transpose(T3, (1, 0, 2)), (n, kb * H.shape[1]))
    return T @ G.T


def _cmm(A, B):
    """coefficient-space rotation of the A/B legs: Strassen when COEFMM, else plain (v2)"""
    return mm(A, B) if COEFMM else A @ B


class _Cpt:   # K785: a read piece on the compact K600 rows plus one zero row; pos: neuron -> compact row (absent -> the zero row), idx: compact row -> neuron
    __slots__ = ("a", "pos", "idx")

    def __init__(self, a, pos, idx):
        self.a, self.pos, self.idx = a, pos, idx


K826 = int(__import__('os').environ.get('K826', '1'))   # K826: absorb_ls inv@RHS by fast matmul (K821) + KS leaf from 0.6 n^3 (rounding-level; 0 = K825 + K815MIN 0.6)
K825 = int(__import__('os').environ.get('K825', '1'))   # K825: the K823/K824 column views from one split per buffer (0 = K824 exactly)
K824 = int(__import__('os').environ.get('K824', '1'))   # K824: _rxstack by out= products; the (2,1) read operands by scatters / out= writes (0 = K823 exactly)
K823 = int(__import__('os').environ.get('K823', '1'))   # K823: the young transport's leg operand built by scatters into one buffer (0 = K822 exactly)
K822 = int(__import__('os').environ.get('K822', '1'))   # K822: _scol by scatter, K594EARLY gathers only the newest block (0 = K820 exactly)
K820 = int(__import__('os').environ.get('K820', '1'))   # K820: Wick (k, 2) = 2 (k - 1, 1) folded exactly (d2 on halved vectors, 2 OFF), w11t's * 1 dropped (0 = K819 exactly)


class _W820(dict):   # K820: (k, 2) for k = 2..5 formed on demand with exactly the K797 ops
    def __missing__(self, key):
        if key in ((2, 2), (3, 2), (4, 2), (5, 2)):
            v = self[(key[0] - 1, 1)] * _c(2.0)
            self[key] = v
            return v
        raise KeyError(key)


K819 = int(__import__('os').environ.get('K819', '1'))   # K819: the unused YSX concatenations of the K808 read paths skipped (0 = K818 exactly)
K818 = int(__import__('os').environ.get('K818', '1'))   # K818: d2's p2-side n x n sums cached per layer (0 = K817 exactly)
K789 = int(__import__('os').environ.get('K789', '1'))   # K789: the two old-tier lazy pairs (read against U and U[:, :GRADR]) become ONE U-wide piece (0 = K788 exactly)


class _Lz2:   # K789: X = (L1 C1' + [L2 C2', 0]) s, read against U: the pair read against U[:, :R2] is added into the first R2 columns
    __slots__ = ("p", "q", "r2")

    def __init__(self, p, q):
        self.p, self.q, self.r2 = p, q, int(q[1].shape[0])

    def _comb(self, G1, G2, out=None):
        v = G1[:, :self.r2]
        fnp.add(v, G2, out=v)
        if out is not None:   # K824
            return fnp.multiply(G1, self.p[2], out=out)
        return G1 * self.p[2]

    def kgat(self, kid):
        p, q = self.p, self.q
        if len(p) == 5:
            pk = p[3][kid]
            return self._comb(mm(p[0][pk], p[1].T), mm(q[0][pk], q[1].T))
        return self._comb(mm(p[0][kid], p[1].T), mm(q[0][kid], q[1].T))

    def kgat2(self, pos, k, out=None):   # K791 (K824: out)
        p, q = self.p, self.q
        if len(p) == 5:
            pk = pos[p[4]]
            return self._comb(mm(_gatr(p[0][:-1], pk, k), p[1].T), mm(_gatr(q[0][:-1], pk, k), q[1].T), out)
        return self._comb(mm(_gatr(p[0], pos, k), p[1].T), mm(_gatr(q[0], pos, k), q[1].T), out)

    def full2(self, n):   # K791
        p, q = self.p, self.q
        if len(p) == 5:
            return _scatr(self._comb(mm(p[0][:-1], p[1].T), mm(q[0][:-1], q[1].T)), p[4], n)
        return self.full()

    def full(self):
        p, q = self.p, self.q
        if len(p) == 5:
            return self._comb(mm(p[0][p[3]], p[1].T), mm(q[0][p[3]], q[1].T))
        return self._comb(mm(p[0], p[1].T), mm(q[0], q[1].T))

    def fx(self, ff):
        p, q = self.p, self.q
        if len(p) == 5:
            fi = ff[p[4]]
            a, b = (fi @ p[0][:-1]) @ p[1].T, (fi @ q[0][:-1]) @ q[1].T
        else:
            a, b = (ff @ p[0]) @ p[1].T, (ff @ q[0]) @ q[1].T
        v = a[:self.r2]
        fnp.add(v, b, out=v)
        return a * p[2]

    def apply(self, t):
        p, q = self.p, self.q
        if len(p) == 5:
            return _svec((p[0][:-1] @ (p[1].T @ t) + q[0][:-1] @ (q[1].T @ t[:self.r2])) * p[2], p[3])
        return (p[0] @ (p[1].T @ t) + q[0] @ (q[1].T @ t[:self.r2])) * p[2]


K792 = int(__import__('os').environ.get('K792', '1'))   # K792: _msm482's B quadrant reorder as two copies (0 = K791 exactly)
K791 = int(__import__('os').environ.get('K791', '1'))   # K791: gathers as scatters (0 = K790 exactly)


K797 = int(__import__('os').environ.get('K797', '1'))   # K797: cached index views for the scatters + _wick with shared powers (0 = K796 exactly)
_PV = {}


def _pv(pos, ax):   # K797: pos[:, None] (ax 0) / pos[None, :] (ax 1), one view per index array (kept alive by the cache)
    if not K797:
        return pos[:, None] if ax == 0 else pos[None, :]
    e = _PV.get(id(pos))
    if e is None or e[0] is not pos:
        e = _PV[id(pos)] = (pos, {})
    v = e[1].get(ax)
    if v is None:
        v = e[1][ax] = pos[:, None] if ax == 0 else pos[None, :]
    return v


def _gatr(X, pos, k):   # K791: rows of X selected into k rows by scattering EVERY row (pos[i] = target of row i, k = dropped)
    Z = fnp.zeros((k + 1, int(X.shape[1])), dtype=f32)
    fnp.put_along_axis(Z, _pv(pos, 0), X, axis=0)
    return Z[:k]


def _gatc(X, pos, k):   # K791: the same along columns
    Z = fnp.zeros((int(X.shape[0]), k + 1), dtype=f32)
    fnp.put_along_axis(Z, _pv(pos, 1), X, axis=1)
    return Z[:, :k]


def _scatr(Y, idx, n):   # K791: an (n, w) zero array with row i of Y at row idx[i]
    Z = fnp.zeros((n, int(Y.shape[1])), dtype=f32)
    fnp.put_along_axis(Z, _pv(idx, 0), Y, axis=0)
    return Z


def _kgat2(q, pos, k):   # K791: _kgat through a position map (pos[neuron] = kink row, k = not formed)
    if isinstance(q, _Lz2):
        return q.kgat2(pos, k)
    if isinstance(q, tuple):
        if len(q) == 5:
            return mm(_gatr(q[0][:-1], pos[q[4]], k), q[1].T) * q[2]
        return mm(_gatr(q[0], pos, k), q[1].T) * q[2]
    return _gatr(q.a[:-1], pos[q.idx], k) if isinstance(q, _Cpt) else _gatr(q, pos, k)


def _xw824(q):   # K824: column count of a read piece
    if isinstance(q, _Lz2):
        return int(q.p[1].shape[0])
    if isinstance(q, tuple):
        return int(q[1].shape[0])
    return int(q.a.shape[1]) if isinstance(q, _Cpt) else int(q.shape[1])


def _kgat2_into(q, pos, k, Z, c0, vf=None, vt=None):   # K824: _kgat2 written into columns c0.. of a (k + 1)-row buffer (row k = the dropped rows); K825: views given
    w = _xw824(q)
    top = (lambda: vt) if vt is not None else (lambda: Z[:k, c0:c0 + w])
    full = (lambda: vf) if vf is not None else (lambda: Z[:, c0:c0 + w])
    if isinstance(q, _Lz2):
        q.kgat2(pos, k, out=top())
    elif isinstance(q, tuple):
        if len(q) == 5:
            fnp.multiply(mm(_gatr(q[0][:-1], pos[q[4]], k), q[1].T), q[2], out=top())
        else:
            fnp.multiply(mm(_gatr(q[0], pos, k), q[1].T), q[2], out=top())
    elif isinstance(q, _Cpt):
        fnp.put_along_axis(full(), _pv(pos[q.idx], 0), q.a[:-1], axis=0)
    else:
        fnp.put_along_axis(full(), _pv(pos, 0), q, axis=0)
    return c0 + w


def _cum825(ws):   # K825: split offsets of consecutive widths
    o, c = [], 0
    for w in ws[:-1]:
        c += w
        o.append(c)
    return o


def _scat824(parts, pos, k):   # K824: _gatr of the column concatenation of parts, without forming the concatenation
    ws = [int(x.shape[1]) for x in parts]
    Z = fnp.zeros((k + 1, sum(ws)), dtype=f32)
    zv = fnp.split(Z, _cum825(ws), axis=1) if K825 else None   # K825
    c = 0
    for i, x in enumerate(parts):
        w = ws[i]
        fnp.put_along_axis(zv[i] if zv is not None else Z[:, c:c + w], _pv(pos, 0), x, axis=0)
        c += w
    return Z[:k]


def _full2(q, n):   # K791: _full with the compact pieces formed on their own rows, then scattered
    if isinstance(q, _Lz2):
        return q.full2(n)
    if isinstance(q, tuple):
        if len(q) == 5:
            return _scatr(mm(q[0][:-1], q[1].T) * q[2], q[4], n)
        return mm(q[0], q[1].T) * q[2]
    return _scatr(q.a[:-1], q.idx, n) if isinstance(q, _Cpt) else q


def _kgat(q, kid):   # K785: kink-row gather of a read piece (lazy pair, compact lazy pair, compact array, plain array)
    if isinstance(q, _Lz2):   # K789
        return q.kgat(kid)
    if isinstance(q, tuple):
        return mm(q[0][q[3][kid]], q[1].T) * q[2] if len(q) == 5 else mm(q[0][kid], q[1].T) * q[2]
    return q.a[q.pos[kid]] if isinstance(q, _Cpt) else q[kid]


class _Tier:
    """Pair components held as coefficients on ONE incremental orthonormal basis U
    (n, r): k new directions per aging-in, energy tracked as an r x r Gram (v2's old
    tier, as a FIFO). Role-major: Ca, Cb (r, nb n), Cg (r, nb rg), Cs (r, nb ns),
    H (nb, rg, n), K (nb, ns, n), al/be/de (nb n). combine=True defers the transport
    QR's R and applies it together with the aging-in rotation (one product per layer)."""

    def __init__(self, n, r, kinc, rg, ns, combine):
        self.n, self.r, self.kinc, self.rg, self.ns = n, r, kinc, rg, ns
        self.combine = combine
        self.U = None
        self.Rp = None
        self.nblk = 0
        self.w3 = self.g2 = self.g3 = None   # K1011: per-column kappa4 star weights of the aged blocks
        self._stn = None   # K1011: the next absorb's star weights (set by the caller with the meta)

    def transport_pre(self, Ut):
        """K482: the EARLYAGE transport with W^T U already computed inside the young transport product"""
        if self.Rp is not None:
            self.settle()
        self.U = Ut

    def transport(self, Wt, noqr=False):
        if self.U is None:
            return
        if noqr or EARLYAGE:   # K475: U stays a plain transported frame (no QR, no rotation); absorb orthonormalises
            if self.Rp is not None:
                self.settle()
            self.U = mm(Wt, self.U)
            return
        Ut = mm(Wt, self.U)
        self.U, Rq = fnp.linalg.qr(Ut)
        if self.combine:
            self.Rp = Rq
        else:
            self.Ca = _cmm(Rq, self.Ca)
            self.Cb = _cmm(Rq, self.Cb)
            self.Cg = Rq @ self.Cg
            self.Cs = Rq @ self.Cs
        self.Gram = (Rq @ self.Gram) @ Rq.T

    def settle(self):
        if self.Rp is not None:
            Rq = self.Rp
            self.Ca = _cmm(Rq, self.Ca)
            self.Cb = _cmm(Rq, self.Cb)
            self.Cg = Rq @ self.Cg
            self.Cs = Rq @ self.Cs
            self.Rp = None

    def pop(self):
        """remove the oldest block; its coefficients in the CURRENT basis, and its meta"""
        n, rg, ns = self.n, self.rg, self.ns
        Cblk = fnp.concatenate([self.Ca[:, :n], self.Cb[:, :n], self.Cg[:, :rg], self.Cs[:, :ns]], axis=1)
        if self.Rp is not None:
            Cblk = self.Rp @ Cblk
        meta = (self.H[0:1], self.K[0:1], self.al[:n], self.be[:n], self.de[:n])
        self.Ca = self.Ca[:, n:]
        self.Cb = self.Cb[:, n:]
        self.Cg = self.Cg[:, rg:]
        self.Cs = self.Cs[:, ns:]
        self.H = self.H[1:]
        self.K = self.K[1:]
        self.al, self.be, self.de = self.al[n:], self.be[n:], self.de[n:]
        if self.w3 is not None:   # K1011
            self.w3, self.g2, self.g3 = self.w3[n:], self.g2[n:], self.g3[n:]
        self.nblk -= 1
        if GRAMSUB:
            self.Gram = self.Gram - Cblk @ Cblk.T
        return Cblk, meta

    def absorb(self, meta, Vn=None, fac=None):
        """add one block: vectors dense Vn (n, cols), or factored fac = (Ub, Cf) with
        Vn = Ub @ Cf (never expanded)"""
        n, r, kinc, rg = self.n, self.r, self.kinc, self.rg
        if self.U is None:   # K690K0: the first absorb builds the basis from a random frame; draw K690K0 data directions there
            kinc = min(K690K0, n - r)
        Hn, Kn, aln, ben, den = meta
        if self.U is None:   # K690FIRST: the first basis is the block's own top-r range (no random frame), coefficients in that frame
            c0 = int(Vn.shape[1])
            if K810 and c0 % 32:   # K810: zero columns to a multiple of 32 so the four products reach 5 Strassen levels (the sketch is unchanged)
                Vn = fnp.concatenate([Vn, fnp.zeros((n, 32 - c0 % 32), dtype=f32)], axis=1)
                Yd = mm(Vn, fnp.concatenate([_omega(c0, r, 1.3), fnp.zeros((int(Vn.shape[1]) - c0, r), dtype=f32)], axis=0))
            else:
                Yd = mm(Vn, _omega(c0, r, 1.3))
            Yd = mm(Vn, mm(Vn.T, Yd))
            self.U, _ = fnp.linalg.qr(Yd)
            Pv = mm(self.U.T, Vn)
            if K810 and int(Pv.shape[1]) != c0:
                Pv = Pv[:, :c0]
            self.Gram = fnp.einsum('ic,jc->ij', Pv, Pv)
            self.Ca, self.Cb = Pv[:, :n], Pv[:, n:2 * n]
            self.Cg, self.Cs = Pv[:, 2 * n:2 * n + rg], Pv[:, 2 * n + rg:2 * n + rg + self.ns]
            self.H, self.K, self.al, self.be, self.de = Hn, Kn, aln, ben, den
            self._st_add()
            self.nblk = 1
            return
        if self.U is None:
            self.U, _ = fnp.linalg.qr(_omega(n, r, 0.37))
            self.Gram = fnp.zeros((r, r), dtype=f32)
            self.Ca = fnp.zeros((r, 0), dtype=f32)
            self.Cb = fnp.zeros((r, 0), dtype=f32)
            self.Cg = fnp.zeros((r, 0), dtype=f32)
            self.Cs = fnp.zeros((r, 0), dtype=f32)
            self.H = None
            self.K = None
            self.al = fnp.zeros(0, dtype=f32)
            self.be = fnp.zeros(0, dtype=f32)
            self.de = fnp.zeros(0, dtype=f32)
        if EARLYAGE and self.nblk:   # K475: U arrives transported and w1-scaled; QR here, R folded into Qo below
            Uq, Rq = fnp.linalg.qr(self.U)
            self.U = Uq
            self.Rp = Rq if self.Rp is None else Rq @ self.Rp
            self.Gram = (Rq @ self.Gram) @ Rq.T
        U = self.U
        if fac is None:
            cols0 = Vn.shape[1]
            if PAD and cols0 % 32:
                Vn = fnp.concatenate([Vn, fnp.zeros((n, 32 - cols0 % 32), dtype=f32)], axis=1)
                Om0 = _omega(cols0, kinc, 1.3)
                Om = fnp.concatenate([Om0, fnp.zeros((Vn.shape[1] - cols0, kinc), dtype=f32)], axis=0)
            else:
                Om = _omega(cols0, kinc, 1.3)
            Pv = mm(U.T, Vn)                                  # (r, cols)
            if K783ABS:   # K783: never form Rn = (I - UU')Vn; U is orthonormal here, so Rn Om = (I - UU')(Vn Om), and with
                Yk = mm(Vn, Om)   # Yk orthogonal to U, Rn (Rn' Yk) = (I - UU') Vn (Vn' Yk); the final projection below applies (I - UU')
                Yk = Yk - U @ (U.T @ Yk)
                if _LI690[0] not in _K690NP:   # K690NP: skip the power step at these li+1
                    Yk = mm(Vn, mm(Vn.T, Yk))
            else:
                Rn = Vn - mm(U, Pv)
                Yk = mm(Rn, Om)
                if _LI690[0] not in _K690NP:   # K690NP: skip the power step at these li+1
                    Yk = mm(Rn, mm(Rn.T, Yk))
        else:
            Ub, Cf = fac
            M01 = U.T @ Ub                                    # (r, r_b): the coefficient map
            Pv = M01 @ Cf
            Qf = Ub - U @ M01                                 # Ub outside span(U)
            Yk = Qf @ (Cf @ _omega(Cf.shape[1], kinc, 1.3))
            Yk = Qf @ (Cf @ (Cf.T @ (Qf.T @ Yk)))
        Yk = Yk - U @ (U.T @ Yk)
        E, _ = fnp.linalg.qr(Yk)                              # (n, k), orthogonal to U
        Ue = fnp.concatenate([U, E], axis=1)
        EV = mm(E.T, Vn) if fac is None else (E.T @ Ub) @ Cf
        Cn = fnp.concatenate([Pv, EV], axis=0)                # (r+k, cols)
        Gx = fnp.einsum('ic,jc->ij', Cn, Cn)
        Gx = Gx + fnp.pad(self.Gram, ((0, kinc), (0, kinc)))
        if K1023:   # K1023 (10-17): eigh (9 n^3 under flopscope 0.12.3) instead of svd(k=r) (4mnk + 6(m+n)k^2 + 20k^3); same top-r pairs
            _e23, _v23 = fnp.linalg.eigh(Gx)
            Qt = _v23[:, ::-1][:, :r]; evk = _e23[::-1][:r]
        else:
            Qt, evk, _ = fnp.linalg.svd(Gx, k=r)              # K479: top-r eigenvectors of the PSD Gram (billed 4 (r+k)^2 r under 0.12.1)
        self.U = mm(Ue, Qt)
        Qo = Qt[:r, :].T                                      # old coefs were [C; 0]
        if self.Rp is not None:
            Qo = Qo @ self.Rp
            self.Rp = None
        Cn2 = mm(Qt.T, Cn)
        self.Ca = fnp.concatenate([_cmm(Qo, self.Ca), Cn2[:, :n]], axis=1)
        self.Cb = fnp.concatenate([_cmm(Qo, self.Cb), Cn2[:, n:2 * n]], axis=1)
        self.Cg = fnp.concatenate([Qo @ self.Cg, Cn2[:, 2 * n:2 * n + rg]], axis=1)
        self.Cs = fnp.concatenate([Qo @ self.Cs, Cn2[:, 2 * n + rg:2 * n + rg + self.ns]], axis=1)
        self.H = Hn if self.H is None else fnp.concatenate([self.H, Hn], axis=0)
        self.K = Kn if self.K is None else fnp.concatenate([self.K, Kn], axis=0)
        self.al = fnp.concatenate([self.al, aln])
        self.be = fnp.concatenate([self.be, ben])
        self.de = fnp.concatenate([self.de, den])
        self._st_add()
        self.Gram = fnp.diag(evk)
        self.nblk += 1

    def absorb_ls(self, meta, Vn):
        """K475 PROJTAIL: age a block in the tail by least-squares projection on the CURRENT (transported, not
        orthonormal) basis: no new directions, no truncation, no rotation of the other blocks."""
        n, rg = self.n, self.rg
        Hn, Kn, aln, ben, den = meta
        if K810:   # K810: the Gram rides in the same product, the operand padded to a multiple of 32 (5 Strassen levels instead of 3)
            c0 = int(Vn.shape[1]); rr = int(self.U.shape[1]); pw = (-(rr + c0)) % 32
            P2 = mm(self.U.T, fnp.concatenate([self.U, Vn] + ([fnp.zeros((n, pw), dtype=f32)] if pw else []), axis=1))
            Pv = mm(fnp.linalg.inv(P2[:, :rr]), P2[:, rr:rr + c0]) if K826 else fnp.linalg.solve(P2[:, :rr], P2[:, rr:rr + c0])   # K826 (= K821): the r x c0 right side through Strassen
        else:
            G = self.U.T @ self.U
            Pv = fnp.linalg.solve(G, mm(self.U.T, Vn))
        self.Ca = fnp.concatenate([self.Ca, Pv[:, :n]], axis=1)
        self.Cb = fnp.concatenate([self.Cb, Pv[:, n:2 * n]], axis=1)
        self.Cg = fnp.concatenate([self.Cg, Pv[:, 2 * n:2 * n + rg]], axis=1)
        self.Cs = fnp.concatenate([self.Cs, Pv[:, 2 * n + rg:2 * n + rg + self.ns]], axis=1)
        self.H = Hn if self.H is None else fnp.concatenate([self.H, Hn], axis=0)
        self.K = Kn if self.K is None else fnp.concatenate([self.K, Kn], axis=0)
        self.al = fnp.concatenate([self.al, aln])
        self.be = fnp.concatenate([self.be, ben])
        self.de = fnp.concatenate([self.de, den])
        self._st_add()
        self.nblk += 1

    def truncate(self, rk):
        """K434: keep the top-rk directions of the tracked Gram (no new directions)."""
        if self.U is None or rk >= self.U.shape[1]:
            return
        if self.Rp is not None:
            self.settle()
        ev, Q = fnp.linalg.eigh(self.Gram)
        Qr = Q[:, -rk:]
        self.U = mm(self.U, Qr)
        self.Ca = Qr.T @ self.Ca
        self.Cb = Qr.T @ self.Cb
        self.Cg = Qr.T @ self.Cg
        self.Cs = Qr.T @ self.Cs
        self.Gram = fnp.diag(ev[-rk:])
        self.r = rk

    def absorb_proj(self, meta, Vn):
        """K433: age a block by projecting it on the CURRENT basis only (no new directions, no rotation)."""
        n, rg = self.n, self.rg
        Hn, Kn, aln, ben, den = meta
        if self.Rp is not None:
            self.settle()
        Pv = mm(self.U.T, Vn)
        self.Ca = fnp.concatenate([self.Ca, Pv[:, :n]], axis=1)
        self.Cb = fnp.concatenate([self.Cb, Pv[:, n:2 * n]], axis=1)
        self.Cg = fnp.concatenate([self.Cg, Pv[:, 2 * n:2 * n + rg]], axis=1)
        self.Cs = fnp.concatenate([self.Cs, Pv[:, 2 * n + rg:2 * n + rg + self.ns]], axis=1)
        self.H = Hn if self.H is None else fnp.concatenate([self.H, Hn], axis=0)
        self.K = Kn if self.K is None else fnp.concatenate([self.K, Kn], axis=0)
        self.al = fnp.concatenate([self.al, aln])
        self.be = fnp.concatenate([self.be, ben])
        self.de = fnp.concatenate([self.de, den])
        self._st_add()
        self.Gram = self.Gram + Pv @ Pv.T
        self.nblk += 1

    def _gcut(self):   # K669R
        nb = self.Ca.shape[1] // self.n
        return (nb - GRADK) * self.n if (GRADR and GRADR < self.r and nb > GRADK) else 0

    def _st_add(self):   # K1011: append the absorbed block's star weights (columns in the order of al)
        st = self._stn
        self._stn = None
        if st is None:
            return
        if self.w3 is None:
            self.w3, self.g2, self.g3 = st
        else:
            self.w3, self.g2, self.g3 = (fnp.concatenate([self.w3, st[0]]), fnp.concatenate([self.g2, st[1]]),
                                         fnp.concatenate([self.g3, st[2]]))

    def _stars(self, Ao, Bo, AA, AB, LB, LA, rows, cp):
        """K1011: the aged blocks' kappa4 stars from the expanded legs: diagonal sums into _K1011C[1], (3,1) fold into LB / LA"""
        cfg = _K1011C[0]
        if cfg is None or self.w3 is None or int(self.w3.shape[0]) != int(Ao.shape[1]):
            return LB, LA
        lam, fw, dw = cfg
        if dw is None and (lam is None or LB is None):   # nothing on at this layer: no work
            return LB, LA
        BB = Bo * Bo
        if dw is not None:   # the young K537 / K541 sums: 4 w3 A B^3, 6 g2 A^2 B^2, 4 g3 A^3 B
            ks1 = (AB * BB) @ (self.w3 * _c(dw[0]))
            ks2 = fnp.sum(AA * (BB * (self.g2 * _c(dw[1])) + AB * (self.g3 * _c(dw[2]))), axis=1)
            if cp:
                ks1 = _svec(ks1, rows[1])
                ks2 = _svec(ks2, rows[1])
            pv = _K1011C[1]
            _K1011C[1] = (ks1, ks2) if pv is None else (pv[0] + ks1, pv[1] + ks2)
        if lam is not None and LB is not None:   # the young K908 fold, same families and row factor
            lr = lam[rows[0]] if cp else lam
            w3s = self.w3 * _c(fw[0])
            g2s = self.g2 * _c(fw[1])
            g3s = self.g3 * _c(fw[2])
            AB2 = AB * Bo
            A2B = AA * Bo
            LB = LB + lr[:, None] * (AB2 * (w3s * _c(3.0)) + A2B * (g2s * _c(3.0)) + (AA * Ao) * g3s)
            LA = LA + lr[:, None] * ((BB * Bo) * w3s + AB2 * (g2s * _c(3.0)) + A2B * (g3s * _c(3.0)))
        return LB, LA

    def read(self, need21, rows=None):
        """v2's old-tier read: d3, and the two (2,1) parts (kept apart so the caller
        adds them in v2's order)"""
        Ro = self.Ca.shape[1]
        UR = self.U if rows is None else self.U[rows[0]]
        _cut = self._gcut()
        if _cut:   # K669R: aged blocks older than the newest GRADK expand on the first GRADR directions
            AB2o = mm(UR[:, :GRADR], fnp.concatenate([self.Ca[:GRADR, :_cut], self.Cb[:GRADR, :_cut]], axis=1))
            AB2n = mm(UR, fnp.concatenate([self.Ca[:, _cut:], self.Cb[:, _cut:]], axis=1))
            AB2 = fnp.concatenate([AB2o[:, :_cut], AB2n[:, :Ro - _cut], AB2o[:, _cut:], AB2n[:, Ro - _cut:]], axis=1)
        else:
            AB2 = mm(UR, fnp.concatenate([self.Ca, self.Cb], axis=1))
        GSo = UR @ fnp.concatenate([self.Cg, self.Cs], axis=1)
        if rows is not None:   # K600: expand only the rows that matter, zero rows elsewhere
            AB2 = _srow(AB2, rows[1])
            GSo = _srow(GSo, rows[1])
        Ao = AB2[:, :Ro]
        Bo = AB2[:, Ro:]
        Go = GSo[:, :self.Cg.shape[1]]
        So = GSo[:, self.Cg.shape[1]:]
        Xo = _xstack(Go, self.H)
        Yo = _xstack(So, self.K)
        d3, LB, LA, AA, AB, _T1, _T2 = _slices(Ao, Bo, Xo, Yo, self.al, self.be, self.de, need21)
        if K1011:
            LB, LA = self._stars(Ao, Bo, AA, AB, LB, LA, rows, False)
        if not need21:
            return d3, None, None
        Lr = self._lr(LB, LA)
        return d3, mm(Lr, self.U.T), (_ahx(AA, Go, self.H) + _ahx(AB, So, self.K)) * _c(1.0 / 3.0)

    def read_f(self, lazy=False, rows=None):
        """K486: read() with its (2,1) parts returned as factor pairs (X, Y) for ONE product X @ Y.T
        K555 lazy: the first X part is returned as the pair (LBA, CBA) with X = LBA @ CBA.T, not formed"""
        Ro = self.Ca.shape[1]
        UR = self.U if rows is None else self.U[rows[0]]
        _cut = self._gcut()
        if _cut:   # K669R: aged blocks older than the newest GRADK expand on the first GRADR directions
            AB2o = mm(UR[:, :GRADR], fnp.concatenate([self.Ca[:GRADR, :_cut], self.Cb[:GRADR, :_cut]], axis=1))
            AB2n = mm(UR, fnp.concatenate([self.Ca[:, _cut:], self.Cb[:, _cut:]], axis=1))
            AB2 = fnp.concatenate([AB2o[:, :_cut], AB2n[:, :Ro - _cut], AB2o[:, _cut:], AB2n[:, Ro - _cut:]], axis=1)
        else:
            AB2 = mm(UR, fnp.concatenate([self.Ca, self.Cb], axis=1))
        GSo = UR @ fnp.concatenate([self.Cg, self.Cs], axis=1)
        _cp = bool(K785RF and lazy and rows is not None)   # K785: stay on the compact rows; the caller gathers through rows[1]
        if rows is not None and not _cp:   # K600: expand only the rows that matter, zero rows elsewhere
            AB2 = _srow(AB2, rows[1])
            GSo = _srow(GSo, rows[1])
        Ao = AB2[:, :Ro]
        Bo = AB2[:, Ro:]
        Go = GSo[:, :self.Cg.shape[1]]
        So = GSo[:, self.Cg.shape[1]:]
        Xo = _xstack(Go, self.H)
        Yo = _xstack(So, self.K)
        d3, LB, LA, AA, AB, T1o, T2o = _slices(Ao, Bo, Xo, Yo, self.al, self.be, self.de, True, gh=(Go, self.H, So, self.K, False))
        if K1011:
            LB, LA = self._stars(Ao, Bo, AA, AB, LB, LA, rows, _cp)
        t3 = _c(1.0 / 3.0)
        _cut = self._gcut()
        if _cp:
            _z = lambda X: fnp.concatenate([X, fnp.zeros((1, int(X.shape[1])), dtype=f32)], axis=0)
            d3 = _svec(d3, rows[1])
            _pr, _ix = rows[1], rows[0]
            if _cut:
                return d3, [(_z(fnp.concatenate([LB[:, _cut:], LA[:, _cut:]], axis=1)), fnp.concatenate([self.Cb[:, _cut:], self.Ca[:, _cut:]], axis=1), _pr, _ix),
                            (_z(fnp.concatenate([LB[:, :_cut], LA[:, :_cut]], axis=1)), fnp.concatenate([self.Cb[:GRADR, :_cut], self.Ca[:GRADR, :_cut]], axis=1), _pr, _ix),
                            _Cpt(_z(T1o * t3), _pr, _ix), _Cpt(_z(T2o * t3), _pr, _ix)], [self.U, self.U[:, :GRADR], Go, So]
            return d3, [(_z(fnp.concatenate([LB, LA], axis=1)), fnp.concatenate([self.Cb, self.Ca], axis=1), _pr, _ix),
                        _Cpt(_z(T1o * t3), _pr, _ix), _Cpt(_z(T2o * t3), _pr, _ix)], [self.U, Go, So]
        if lazy and _cut:   # K669R: the old part is its own lazy pair, r' wide, read against U[:, :r']
            return d3, [(fnp.concatenate([LB[:, _cut:], LA[:, _cut:]], axis=1), fnp.concatenate([self.Cb[:, _cut:], self.Ca[:, _cut:]], axis=1)),
                        (fnp.concatenate([LB[:, :_cut], LA[:, :_cut]], axis=1), fnp.concatenate([self.Cb[:GRADR, :_cut], self.Ca[:GRADR, :_cut]], axis=1)),
                        T1o * t3, T2o * t3], [self.U, self.U[:, :GRADR], Go, So]
        if lazy:
            return d3, [(fnp.concatenate([LB, LA], axis=1), fnp.concatenate([self.Cb, self.Ca], axis=1)),
                        T1o * t3, T2o * t3], [self.U, Go, So]
        Lr = self._lr(LB, LA)
        return d3, [Lr, T1o * t3, T2o * t3], [self.U, Go, So]

    def _lr(self, LB, LA):   # K669R: (n, r) contraction with the old part on the first GRADR directions
        _cut = self._gcut()
        if not _cut:
            return mm(fnp.concatenate([LB, LA], axis=1), fnp.concatenate([self.Cb, self.Ca], axis=1).T)
        Ln = mm(fnp.concatenate([LB[:, _cut:], LA[:, _cut:]], axis=1), fnp.concatenate([self.Cb[:, _cut:], self.Ca[:, _cut:]], axis=1).T)
        Lo = mm(fnp.concatenate([LB[:, :_cut], LA[:, :_cut]], axis=1), fnp.concatenate([self.Cb[:GRADR, :_cut], self.Ca[:GRADR, :_cut]], axis=1).T)
        return Ln + fnp.concatenate([Lo, fnp.zeros((Lo.shape[0], self.r - GRADR), dtype=f32)], axis=1)

    def scale(self, w):
        if self.U is not None:
            self.U = self.U * w[:, None]


class Estimator(BaseEstimator):
    def setup(self, ctx: SetupContext) -> None:
        pass

    def predict(self, mlp: MLP, budget: int):
        global K972   # K976
        _ONC.clear()   # K788
        if K950:   # K950: the wall guard's clock and the root counters
            _K950S[0] = _k950now(); _K950S[1] = _K950S[2] = 0; _K1022[0] = _K1022[1] = False; _K1032[0] = 0; _K1032S[0] = 0; _K1032S[1] = _K1032S[2] = _K1032S[3] = 0.0; _K1032N[0] += 1; _K1028[0] = 0; _K1029[0] = _K1029[1] = _K1029[2] = _K1029[3] = 0; _K1029R[0] = -1.0; _K1031[0] = False; _K1029[4] = 0
            try:   # K1024D: predict-start clocks for the direct residual
                _K1024D[0] = flops._dispatch._now_ns(); _K1024D[1] = flops._dispatch.total_dispatch_ns()
            except Exception:
                _K1024D[0] = 0
            _K1024S[0] = max(_k1024res(), 0.0)   # K1024: residual already on the clock when predict starts
            _K953N[0] = 0   # K953: row-set change counter
        _PV.clear()   # K797
        _K813T.clear()   # K813
        _K807IX.clear()   # K807
        _K929C.clear(); _K929L.clear(); _K929W[0] = _K929W[1] = None; _K929P[0] = None   # K929
        assert not (EARLYAGE and (MID or PROJAGE or LATER or YEARLY or FARPRUNE)), "EARLYAGE assumes the plain v2 ageing path"
        n = mlp.width
        depth = len(mlp.weights)
        K972 = _K972E if depth <= 16 else 0   # K976: K972 only on nets of depth <= 16 (smoke-net safety)
        _FIT[0] = (n == 1024 and depth == 16)   # K546
        OFF = fnp.subtract(_c(1.0), fnp.eye(n, dtype=f32))
        OFF5 = OFF * _c(0.5) if K813 else None
        OFF2 = OFF * _c(2.0) if K820 else None   # K820: the halved p = 2 sides of d2 (2 and the 0/1 mask are exact)   # K813: (t + t') * 0.5 * OFF == (t + t') * (0.5 OFF) exactly (0.5 and the 0/1 mask are exact)
        g = W_VAR
        rres = min(RRES, n)
        rg = rres + 1                  # residual columns per block (last one: the FEED)
        ark = min(ARANK, n)
        ns = ark + 1                   # slots per block (last one: the FEED lam piece)
        Om = _omega(n, rres)
        r = min(ORANK, n)
        kinc = min(OINC, max(n - r, 0))
        young = YOUNG if n >= 2 * ORANK else depth
        mid_on = MID > 0 and n >= 2 * ORANK and MRANK < n
        old = _Tier(n, r, kinc, rg, ns, bool(OLDCOMB))
        midt = _Tier(n, min(MRANK, n), min(MINC, max(n - MRANK, 0)), rg, ns, True) if mid_on else None
        PJ1, PJ2 = _proj(n)
        # ---- young tier, role-major stacks, oldest block first
        Ay = None      # (n, (nb-1) n) A of all but the newest block, h-space
        By = None      # (n, nb n)
        Gy = None      # (n, nb rg)     residual legs
        Hy = None      # (nb, rg, n)    residual coefficients
        Sy = None      # (n, nb ns)     slot vectors d (ride with G)
        Ky = None      # (nb, ns, n)    slot coefficients gam
        aly = bey = dey = None
        wids, hids, hpos, abir = [], [], [], []   # K570 (+K589 abir: birth a of each block's hubs): per young block width, hub index (None = all n), scatter positions
        assert not TDEAD or ((TDEAD == TOFF or (K703U and TDEAD < TOFF)) and K560), 'K570 assumes TDEAD == TOFF (or K703U, TDEAD < TOFF) and K560 on'
        w3y = None   # K537: E[relu'''] of each young block's centres at birth
        _c940 = None   # K940: the w3 weights (see the birth), one asarray per predict
        _c943 = None   # K943: the g2/g3 weights and a ones row, formed once per predict
        g2y = g3y = None   # K541
        g4y = None   # K972: birth diagonal kappa4 (h space) of each young hub
        nb = 0
        mu = fnp.zeros(n, dtype=f32)
        C = fnp.eye(n, dtype=f32)
        var = fnp.ones(n, dtype=f32)
        dg = None      # kappa4 core diagonal of the current activations (None: no kappa4)
        lam = 0.0      # its off-diagonal lambda
        mmb = 0.0      # MM beta of the core carried from the previous layer
        mu_h = None    # the previous layer's post-activation mean (for MM)
        Gm = None      # MM CP items Sym(g (x) u (x) u): G (n, k), U (n, k)
        keep_prev = None   # K446
        Um = None
        rows = []
        w11p = w21p = None   # K545: previous layer's Hermite gains
        for li, w0 in enumerate(mlp.weights):
            if li == 6 and K1029R and K1024R > 0:   # K1029R: the recent window starts here, whatever the guards do at this layer
                _K1029R[0] = _k1024res()
            if K1032D > 0 and _K1032N[0] % 2 == 0 and li == K1032DL:   # K1032 DIAGNOSTIC: the capped half
                _K1022[0] = True; _K1032[0] = K1032D
            if K1031 and K1031P > 0 and K1031L <= li < len(_K1022F) and not _K1031[0] and not _K1022[0]:   # K1031: a slow predict loses K987 first (the cheapest wall per FLOP)
                _t31 = _k950now()
                if _t31 >= 0 and _K950S[0] >= 0 and _K1022F[li] > 0:
                    _o31 = (_t31 - _K950S[0]) / _K1022F[li] > K1031P
                    _K1029[4] = _K1029[4] + 1 if _o31 else 0
                    if _o31 and _K1029[4] >= K1031N:
                        _K1031[0] = True
            if K1022P > 0 and 6 <= li < len(_K1022F) and not _K1022[0]:   # K1022: project this predict's total wall from the share of the bill done
                _t22 = _k950now()
                if _t22 >= 0 and _K950S[0] >= 0 and _k1029(0, (_t22 - _K950S[0]) / _K1022F[li] > K1022P, li):
                    _K1022[0] = True
            if K1028 > 0 and _K1028[0] == 1 and _K1022[1] and _K1028[1] < li < len(_K1022F):   # K1028: release a wall-tripped stage 2 once the rest fits
                _t28 = _k950now(); _r28 = _k1024res() if K1024R > 0 else 0.0
                if _t28 >= 0 and _K950S[0] >= 0 and _r28 >= 0:
                    _e28 = _t28 - _K950S[0]
                    if _e28 + (1.0 - _K1022F[li]) * _K1028[2] < K1028 and (K1024R <= 0 or _r28 + (1.0 - _K1024F[li]) * _K1028[5] * _K1024Q[li] < K1024R):
                        _K1022[1] = False; _K1028[0] = 2; _K1028[3] = _e28; _K1028[4] = _K1022F[li]; _K1032[0] = 0; _K1032S[0] = 0   # stage 1 stays on (K1032S: the cap goes)
            if _K1032S[0] == 1 and _K1022[1] and li < len(_K1022F):   # K1032S: a capped stage 2 goes plain once its observed speed projects past K1032E2
                _t32 = _k950now()
                if _t32 >= 0 and _K950S[0] >= 0:
                    _e32 = _t32 - _K950S[0]; _d32 = _K1022F[li] - _K1032S[2]
                    _v32 = (_e32 - _K1032S[1]) / _d32 if _d32 >= 0.12 else max(_K1032S[3] * K1032X, (_e32 - _K1032S[1]) / _d32 if _d32 > 0.01 else 0.0)   # seconds per unit of wall share under the cap (v2: a short window takes the slower of observed and modelled)
                    if _e32 + (1.0 - _K1022F[li]) * _v32 > K1032E2:
                        _K1032[0] = 0; _K1032S[0] = 2
            if K1022P2 > 0 and 6 <= li < len(_K1022F) and not _K1022[1]:   # K1022 stage 2: an extremely slow worker
                _t23 = _k950now()
                if _t23 >= 0 and _K950S[0] >= 0:
                    _e23 = _t23 - _K950S[0]; _p23 = _e23 / _K1022F[li]
                    if _K1028[0] == 2:   # K1028: after a release the plain layers distort the share: project the rest at the slower of the trip's and the post-release speed
                        _v28 = (_e23 - _K1028[3]) / (_K1022F[li] - _K1028[4]) if _K1022F[li] - _K1028[4] > (0.12 if K1028W else 0.01) else 0.0   # K1028W: two layers or more
                        _p23 = _e23 + (1.0 - _K1022F[li]) * max(_K1028[2], _v28)
                    if _k1029(1, _p23 > K1022P2, li):
                        _K1022[0] = _K1022[1] = True
                        if _K1028[0] == 0:   # K1028: the first wall trip: its projected total and the residual's per-call-share rate
                            _r28 = _k1024res() if K1024R > 0 else -1.0
                            _K1028[0] = 1; _K1028[1] = li; _K1028[2] = _p23; _K1028[5] = (_r28 - _K1024S[0]) / _K1024F[li] if _r28 >= 0 else 1e9
                            if K1032C > 0 and _e23 + (1.0 - _K1022F[li]) * _p23 * K1032X < K1032E:   # K1032S: the rest fits at the conservative capped speed: depth-capped products
                                _K1032[0] = K1032C; _K1032S[0] = 1; _K1032S[1] = _e23; _K1032S[2] = _K1022F[li]; _K1032S[3] = _p23
                            else:
                                _K1032[0] = 0
                        else:   # K1028: a second trip after a release latches
                            _K1028[0] = 3
                            _K1032[0] = 0   # K1032S: the latch runs plain products
            if K1024R > 0 and 6 <= li < len(_K1024F) and (not _K1022[1] or _K1032[0]):   # K1024: residual guard (wall guards do not see the 0.400 s residual cap) (K1032S: also in a capped stage 2)
                _r24 = _k1024res()
                if _r24 >= 0:
                    _pl = _k1029late(li, _r24)   # K1029R
                    _p24 = _K1024S[0] + (_r24 - _K1024S[0]) / _K1024F[li]   # projected final residual on the unguarded profile
                    if not _K1022[0]:
                        if K1024R2 > 0 and (_k1029(2, _p24 > K1024R2 and _pl is not None and _pl > K1024R2, li) or (K1029X > 0 and _p24 > K1029X)):   # K1029X: an extreme projection trips at once   # emergency: past what stage 1 alone can hold (K1029: persistent)
                            _K1022[0] = _K1022[1] = True; _K1032[0] = 0   # K1032S: a residual stage 2 runs plain products
                        elif _p24 > K1024R:
                            _K1022[0] = True
                    elif K1024R3 > 0 and _k1029(3, _r24 + max(_p24 - _r24, (1.0 - _K1024F[li]) * _K1028[5] if _K1028[0] == 2 else 0.0) * _K1024Q[li] > K1024R3 and _pl is not None and _pl > K1024R3, li):   # stage 1 on, and its own projection still breaches (K1028: after a release, also at the trip's rate)
                        _K1022[1] = True; _K1032[0] = 0   # K1032S: a residual stage 2 runs plain products
                        if _K1032S[0] == 1:
                            _K1032S[0] = 3   # K1032S: the residual guard ended a capped stage 2
                        if _K1028[0] == 2:
                            _K1028[0] = 3   # K1028: latched
                    elif _K1032[0] and _K1022[1] and K1024R3 > 0 and _r24 + max(_p24 - _r24, (1.0 - _K1024F[li]) * _K1028[5] if _K1028[0] == 2 else 0.0) * _K1024Q[li] > K1024R3:   # K1032S: capped, the K1024R3 projection over K1024R3 goes plain at once
                        _K1032[0] = 0
                        if _K1032S[0] == 1:
                            _K1032S[0] = 3
            W = fnp.asarray(w0, dtype=f32)
            Wt = W.T
            gv = (fnp.sum(W * W * fnp.maximum(var, fnp.mean(var) * _c(SMETFLOOR))[:, None], axis=0) if SMET else fnp.sum(_k929ww(W), axis=0)) if PNMET else None
            last = li == depth - 1
            _d853 = None
            m = fnp.einsum("i,ia->a", mu, W)
            _hsA, _hsB, _hsU, _hsG, _hsS, _hsGm, _hsUm = Ay, By, old.U, Gy, Sy, Gm, Um   # K545: transport inputs (h-space right factors)
            CW = None   # K484
            thin = None   # K485
            # ---- transport: ONE product for the young tier's A and B, one thin one for G and d
            if nb:
                parts = ([Ay] if Ay is not None else []) + [By]
                Uo = None
                ncol = sum(int(q.shape[1]) for q in parts)
                if FOLDOT and EARLYAGE and old.U is not None and midt is None:   # K482: W^T U_old rides in the same product
                    Uo = old.U.shape[1]
                    parts = parts + [old.U]
                if FOLDCW and li > 0:   # K484: W^T C (= (C W)' since C is symmetric) rides in the same product
                    parts = parts + [C]
                thin = None
                if FOLDGS:   # K485: the thin G/S (and MM G/U) transports ride too, zero-padded to a multiple of 64 columns
                    thin = [Gy, Sy] + ([Gm, Um] if Gm is not None else [])
                    tot = sum(int(q.shape[1]) for q in parts) + sum(int(q.shape[1]) for q in thin)
                    pad = (-tot) % 64
                    parts = parts + thin + ([fnp.zeros((n, pad), dtype=f32)] if pad else [])
                _ton = n
                if TOFF > 0 and li > 0:   # K557
                    _onm = (a > _c(-TOFF)).astype(f32)
                    _non = int(float(fnp.sum(_onm)))
                    _ton = min(n, -(-_non // 64) * 64)
                _act = None
                _k978s = None   # K978
                _k980s = None   # K980
                if _ton < n or (K988U and TOFF > 0 and li > 0):   # K988U: build the cut sets even when TOFF keeps every input
                    _ai = fnp.nonzero(_onm > _c(0.5))[0]
                    _pd2 = _ton - _non
                    _off = fnp.nonzero(_onm < _c(0.5))[0]; _off = _off[fnp.argsort(-a[_off])]; _act = fnp.concatenate([_ai, _off[:_pd2]]) if _pd2 else _ai
                    if K791:   # K791: neuron -> position in _act (_ton = not active)
                        _apos = fnp.minimum(fnp.argsort(fnp.concatenate([_act, _off[_pd2:]])), _ton)
                    if K980 > 0 and K791 and K980 < TOFF:   # K980: the leg transport's own input set, padded to 64 by the largest-a neurons
                        _onl = (a > _c(-(K980D if (K980D > 0 and li >= K984L) else K980))).astype(f32); _nonl = int(float(fnp.sum(_onl)))
                        _tonl = min(_ton, -(-_nonl // 64) * 64)
                        if _tonl < _ton:
                            _ail = fnp.nonzero(_onl > _c(0.5))[0]; _pdl = _tonl - _nonl
                            _offl = fnp.nonzero(_onl < _c(0.5))[0]; _offl = _offl[fnp.argsort(-a[_offl])]
                            _acl = fnp.concatenate([_ail, _offl[:_pdl]]) if _pdl else _ail
                            _k980s = (_acl, fnp.minimum(fnp.argsort(fnp.concatenate([_acl, _offl[_pdl:]])), _tonl), _tonl)
                    if K978 > 0 and K791 and K978 < TOFF:   # K978: the read's own column set, padded to 64 by the largest-a neurons
                        _onr = (a > _c(-(K978D if (K978D > 0 and li >= K984L) else K978))).astype(f32); _nonr = int(float(fnp.sum(_onr)))
                        _tonr = min(_ton, -(-_nonr // 64) * 64)
                        if _tonr < _ton:
                            _air = fnp.nonzero(_onr > _c(0.5))[0]; _pdr = _tonr - _nonr
                            _offr = fnp.nonzero(_onr < _c(0.5))[0]; _offr = _offr[fnp.argsort(-a[_offr])]
                            _acr = fnp.concatenate([_air, _offr[:_pdr]]) if _pdr else _air
                            _k978s = (_acr, fnp.minimum(fnp.argsort(fnp.concatenate([_acr, _offr[_pdr:]])), _tonr), _tonr)
                _k999e = False
                _k558 = TOUT > 0 and li > 0 and FOLDCW and FOLDGS
                if _k558:   # K558: C (and U, MM) first with full rows; the legs only on the rows this layer can use
                    _tp = lambda X: (mm2(_gatc(Wt, _apos, _ton), _gatr(X, _apos, _ton), LEVY) if K791 else mm2(Wt[:, _act], X[_act], LEVY)) if _act is not None else mm2(Wt, X, LEVY)
                    _k999e = bool(K999E and K999C and K791 and _act is not None and _ton < n)   # K999E
                    _nC = _ton if _k999e else n
                    _Wg = _gatc(Wt, _apos, _ton) if _k999e else None   # K999E: W'[:, act] once for _TF, the cheap variance and K999D
                    _fp = [_gatc(C, _apos, _ton) if _k999e else C] + ([old.U] if Uo is not None else []) + ([Gm, Um] if Gm is not None else [])
                    _fw = sum(int(q.shape[1]) for q in _fp)
                    _fq = (-_fw) % 64
                    _TF = (lambda X: mm2(_Wg, _gatr(X, _apos, _ton), LEVY) if _k999e else _tp(X))(fnp.concatenate(_fp + ([fnp.zeros((n, _fq), dtype=f32)] if _fq else []), axis=1))   # C, U, MM: ONE full-row product
                    CW = fnp.transpose(_TF[:, :_nC])
                    _vc = fnp.sum(CW * (_gatr(W, _apos, _ton) if _k999e else W), axis=0)
                    _an = m / fnp.sqrt(fnp.maximum(_vc, _c(1e-12)))
                    _kr = ((fnp.abs(_an) < _c(2.75)) if last else (_an > _c(-TOUT))).astype(f32)
                    _nr = int(float(fnp.sum(_kr)))
                    _nrp = min(n, -(-_nr // 64) * 64)
                    _lg = ([Ay] if Ay is not None else []) + [By, Gy, Sy]
                    _lw = sum(int(q.shape[1]) for q in _lg)
                    _lp = (-_lw) % 64
                    if K953RT and _nrp < n:   # K953: rows to a multiple of 96 when a rank-40 root then pays
                        _nrp = _k953rows(_nr, _nrp, n, _ton if _act is not None else n, _lw + _lp, LEVY, K953RT, 'transport')
                    _k823 = bool(K823 and K791 and _act is not None)
                    _aposL, _tonL = (_k980s[1], _k980s[2]) if (_k823 and _k980s is not None) else (_apos if _k823 else None, _ton)   # K980
                    if _k823:   # K823: the legs scattered straight onto the active rows of one operand (the full concatenation is never formed)
                        _Z823 = fnp.zeros((_tonL + 1, _lw + _lp), dtype=f32)
                        _c823 = 0
                        _v823 = fnp.split(_Z823, _cum825([int(_q.shape[1]) for _q in _lg]), axis=1) if K825 else None   # K825 (the pad columns stay in the last view's tail)
                        for _i823, _q in enumerate(_lg):
                            _w = int(_q.shape[1])
                            fnp.put_along_axis(_v823[_i823][:, :_w] if (K825 and _i823 == len(_lg) - 1 and _lp) else (_v823[_i823] if K825 else _Z823[:, _c823:_c823 + _w]), _pv(_aposL, 0), _q, axis=0)
                            _c823 += _w
                        _Lg, _L = _Z823[:_tonL], None
                    else:
                        _L = fnp.concatenate(_lg + ([fnp.zeros((n, _lp), dtype=f32)] if _lp else []), axis=1)
                    if _nrp < n:
                        _ri = fnp.nonzero(_kr > _c(0.5))[0]
                        _fr = fnp.nonzero(_kr < _c(0.5))[0]; _fr = _fr[fnp.argsort(fnp.abs(_an)[_fr])]
                        _p3 = _nrp - _nr
                        _rw = fnp.concatenate([_ri, _fr[:_p3]]) if _p3 else _ri
                        _ps = fnp.minimum(fnp.argsort(fnp.concatenate([_rw, _fr[_p3:]])), _nrp)
                        if K791:   # K791: rows _rw of W', active columns, the active legs and the re-expansion as scatters
                            _Wr = _gatr(Wt, _ps, _nrp)
                            _TL = mm2(_gatc(_Wr, _aposL, _tonL) if _k823 else _gatc(_Wr, _apos, _ton), _Lg if _k823 else _gatr(_L, _apos, _ton), LEVY) if _act is not None else mm2(_Wr, _L, LEVY)
                            _TL = _scatr(_TL, _rw, n)
                        else:
                            _Wr = Wt[_rw]
                            _TL = mm2(_Wr[:, _act], _L[_act], LEVY) if _act is not None else mm2(_Wr, _L, LEVY)
                            _TL = fnp.concatenate([_TL, fnp.zeros((1, int(_TL.shape[1])), dtype=f32)], axis=0)[_ps]
                        _kf = (fnp.argsort(fnp.concatenate([_rw, _fr[_p3:]])) < _nrp).astype(f32)
                    else:
                        _TL = mm2(_gatc(Wt, _aposL, _tonL), _Lg, LEVY) if _k823 else _tp(_L)
                        _kf = None
                    na = int(Ay.shape[1]) if Ay is not None else 0
                    _Wh = Wt[:, hids[-1]] if hids[-1] is not None else Wt   # K570: the newest block's A = W' on its hubs
                    _Wn = _Wh * _kf[:, None] if _kf is not None else _Wh
                    Az = fnp.concatenate([_TL[:, :na], _Wn], axis=1) if na else _Wn
                    _bw = sum(wids)
                    Bz = _TL[:, na:na + _bw]
                    wgs = int(Gy.shape[1]) + int(Sy.shape[1])
                    GS = _TL[:, na + _bw:na + _bw + wgs]
                    Gz = GS[:, :nb * rg]
                    Sz = GS[:, nb * rg:]
                    if Uo is not None:
                        UoT = _TF[:, _nC:_nC + Uo]
                    if Gm is not None:
                        _o2 = _nC + (Uo if Uo is not None else 0)
                        GU = _TF[:, _o2:_o2 + int(Gm.shape[1]) + int(Um.shape[1])]
                elif _act is not None:
                    T = mm2(Wt[:, _act], fnp.concatenate(parts, axis=1)[_act], LEVY)
                else:
                    T = mm2(Wt, fnp.concatenate(parts, axis=1), LEVY) if len(parts) > 1 else mm2(Wt, parts[0], LEVY)
                oc = ncol
                if _k558:
                    pass
                elif Uo is not None:
                    UoT = T[:, oc:oc + Uo]
                    oc += Uo
                if FOLDCW and li > 0 and not _k558:
                    CW = fnp.transpose(T[:, oc:oc + n])
                    oc += n
                if _k558:
                    pass
                elif thin is not None:
                    wgs = int(Gy.shape[1]) + int(Sy.shape[1])
                    GS = T[:, oc:oc + wgs]
                    oc += wgs
                    if Gm is not None:
                        GU = T[:, oc:oc + int(Gm.shape[1]) + int(Um.shape[1])]
                else:
                    GS = Wt @ fnp.concatenate([Gy, Sy], axis=1)
                if not _k558:
                    Gz = GS[:, :nb * rg]
                    Sz = GS[:, nb * rg:]
                    o = 0
                    if Ay is not None:
                        na = Ay.shape[1]
                        Az = fnp.concatenate([T[:, :na], Wt[:, hids[-1]] if hids[-1] is not None else Wt], axis=1)
                        o = na
                    else:
                        Az = Wt[:, hids[-1]] if hids[-1] is not None else Wt
                    Bz = T[:, o:o + sum(wids)]
            if Gm is not None:
                if not (nb and thin is not None):
                    GU = Wt @ fnp.concatenate([Gm, Um], axis=1)
                Gm = GU[:, :Gm.shape[1]]
                Um = GU[:, Gm.shape[1]:]
            if midt is not None:
                midt.transport(Wt)
            if nb and Uo is not None:
                old.transport_pre(UoT)
            else:
                old.transport(Wt, noqr=bool(NOQRTAIL) and li >= depth - NOAGE and not LATER)
            _k972Ay = Ay if (K972 and nb) else None   # K972: older blocks' h-space legs one layer back
            _h972 = _e972 = None
            # ---- aging: the oldest young block moves on (middle tier if any, else old)
            if LATER and li == depth - NOAGE:   # K434
                old.truncate(LATER)
            if PROJAGE and nb > young + PROJKEEP and not last and li >= depth - NOAGE and old.U is not None:   # K433
                _k0, _p0 = wids[0], hpos[0]
                Vn = fnp.concatenate([_scolx(Az[:, :_k0], _p0, hids[0], n), _scolx(Bz[:, :_k0], _p0, hids[0], n), Gz[:, :rg], Sz[:, :ns]], axis=1)
                meta = (fnp.reshape(_scolx(Hy[0], _p0, hids[0], n), (1, rg, n)), fnp.reshape(_scolx(Ky[0], _p0, hids[0], n), (1, ns, n)), _svec(aly[:_k0], _p0), _svec(bey[:_k0], _p0), _svec(dey[:_k0], _p0))
                Az = Az[:, _k0:]
                Bz = Bz[:, _k0:]
                Gz = Gz[:, rg:]
                Sz = Sz[:, ns:]
                Hy = Hy[1:]
                Ky = Ky[1:]
                if K1011 and midt is None and w3y is not None:   # K1011: the aging block's star weights travel with its meta
                    old._stn = (_svec(w3y[:_k0], _p0), _svec(g2y[:_k0], _p0), _svec(g3y[:_k0], _p0))
                aly, bey, dey, w3y, g2y, g3y = aly[_k0:], bey[_k0:], dey[_k0:], w3y[_k0:], g2y[_k0:], g3y[_k0:]
                g4y = g4y[_k0:] if K972 else None
                wids, hids, hpos, abir = wids[1:], hids[1:], hpos[1:], abir[1:]
                nb -= 1
                old.absorb_proj(meta, Vn)
            young_l = YEARLY if (YEARLY and li < YSWITCH) else young   # K436: shorter young window in early layers
            if nb > young_l and not last and li < depth - NOAGE:
                _k0, _p0 = wids[0], hpos[0]
                Vn = fnp.concatenate([_scolx(Az[:, :_k0], _p0, hids[0], n), _scolx(Bz[:, :_k0], _p0, hids[0], n), Gz[:, :rg], Sz[:, :ns]], axis=1)
                meta = (fnp.reshape(_scolx(Hy[0], _p0, hids[0], n), (1, rg, n)), fnp.reshape(_scolx(Ky[0], _p0, hids[0], n), (1, ns, n)), _svec(aly[:_k0], _p0), _svec(bey[:_k0], _p0), _svec(dey[:_k0], _p0))
                Az = Az[:, _k0:]
                Bz = Bz[:, _k0:]
                Gz = Gz[:, rg:]
                Sz = Sz[:, ns:]
                Hy = Hy[1:]
                Ky = Ky[1:]
                if K1011 and midt is None and w3y is not None:   # K1011: the aging block's star weights travel with its meta
                    old._stn = (_svec(w3y[:_k0], _p0), _svec(g2y[:_k0], _p0), _svec(g3y[:_k0], _p0))
                aly, bey, dey, w3y, g2y, g3y = aly[_k0:], bey[_k0:], dey[_k0:], w3y[_k0:], g2y[_k0:], g3y[_k0:]
                g4y = g4y[_k0:] if K972 else None
                wids, hids, hpos, abir = wids[1:], hids[1:], hpos[1:], abir[1:]
                nb -= 1
                if midt is None:
                    old.absorb(meta, Vn=Vn)
                else:
                    if midt.nblk >= MID:
                        Cblk, mmeta = midt.pop()
                        old.absorb(mmeta, fac=(midt.U, Cblk))
                    midt.absorb(meta, Vn=Vn)
            if midt is not None:
                midt.settle()
            old.settle()
            # ---- covariance
            if CW is None and li > 0:
                CW = mm(C, W)
            EzP = None
            if MERGESY and SYMB == 1 and not SYMMM and not last and li > 0 and dg is not None:   # K488: Cz and Ez in one call
                EzP = None   # K669E: Ez is diagonal only, so Cz takes the plain symmetric sandwich
            if last:
                v = fnp.sum(CW * (_gatr(W, _apos, _ton) if _k999e else W), axis=0)
                Cz = None
            else:
                Cz = (_k999d(_Wg if _k999e else Wt, CW, _an, _apos if (K791 and K999C and _act is not None and _ton < n and not _k999e) else None, _ton, n, _vc if _k999e else None) if (K999D and li > 0 and _k558 and EzP is None and not SYMMM and SYMB and CW is not None) else None)
                if Cz is None:
                  Cz = (_symmm(Wt, W) if li == 0 else _symmm(Wt, mm(C, W))) if SYMMM else ((_symb(Wt, W) if li == 0 else ((_symb(_Wg if _k999e else _gatc(Wt, _apos, _ton), CW if _k999e else _gatr(CW, _apos, _ton)) if (K999C and K791 and _act is not None and _ton < n) else _symb(Wt, CW)) if EzP is None else EzP[0])) if SYMB else (fnp.einsum('ia,ib->ab', W, W) if li == 0 else mm(Wt, mm(C, W))))   # C = I at the input
                v = fnp.diag(Cz)
            v = fnp.maximum(v, _c(1e-12))
            if _kv(K546VK20, li):   # K1020: per-layer relative scale of the kink-row pre-activation variance
                _kk20 = (fnp.abs(m / fnp.sqrt(v)) <= _c(2.75)).astype(f32)
                v = v * (_c(1.0) + _kk20 * _c(_kv(K546VK20, li)))
            s = fnp.sqrt(v)
            a = m / s
            _aa = a * a if K813 else None
            _K929L.clear()   # K929: this layer's shared values
            if _aa is not None:
                _K929L['aa'] = ((a,), _aa)
            phi = fnp.exp((_aa if K813 else a * a) * _c(-0.5)) * _c(_ISQ2PI)
            Phi = _k929f32(flops.stats.norm.cdf(a))   # K929
            w = _wick(m, s, a, phi, Phi, _aa)
            # ---- kappa4 input core: lam C_z + W' diag(e) W, metric gamma I
            has4 = dg is not None
            if has4:
                e = dg - var * _c(lam)
                if mmb:
                    e = e - mu_h * mu_h * _c(mmb)
                if last:
                    dcz = v * _c(lam) + fnp.sum(_k929ww(W) * e[:, None], axis=0)
                    if mmb:
                        dcz = dcz + m * m * _c(mmb)
                else:
                    Ez = fnp.diag(fnp.sum(_k929ww(W) * e[:, None], axis=0))   # K669E: W' diag(e) W off-diagonal dropped (4 nets x0.9978); its diagonal is exact
                    corez = Cz * _c(lam) + Ez
                    if mmb:
                        corez = corez + fnp.outer(m, m) * _c(mmb)
                    if LAMV:   # K430: per-neuron regen lambda by z-space variance, off-diagonal only (diagonal stays exact)
                        vr = v / fnp.mean(v) - _c(1.0)
                        corez = corez + (Cz * OFF) * ((vr[:, None] + vr[None, :]) * _c(0.5 * LAMV * lam))
                    dcz = fnp.diag(corez)
                k4 = dcz * (gv if PNMET else _c(g))
                _K859S['k4c'] = k4   # K859 capture
            else:
                k4 = fnp.zeros(n, dtype=f32)
            # ---- reads
            k3 = fnp.zeros(n, dtype=f32)
            kst = None   # K537
            kst2 = None   # K541
            s21 = None if last else fnp.zeros((n, n), dtype=f32)
            XS, YS = [], []   # K486
            XSX, YSX, XNEW = [], [], None   # K545
            _k555 = None   # K555: far-row aggregate inputs (XSX, YSX, lbn, bsn, lan, not-formed mask)
            kcc = None   # K545
            if nb:
                Xy = _rxstack(Gz, Hy, rg)
                Yy = _rxstack(Sz, Ky, ns)
                d3, LB, LA, AA, AB, T1y, T2y = _slices(Az, Bz, Xy, Yy, aly, bey, dey, not last,
                                                       gh=(Gz, Hy, Sz, Ky, True) if (not last and FOLDRD) else None)
                if _F617 and _kf is not None:   # K617: rows outside the young transport (a < -TOUT; last |a| > TOUT) get the young diagonal kappa3
                    _T0 = _c(2.75 if last else TOUT)                       # as s^3 x the mean standardized d3 of the kept rows just inside the threshold (same sign of a)
                    _out = (_c(1.0) - _kf) * (_k929abs(a) < _c(_F617)).astype(f32)
                    _rin = _kf * (_k929abs(a) > _T0 - _c(0.5)).astype(f32) * (_k929abs(a) < _T0).astype(f32)
                    _s3 = _k929s3(s); _z3 = d3 / _s3
                    _c617 = []   # K813: the sign masks, their row sums and _out * _pm, shared with the K617K loop below
                    for _sg in (_c(1.0), _c(-1.0)):
                        _pm = (a * _sg > _c(0.0)).astype(f32)
                        _rr = _rin * _pm; _nr = fnp.sum(_rr)
                        _nrf = float(_nr)
                        _op = _out * _pm if (K813 and _nrf > 0) else None
                        _c617.append((_pm, _rr, _nr, _nrf, _op))
                        if _nrf > 0:
                            d3 = d3 + (_op if K813 else _out * _pm) * _s3 * (fnp.sum(_z3 * _rr) / _nr) * _c(_G617)
                if K784ST and STARC and ST2C and ST3C:   # K784: Bz*Bz once; kst2's two star terms as one weighted row sum (exact)
                    _BBz = Bz * Bz
                    kst = (AB * _BBz) @ (w3y * _c(4.0 * _kv(K546STARC, li)))   # K537
                    kst2 = fnp.sum(AA * (_BBz * (g2y * _c(6.0 * _kv(K546ST2C, li))) + AB * (g3y * _c(4.0 * _kv(K546ST3C, li)))), axis=1)
                elif STARC:
                    kst = ((AB * Bz) * Bz) @ (w3y * _c(4.0 * _kv(K546STARC, li)))   # K537
                if (ST2C or ST3C) and not (K784ST and STARC and ST2C and ST3C):   # K541
                    kst2 = fnp.zeros(n, dtype=f32)
                    if ST2C:
                        kst2 = kst2 + (AA * (Bz * Bz)) @ (g2y * _c(6.0 * _kv(K546ST2C, li)))
                    if ST3C:
                        kst2 = kst2 + (AA * AB) @ (g3y * _c(4.0 * _kv(K546ST3C, li)))
                if _F617 and _K617K and _kf is not None:   # K617K: the same fill for the young kappa4 diagonal terms (star, st2, st3)
                    _v2 = _k929vv(v)
                    for _i617, _sg in enumerate((_c(1.0), _c(-1.0))):
                        if K813:
                            _pm, _rr, _nr, _nrf, _op = _c617[_i617]
                        else:
                            _pm = (a * _sg > _c(0.0)).astype(f32)
                            _rr = _rin * _pm; _nr = fnp.sum(_rr); _nrf = float(_nr)
                        if _nrf > 0:
                            _opv = _op * _v2 if K813 else None
                            if STARC:
                                kst = kst + (_opv if K813 else _out * _pm * _v2) * (fnp.sum(kst / _v2 * _rr) / _nr) * _c(_K617K)
                            if ST2C or ST3C:
                                kst2 = kst2 + (_opv if K813 else _out * _pm * _v2) * (fnp.sum(kst2 / _v2 * _rr) / _nr) * _c(_K617K)
                k3 = k3 + d3
                _K859S['k3y'] = k3   # K859 capture
                if not last:
                    if K908 and STARC and K908L0 <= li <= K908L1:   # K908 (10-12): young kappa4 star families' (3,1) slice FOLDED into the (2,1) read's
                        # left factors (same right factors Bz / Az; no new product); Wick row factor w3/(3 w2) = -a/(3 s) turns its s21 slot into the k31 term
                        _lam8 = (-a / (_c(3.0) * s)) * _c(K908 * _kv(K546K908, li))   # K1012: per-layer fold weight
                        _w3s = w3y * _c(_kv(K546STARC, li)); _g2s = g2y * _c(_kv(K546ST2C, li)); _g3s = g3y * _c(_kv(K546ST3C, li))
                        _AB2 = AB * Bz; _A2B = AA * Bz
                        LB = LB + _lam8[:, None] * (_AB2 * (_w3s * _c(3.0)) + _A2B * (_g2s * _c(3.0)) + (AA * Az) * _g3s)
                        LA = LA + _lam8[:, None] * ((Bz * Bz * Bz) * _w3s + _AB2 * (_g2s * _c(3.0)) + _A2B * (_g3s * _c(3.0)))
                    yr = 0   # K471: (2,1) read of the newest yr young blocks only (0 = all)
                    if yr and nb > yr:
                        c0 = (nb - yr) * n
                        LBr, LAr, Bzr, Azr = LB[:, c0:], LA[:, c0:], Bz[:, c0:], Az[:, c0:]
                    else:
                        LBr, LAr, Bzr, Azr = LB, LA, Bz, Az
                    if FOLDRD:   # K486: every (2,1) read term is one factor pair of ONE product
                        t3 = _c(1.0 / 3.0)
                        _t1 = (T1y if T1y is not None else _rahxl(AA, Hy)) * t3   # K777: computed once in _slices
                        _t2 = (T2y if T2y is not None else _rahxl(AB, Ky)) * t3
                        XS += [LBr, LAr, _t1, _t2]
                        YS += [Bzr, Azr, Gz, Sz]
                        if XROUTE:   # K545
                            _na = sum(wids[:-1])
                            if _na:
                                if RON589 > 0:   # K589: older blocks' hubs always on at birth (a > RON589) leave the (2,1) read (K576's on-mask, ragged)
                                    if K786:   # K786: each older block's read hubs are a prefix; pad with the first always-on columns (= _keep64's set)
                                        _sel, _o = [], 0
                                        for _b in range(len(abir) - 1):
                                            _sel.append([_o, _oncnt(abir[_b], RON589) if K788 else int(float(fnp.sum((abir[_b] < _c(RON589)).astype(f32)))), int(wids[_b])]); _o += int(wids[_b])
                                        _pad = (-sum(q[1] for q in _sel)) % 64
                                        for q in _sel:
                                            _ad = min(_pad, q[2] - q[1]); q[1] += _ad; _pad -= _ad
                                        _bd = sorted({x for q in _sel for x in (q[0], q[0] + q[1], q[0] + q[2])} - {0, _na})   # K787: ONE free split per array, ONE concat per side
                                        _ed = [0] + _bd + [_na]
                                        _rd = [i for i in range(len(_ed) - 1) if any(q[1] > 0 and _ed[i] == q[0] and _ed[i + 1] == q[0] + q[1] for q in _sel)]
                                        _sp = lambda X: [X] if not _bd else fnp.split(X, _bd, axis=1)
                                        if K788 and _bd:   # K788: split the full arrays at the same boundaries plus _na; the tail part is unused
                                            _p1, _p2, _p3 = fnp.split(LBr, _bd + [_na], axis=1), fnp.split(LAr, _bd + [_na], axis=1), fnp.split(_hsB, _bd + [_na], axis=1)
                                            _p4 = fnp.split(_hsA, _bd, axis=1)
                                        else:
                                            _p1, _p2, _p3, _p4 = _sp(LBr[:, :_na]), _sp(LAr[:, :_na]), _sp(_hsB[:, :_na]), _sp(_hsA)
                                        XSX += [fnp.concatenate([_p1[i] for i in _rd] + [_p2[i] for i in _rd], axis=1)]
                                        YSX += [fnp.concatenate([_p3[i] for i in _rd] + [_p4[i] for i in _rd], axis=1)]
                                    else:
                                        _kc = _keep64(fnp.concatenate(abir[:-1]) < _c(RON589), fnp.concatenate(abir[:-1]))
                                        XSX += [LBr[:, :_na][:, _kc], LAr[:, :_na][:, _kc]]
                                        YSX += [_hsB[:, :_na][:, _kc], _hsA[:, _kc]]
                                else:
                                    XSX += [LBr[:, :_na], LAr[:, :_na]]
                                    YSX += [_hsB[:, :_na], _hsA]
                            XSX += [_t1, _t2]
                            YSX += [_hsG, _hsS]
                            if RON589 > 0:   # K589: the newest block's B piece keeps its kept hubs; its identity-paired A piece is masked
                                _mn = (abir[-1] < _c(RON589))
                                _kn = _keep64(_mn, abir[-1])
                                XNEW = (LBr[:, _na:][:, _kn], _hsB[:, _na:][:, _kn], LAr[:, _na:] * _mn.astype(f32))
                            else:
                                XNEW = (LBr[:, _na:], _hsB[:, _na:], LAr[:, _na:])
                    else:
                        s21 = s21 + mm(fnp.concatenate([LBr, LAr], axis=1),
                                       fnp.concatenate([Bzr, Azr], axis=1).T, LEVREAD or None)
                        s21 = s21 + (_ahx(AA, Gz, Hy) + _ahx(AB, Sz, Ky)) * _c(1.0 / 3.0)
            _K1011C[1] = None
            if K1011:   # K1011: this layer's star scales for the old tier's reads
                _f11 = bool(K1011F and STARC and not last and K908 and K908L0 <= li <= K908L1)
                _l11 = ((-a / (_c(3.0) * s)) * _c(K908 * K1011F)) if _f11 else None   # the young K908 row factor (X999 form: no depth profile)
                _w11 = (_kv(K546STARC, li), _kv(K546ST2C, li), _kv(K546ST3C, li)) if _f11 else None
                _o11 = K1011D * _kv(K546OSTAR, li)   # K1011: per-layer old-star scale (a knob family)
                _d11 = ((4.0 * _kv(K546STARC, li) * _o11, 6.0 * _kv(K546ST2C, li) * _o11 * ST2C, 4.0 * _kv(K546ST3C, li) * _o11 * ST3C)
                        if (_o11 and STARC) else None)
                _K1011C[0] = (_l11, _w11, _d11)
            else:
                _K1011C[0] = None
            for tier in ((midt, old) if midt is not None else (old,)):
                if tier.U is not None and tier.Ca.shape[1]:
                    if FOLDRD and not last:
                        _lz = bool(KINKR > 0 and XROUTE and XNEW is not None)   # K555: Lr stays a factor pair
                        d3, xo, yo = tier.read_f(_lz, rows=_rowset(_k929abs(a) < _c(K600), n, _k929abs(a)) if K600 > 0 else None)
                        _xo = [((q[0], q[1], _c(_kv(K546OLDS, li))) + tuple(q[2:])) if isinstance(q, tuple) else (_Cpt(q.a * _c(_kv(K546OLDS, li)), q.pos, q.idx) if isinstance(q, _Cpt) else q * _c(_kv(K546OLDS, li))) for q in xo]
                        if not _lz:
                            XS += _xo
                            YS += yo
                        _m789 = bool(K789 and _lz and XROUTE and len(yo) == 4 and isinstance(_xo[0], tuple) and isinstance(_xo[1], tuple))
                        if _m789:   # K789: one U-wide piece for both old pairs
                            _xo = [_Lz2(_xo[0], _xo[1])] + _xo[2:]
                        if XROUTE:   # K545
                            _GSh = _hsU @ fnp.concatenate([tier.Cg, tier.Cs], axis=1)
                            XSX += _xo
                            YSX += ([_hsU, _hsU[:, :GRADR]] if len(yo) == 4 and not _m789 else [_hsU]) + [_GSh[:, :tier.Cg.shape[1]], _GSh[:, tier.Cg.shape[1]:]]   # K669R
                        k3 = k3 + d3 * _c(_kv(K546OLDS, li))
                        _K859S['k3yo'] = k3   # K859 capture
                        continue
                    d3, s21a, s21b = tier.read(not last, rows=_rowset(_k929abs(a) < _c(K600), n, _k929abs(a)) if K600 > 0 else None)
                    k3 = k3 + d3 * _c(_kv(K546OLDS, li))
                    _K859S['k3yo'] = k3   # K859 capture
                    s21a = s21a * _c(_kv(K546OLDS, li)) if s21a is not None else s21a
                    s21b = s21b * _c(_kv(K546OLDS, li)) if s21b is not None else s21b
                    if not last:
                        s21 = s21 + s21a + s21b
            if K1011 and _K1011C[1] is not None:   # K1011: the aged blocks' diagonal star sums join the young ones
                kst = _K1011C[1][0] if kst is None else kst + _K1011C[1][0]
                kst2 = _K1011C[1][1] if kst2 is None else kst2 + _K1011C[1][1]
                _K1011C[1] = None
            if Gm is not None:
                GUm = Gm * Um
                k3 = k3 + fnp.sum(GUm * Um, axis=1)
                if not last:
                    if FOLDRD:
                        _mm2 = [GUm * _c(2.0 / 3.0), (Um * Um) * _c(1.0 / 3.0)]
                        XS += _mm2
                        YS += [Um, Gm]
                        if XROUTE:   # K545
                            XSX += _mm2
                            YSX += [_hsUm, _hsGm]
                    else:
                        s21 = s21 + (GUm @ Um.T * _c(2.0) + (Um * Um) @ Gm.T) * _c(1.0 / 3.0)
            if not last and FOLDRD and XS:
                kt = sum(int(q.shape[1]) for q in XS)
                pad = (-kt) % 64
                if pad:
                    _zp = fnp.zeros((n, pad), dtype=f32)   # K929: one zero pad for both sides (each is only read)
                    XS.append(_zp)
                    YS.append(_zp)
                if XROUTE and XNEW is not None:   # K545
                    kt2 = sum(int(q.p[1].shape[0]) if isinstance(q, _Lz2) else (int(q[1].shape[0]) if isinstance(q, tuple) else int((q.a if isinstance(q, _Cpt) else q).shape[1])) for q in XSX)   # K555: lazy pieces are r wide
                    pad2 = (-kt2) % 64
                    if pad2:
                        _zp2 = fnp.zeros((n, pad2), dtype=f32)   # K929: one zero pad for both sides (each is only read)
                        XSX.append(_zp2)
                        YSX.append(_zp2)
                    _full = lambda q: q.full() if isinstance(q, _Lz2) else (mm(q[0][q[3]], q[1].T) * q[2] if len(q) == 5 else mm(q[0], q[1].T) * q[2]) if isinstance(q, tuple) else (q.a[q.pos] if isinstance(q, _Cpt) else q)   # K555: a lazy (LBA, CBA, scale) piece
                    _lbn, _bsn, _lan = XNEW
                    _u703 = bool(K703U and hids[-1] is not None)   # K703: hub-width -> n columns, then the read's rows
                    _lanR = _scolx(_lan, hpos[-1], hids[-1], n) if _u703 else _lan
                    _u703k = _u703 and TDEAD != TOFF   # K3CC remap only when the sets differ (a [:, _ac] gather changes the sum order)
                    if _k978s is not None:   # K978: the read below uses the tighter input-column set (nothing after the read uses these)
                        _act, _apos, _ton = _k978s
                    _nkp = n
                    if KINKR > 0:   # K555
                        _kr982 = KINKR if (K982 <= 0 or li < K982L) else K982   # K982
                        _far = fnp.maximum((_k929abs(a) >= _c(_kr982)).astype(f32), (a >= _c(K979)).astype(f32)) if K979 > 0 else (_k929abs(a) >= _c(_kr982)).astype(f32)   # K979, K982
                        _nf = int(float(fnp.sum(_far)))
                        _nkp = min(n, -(-(n - _nf) // 64) * 64)
                        if K983 > 0 and li >= K982L:   # K983
                            _nkp = min(n, max(_nkp, K983))
                        if K953RK and _nkp < n and K791 and K808 and K824:   # K953: kink rows to a multiple of 96 when a root then pays
                            _nkp = _k953rows(n - _nf, _nkp, n, sum(_xw824(q) for q in list(XSX) + [_lbn]),
                                             _ton if (K560 and nb and _act is not None) else n, LEVREAD or LEV, K953RK, 'read')
                    if _nkp < n:   # K555: only the kink rows (plus padding) of the read are formed
                        _ki = fnp.nonzero(_far < _c(0.5))[0]
                        _fi = fnp.nonzero(_far > _c(0.5))[0]; _fi = _fi[fnp.argsort(_k929abs(a)[_fi])]
                        _pd = _nkp - (n - _nf)
                        _kid = fnp.concatenate([_ki, _fi[:_pd]]) if _pd else _ki
                        _pos = fnp.minimum(fnp.argsort(fnp.concatenate([_kid, _fi[_pd:]])), _nkp)
                        _YSXc = None if (K819 and K791 and K808) else fnp.concatenate(YSX, axis=1)   # K819: dead on the K808 path
                        _ac = _act if (K560 and nb and _act is not None) else None   # K560: columns of always-off inputs are not formed
                        if K791 and K808:   # K808: the newest block's B-leg read Lb Bs' rides in the (2,1) read as extra inner columns
                            if K824:   # K824: both operands of the read built by scatters / out= writes into one buffer each
                                _ql = XSX + [_lbn]
                                _ws = [_xw824(q) for q in _ql]
                                _Za = fnp.zeros((_nkp + 1, sum(_ws)), dtype=f32)
                                if K825:   # K825: one split per row range instead of one slice per piece
                                    _np = any(isinstance(q, (tuple, _Lz2)) for q in _ql)
                                    _vf = fnp.split(_Za, _cum825(_ws), axis=1)
                                    _vt = fnp.split(_Za[:_nkp], _cum825(_ws), axis=1) if _np else [None] * len(_ql)
                                _c824 = 0
                                for i, q in enumerate(_ql):
                                    _c824 = _kgat2_into(q, _pos, _nkp, _Za, _c824, *((_vf[i], _vt[i]) if K825 else (None, None)))
                                Xold = mm2(_Za[:_nkp], (_scat824(list(YSX) + [_bsn], _apos, _ton) if _ac is not None
                                                        else fnp.concatenate(list(YSX) + [_bsn], axis=1)).T, LEVREAD or None)
                            else:
                                _YSXb = fnp.concatenate(list(YSX) + [_bsn], axis=1)
                                Xold = mm2(fnp.concatenate([_kgat2(q, _pos, _nkp) for q in XSX] + [_gatr(_lbn, _pos, _nkp)], axis=1),
                                           (_gatr(_YSXb, _apos, _ton) if _ac is not None else _YSXb).T, LEVREAD or None)
                        elif K791:
                            Xold = mm2(fnp.concatenate([_kgat2(q, _pos, _nkp) for q in XSX], axis=1),
                                       (_gatr(_YSXc, _apos, _ton) if _ac is not None else _YSXc).T, LEVREAD or None)
                        else:
                            Xold = mm2(fnp.concatenate([_kgat(q, _kid) for q in XSX], axis=1),
                                       (_YSXc[_ac] if _ac is not None else _YSXc).T, LEVREAD or None)
                        _zr = None if K791 else fnp.zeros((1, n), dtype=f32)   # K929: only the non-K791 paths read it
                        if K791:   # K791: the s21 inputs gathered and its kink rows re-expanded by scatters
                            _gk = lambda X: _gatr(X, _pos, _nkp)
                            if K808 and _ac is not None:
                                _s21k = mm(Xold + (_gk(_lan) if (hids[-1] is not None and not _u703) else _gatc(_gk(_lanR), _apos, _ton)), _gatr(W, _apos, _ton))
                            elif K808:
                                _s21k = mm(Xold + _gk(_lanR), W)
                            elif _ac is not None:
                                _s21k = mm(Xold + mm(_gk(_lbn), _gatr(_bsn, _apos, _ton).T) + (_gk(_lan) if (hids[-1] is not None and not _u703) else _gatc(_gk(_lanR), _apos, _ton)), _gatr(W, _apos, _ton))
                            else:
                                _s21k = mm(Xold + mm(_gk(_lbn), _bsn.T) + _gk(_lanR), W)
                            s21 = _scatr(_s21k, _kid, n)
                        elif _ac is not None:
                            s21 = fnp.concatenate([mm(Xold + mm(_lbn[_kid], _bsn[_ac].T) + (_lan[_kid] if (hids[-1] is not None and not _u703) else _lanR[_kid][:, _ac]), W[_ac]), _zr], axis=0)[_pos]
                        else:
                            s21 = fnp.concatenate([mm(Xold + mm(_lbn[_kid], _bsn.T) + _lanR[_kid], W), _zr], axis=0)[_pos]
                        _k555 = (list(XSX), list(YSX), _lbn, _bsn, _lan, (fnp.argsort(fnp.concatenate([_kid, _fi[_pd:]])) >= _nkp).astype(f32), hids[-1], hpos[-1])
                        if K3CC and li >= 2 and w11p is not None:
                            _rt = w21p / fnp.maximum(w11p, _c(1e-30)) * (w11p > _c(1e-30)).astype(f32)
                            _Bn = Bz[:, sum(wids[:-1]):]   # K570: the newest block's columns = its hubs (= _ac)
                            _Bn = _scolx(_Bn, hpos[-1], hids[-1], n) if _u703k else _Bn   # K703
                            if _ac is not None and K791:
                                _Bk = _gatr(_Bn, _pos, _nkp)
                                _kk = fnp.sum((_gatc(_gatr(Wt, _pos, _nkp), _apos, _ton) * (_Bk if (hids[-1] is not None and not _u703k) else _gatc(_Bk, _apos, _ton))) * Xold * _rt[_ac], axis=1) * _c(12.0 * _kv(K546K3CC, li))
                            elif _ac is not None:
                                _kk = fnp.sum((Wt[_kid][:, _ac] * (_Bn[_kid] if (hids[-1] is not None and not _u703k) else _Bn[_kid][:, _ac])) * Xold * _rt[_ac], axis=1) * _c(12.0 * _kv(K546K3CC, li))
                            else:
                                _kk = fnp.sum((Wt[_kid] * _Bn[_kid]) * Xold * _rt, axis=1) * _c(12.0 * _kv(K546K3CC, li))
                            kcc = fnp.concatenate([_kk, _k929z1()])[_pos]
                    else:
                        _ac = _act if (K560 and nb and _act is not None) else None   # K560
                        _Yf = None if (K819 and K791 and K808) else fnp.concatenate(YSX, axis=1)   # K819: dead on the K808 path
                        if K791 and K808:   # K808
                            _Yfb = None if (K824 and _ac is not None) else fnp.concatenate(list(YSX) + [_bsn], axis=1)
                            Xold = mm2(fnp.concatenate([_full2(q, n) for q in XSX] + [_lbn], axis=1), (_scat824(list(YSX) + [_bsn], _apos, _ton) if (K824 and _ac is not None) else (_gatr(_Yfb, _apos, _ton) if _ac is not None else _Yfb)).T, LEVREAD or None)
                        elif K791:
                            Xold = mm2(fnp.concatenate([_full2(q, n) for q in XSX], axis=1), (_gatr(_Yf, _apos, _ton) if _ac is not None else _Yf).T, LEVREAD or None)
                        else:
                            Xold = mm2(fnp.concatenate([_full(q) for q in XSX], axis=1), (_Yf[_ac] if _ac is not None else _Yf).T, LEVREAD or None)
                        if K808 and K791:
                            s21 = (mm(Xold + (_lan if (hids[-1] is not None and not _u703) else _gatc(_lanR, _apos, _ton)), _gatr(W, _apos, _ton)) if _ac is not None
                                   else mm(Xold + _lanR, W))
                        elif _ac is not None and K791:
                            s21 = mm(Xold + mm(_lbn, _gatr(_bsn, _apos, _ton).T) + (_lan if (hids[-1] is not None and not _u703) else _gatc(_lanR, _apos, _ton)), _gatr(W, _apos, _ton))
                        elif _ac is not None:
                            s21 = mm(Xold + mm(_lbn, _bsn[_ac].T) + (_lan if (hids[-1] is not None and not _u703) else _lanR[:, _ac]), W[_ac])
                        else:
                            s21 = mm(Xold + mm(_lbn, _bsn.T) + _lanR, W)
                        if K3CC and li >= 2 and w11p is not None:
                            _rt = w21p / fnp.maximum(w11p, _c(1e-30)) * (w11p > _c(1e-30)).astype(f32)
                            _Bn = Bz[:, sum(wids[:-1]):]   # K570: the newest block's columns = its hubs (= _ac)
                            _Bn = _scolx(_Bn, hpos[-1], hids[-1], n) if _u703k else _Bn   # K703
                            if _ac is not None and K791:
                                kcc = fnp.sum((_gatc(Wt, _apos, _ton) * (_Bn if (hids[-1] is not None and not _u703k) else _gatc(_Bn, _apos, _ton))) * Xold * _rt[_ac], axis=1) * _c(12.0 * _kv(K546K3CC, li))
                            elif _ac is not None:
                                kcc = fnp.sum((Wt[:, _ac] * (_Bn if (hids[-1] is not None and not _u703k) else _Bn[:, _ac])) * Xold * _rt[_ac], axis=1) * _c(12.0 * _kv(K546K3CC, li))
                            else:
                                kcc = fnp.sum((Wt * _Bn) * Xold * _rt, axis=1) * _c(12.0 * _kv(K546K3CC, li))
                else:
                    s21 = mm2(fnp.concatenate(XS, axis=1), fnp.concatenate(YS, axis=1).T, LEVREAD or None)
            if not last:
                s21 = s21 * OFF
                if _kv(K546S21X, li) != 1.0:   # K549
                    s21 = s21 * _c(_kv(K546S21X, li))
                if n == 1024 and depth == 16 and li < len(KDB) and KDB[li] != 0.0:   # K511 (fitted at 1024 x 16 only; smoke shapes skip it)
                    vf = fnp.maximum(v, fnp.mean(v) * _c(1e-4))
                    k4 = k4 * _c(KDA[li]) + (fnp.sum((s21 * s21) / vf, axis=1) + _k929m('k3sq', (k3,), lambda: k3 * k3) / vf) * _c(3.0 * KDB[li])
                    _K859S['k4b'] = k4   # K859 capture
                if KINKT > 0:
                    s21 = s21 * (fnp.exp(a * a * _c(-0.5)) >= _c(KINKT)).astype(f32)[:, None]
            if kst is not None:
                k4 = k4 + kst   # K537
                _K859S['k4s'] = k4   # K859 capture
            if kst2 is not None:   # K541
                k4 = k4 * _c(_kv(K546K4X, li)) + kst2
            if kcc is not None:   # K545
                k4 = k4 + kcc
            if _kv(K546K420, li):   # K1020: closed-form kappa4 correction (k1010/k4fix.json), kink rows, per-layer strength
                _g20 = 'g1' if li <= 5 else ('g2' if li <= 10 else 'g3')
                _ac = fnp.clip(a, _c(-3.0), _c(3.0)); _z4 = fnp.clip(k4 / (v * v), _c(-0.5), _c(1.5)); _z3 = fnp.clip(k3 / (v * s), _c(-1.5), _c(1.5))
                _ga = fnp.exp(_ac * _ac * _c(-0.5))
                _F20 = fnp.stack([fnp.ones_like(_ac), _ac, _ac * _ac, _ac * _ac * _ac, _z4, _z4 * _ac, _z4 * _ac * _ac, _z4 * _z4, _z4 * _z4 * _ac, _z4 * _z4 * _z4,
                                  _z3, _z3 * _ac, _z3 * _ac * _ac, _z3 * _z4, _z3 * _z3, _ga, _ga * _ac, _ga * _z4], axis=1)
                k4 = k4 - (fnp.abs(a) <= _c(2.75)).astype(f32) * (_F20 @ fnp.asarray(_K1020C[_g20], dtype=f32)) * (v * v) * _c(_kv(K546K420, li))
            _b929 = bool(K820 and not last)   # K929: mu, pk2, pk3, pk4 as ONE (4, n) computation on non-last layers (mu = row 0)
            if not _b929:
                mu = w[(0, 1)] + k3 * w[(3, 1)] * _c(_kv(K546K3MU, li) / 6.0) + k4 * w[(4, 1)] * _c(_kv(K546K4MU, li) / 24.0)
            _k5 = k3 * k4 / v * _c(_kv(K546K5C, li)) if (_kv(K546K5C, li) and li >= 1) else None   # K531 via K546
            if _k5 is not None and not _b929:
                mu = mu + _k5 * w[(5, 1)] * _c(1.0 / 120.0)
            if _kv(K546K3SQ, li):   # K522 via K546
                _w61 = ((_k929m('am6', (a,), lambda: (_aa if K813 else a * a) - _c(6.0))) * a * a + _c(3.0)) * phi / (_k929s3(s) * s * s)
                _q = _k929m('k3sq', (k3,), lambda: k3 * k3) * _c(_kv(K546K3SQ, li) / 72.0)
                if not _b929:
                    mu = mu + _q * _w61
            if _b929:
                _CA, _CB = fnp.unstack(_k929pkc(depth)[li])
                _PK = (fnp.stack([w[(0, 1)], w[(0, 2)], w[(0, 3)], w[(0, 4)]]) + k3 * fnp.stack([w[(3, 1)], w[(2, 1)], w[(3, 3)], w[(3, 4)]]) * _CA
                       + k4 * fnp.stack([w[(4, 1)], w[(3, 1)], w[(4, 3)], w[(4, 4)]]) * _CB)
                if _k5 is not None:
                    _PK = _PK + _k5 * fnp.stack([w[(5, 1)], w[(4, 1)], w[(3, 1)], w[(2, 1)]]) * _k929c('c5', lambda: fnp.asarray([[1.0 / 120.0], [2.0 / 120.0], [6.0 / 120.0], [24.0 / 120.0]], dtype=f32))
                if _kv(K546K3SQ, li):
                    _PK = _PK + _q * fnp.stack([_w61, w[(5, 1)], w[(4, 1)], w[(3, 1)]]) * _k929c('cq', lambda: fnp.asarray([[1.0], [2.0], [6.0], [24.0]], dtype=f32))
                mu, _pk2b, _pk3b, _pk4b = fnp.unstack(_PK)
            if (not last) and li in _K853L and str(li) in _K853T:   # K853: same spline form, per-layer table fitted on the uncorrected chain
                _xk = _k929k852k(); _t = _K853T[str(li)]; _tb = _k929tab(li)   # K929: this layer's tables, one unstack each
                _sk = k3 / (v * s); _ku = k4 / _k929vv(v)
                _d853 = _k929phs(phi, s) * (fnp.interp(a, _xk, _tb[0] if _tb is not None else fnp.asarray(_t[0], dtype=f32)).astype(f32) + _sk * fnp.interp(a, _xk, _tb[1] if _tb is not None else fnp.asarray(_t[1], dtype=f32)).astype(f32)
                                     + _ku * fnp.interp(a, _xk, _tb[2] if _tb is not None else fnp.asarray(_t[2], dtype=f32)).astype(f32))
                _d853 = _d853 + _k859x(_t[3], _t[4], a, phi, s, v, k3, k4, W, _t[5], _t[6], tab=_tb)   # K860
                if K919:
                    _d853 = _d853 + _k919(li, a, phi, s, v, k3, k4, W)   # K919
            if last and K852C:   # K852: mu += ph s (f1(a) + sk f2(a) + ku f3(a)), f piecewise linear on 13 knots (exact hat-sum of the fit)
                _xk = _k929k852k(); _tb = _k929tab('last')   # K929
                _sk = k3 / (v * s); _ku = k4 / _k929vv(v)
                _f = (fnp.interp(a, _xk, _tb[0] if _tb is not None else fnp.asarray(_K852V1, dtype=f32)).astype(f32) + _sk * fnp.interp(a, _xk, _tb[1] if _tb is not None else fnp.asarray(_K852V2, dtype=f32)).astype(f32)
                      + _ku * fnp.interp(a, _xk, _tb[2] if _tb is not None else fnp.asarray(_K852V3, dtype=f32)).astype(f32))
                if _kv(K546CORS, li) == 1.0:   # K1021: the parent's exact order of additions
                    mu = mu + _k929phs(phi, s) * _f * _c(K852C)
                    mu = mu + _k859x(_K859L15[0], _K859L15[1], a, phi, s, v, k3, k4, W, _K859L15[2], _K859L15[3], tab=_tb)   # K860
                    if K919 and li == 15:
                        mu = mu + _k919(li, a, phi, s, v, k3, k4, W)   # K919
                else:   # K1021: the last layer's learned correction, scaled as one term
                    _dl = _k929phs(phi, s) * _f * _c(K852C) + _k859x(_K859L15[0], _K859L15[1], a, phi, s, v, k3, k4, W, _K859L15[2], _K859L15[3], tab=_tb)
                    if K919 and li == 15:
                        _dl = _dl + _k919(li, a, phi, s, v, k3, k4, W)
                    mu = mu + _dl * _c(_kv(K546CORS, li))
            _K859P[0] = (m, v, s, Phi, phi); _K859S.clear(); _K929P[0] = (_K859P[0], w[(0, 1)], a, _k929abs(a))   # K929   # K859: this layer becomes the next layer's previous
            if last:
                rows.append(mu)
                break
            # ---- the AUGMENT dense step: power cumulants, then cumulants
            if K820:   # K929: computed above with mu as one (4, n) computation (this point is reached on non-last layers only)
                pk2, pk3, pk4 = _pk2b, _pk3b, _pk4b
            else:
                pk2 = w[(0, 2)] + k3 * w[(3, 2)] * _c(_kv(K546K3P, li) / 6.0) + k4 * w[(4, 2)] * _c(_kv(K546K4P, li) / 24.0)
                pk3 = w[(0, 3)] + k3 * w[(3, 3)] * _c(_kv(K546K3P, li) / 6.0) + k4 * w[(4, 3)] * _c(_kv(K546K4P, li) / 24.0)
                pk4 = w[(0, 4)] + k3 * w[(3, 4)] * _c(_kv(K546K3P, li) / 6.0) + k4 * w[(4, 4)] * _c(_kv(K546K4P, li) / 24.0)
                if _k5 is not None:
                    pk2 = pk2 + _k5 * w[(4, 1)] * _c(2.0 / 120.0)
                    pk3 = pk3 + _k5 * w[(3, 1)] * _c(6.0 / 120.0)
                    pk4 = pk4 + _k5 * w[(2, 1)] * _c(24.0 / 120.0)
                if _kv(K546K3SQ, li):
                    pk2 = pk2 + _q * w[(5, 1)] * _c(2.0)
                    pk3 = pk3 + _q * w[(4, 1)] * _c(6.0)
                    pk4 = pk4 + _q * w[(3, 1)] * _c(24.0)
            Co = Cz * OFF
            Co2 = Co * Co
            _k31c = None   # K546
            s12 = s21.T
            h12 = s12 * _c(0.5)
            h21 = s21 * _c(0.5)
            if has4:
                K31 = corez * OFF * _c((1.0 if PNMET else g) / 12.0)                  # k31 / 6, k31 = gamma c / 2
                k22 = ((dcz[:, None] * gv + dcz * gv[:, None]) * OFF * _c(1.0 / 6.0) if PNMET
                       else (dcz[:, None] + dcz[None, :]) * OFF * _c(g / 6.0))
                _C31 = _kv(K546C31, li); _C22 = _kv(K546C22, li)   # K530 via K546
                if _C31 is not None or _C22 is not None:
                    _s = s21 * OFF
                    if _C22 is not None:
                        k22 = (k22 * _c(_C22[0]) + (_k813x(_s * _s / v) if K813 else (_s * _s / v[None, :] + _s.T * _s.T / v[:, None])) * _c(_C22[1]) + Co2 * _c(_C22[2])) * OFF
                    if _C31 is not None:
                        _k31c = ((K31 * gv[:, None] if PNMET else K31) * _c(6.0 * _C31[0]) + _s * (k3 / v)[:, None] * _c(_C31[1])
                                 + Co * (k4 / v)[:, None] * _c(_C31[2])) * OFF
                E2 = Co2 * _c(0.5) + k22 * _c(0.25)
                E3 = Co2 * Co * _c(1.0 / 6.0) + Co * k22 * _c(0.25)
            else:
                E2 = Co2 * _c(0.5)
                E3 = Co2 * Co * _c(1.0 / 6.0)
            if _kv(K546E3X, li) != 1.0:   # K549
                E3 = E3 * _c(_kv(K546E3X, li))
            C12 = Co * h12
            C21 = Co * h21
            if _kv(K546C12X, li) != 1.0:   # K549
                C12 = C12 * _c(_kv(K546C12X, li)); C21 = C21 * _c(_kv(K546C12X, li))

            _d2c = {}   # K817: d2's p1-side and p2-side vectors, column views, _k31c' and Co * b1 once per layer (d2 runs for (1,1), (2,1), (2,2))
            _uv = []   # K929
            def _uv929():   # K929: ua (p1 = 1, 2), vb (p2 = 1, 2): T1 = k3 [w41; w31] c3, T2 = k4 [w51; w41] c4 as (2, n) rows, the same per-element order
                if not _uv:
                    _T1 = k3 * fnp.stack([w[(4, 1)], w[(3, 1)]]) * _c(_kv(K546K3D, li) / 6.0)
                    _T2 = k4 * fnp.stack([w[(5, 1)], w[(4, 1)]]) * _c(_kv(K546K4D, li) / 24.0)
                    _uv.extend(fnp.unstack(_T1 + _T2))
                    _uv.extend(fnp.unstack(fnp.stack([w[(1, 1)], w['sp']]) + _T1 + _T2))
                return _uv
            def d2(p1, p2):
                if K817 and K796 and K802 and has4 and _k31c is not None:
                    ka = _d2c.get(('a', p1))
                    if ka is None and K820 and p1 == 2:   # K820: p1 = 2 vectors are 2 x (sp, w11, w21, w31, w41); w11', w21' columns are p1 = 1's
                        k1 = _d2c[('a', 1)]
                        ua = _uv929()[1]   # K929
                        ka = _d2c[('a', 2)] = (w['sp'][:, None], k1[0], k1[1], ua[:, None])
                    if ka is None:
                        a1, a2_, a3, a4_, a5 = (w[(k, p1)] for k in (1, 2, 3, 4, 5))
                        ua = _uv929()[0] if (K820 and p1 == 1) else k3 * a4_ * _c(_kv(K546K3D, li) / 6.0) + k4 * a5 * _c(_kv(K546K4D, li) / 24.0)   # K929
                        ka = _d2c[('a', p1)] = (a1[:, None], a2_[:, None], a3[:, None], ua[:, None])
                    kb = _d2c.get(('b', p2))
                    if kb is None:
                        b1, b2, b3, b4, b5 = ((w['sp'], w[(1, 1)], w[(2, 1)], w[(3, 1)], w[(4, 1)]) if (K820 and p2 == 2)
                                              else (w[(k, p2)] for k in (1, 2, 3, 4, 5)))   # K820: halved p2 = 2 vectors
                        vb = _uv929()[1 + p2] if K820 else b1 + k3 * b4 * _c(_kv(K546K3D, li) / 6.0) + k4 * b5 * _c(_kv(K546K4D, li) / 24.0)   # K929
                        kb = _d2c[('b', p2)] = (b1, b2, b3, vb, b1 * _c(1.0 / 6.0), b3 * _c(1.0 / 6.0), Co * b1)
                    if ('kT',) not in _d2c:
                        _d2c[('kT',)] = _k31c.T
                    a1c, a2c, a3c, uac = ka
                    b1r, b2r, b3r, vb, b16, b36, cob = kb
                    if K818:   # K818: the three p2-side n x n sums once per p2 ((1,1) and (2,1) share p2 = 1); same arithmetic order
                        g = _d2c.get(('g', p2))
                        if g is None:
                            g = _d2c[('g', p2)] = (Co * vb + h12 * b2r + _d2c[('kT',)] * b36, h21 * b1r + E2 * b2r + C12 * b3r,
                                                   E3 * b3r + C21 * b2r + _k31c * b16)
                        t = (g[0] * a1c + g[1] * a2c + g[2] * a3c + cob * uac)
                        if K820 and p1 == 2:   # t is the true value / 2 (p2 = 1) or / 4 (p2 = 2): fold into 2 OFF (= 4 OFF5)
                            return ((t + t.T) * OFF2) if p1 == p2 else t * OFF2
                    else:
                        t = ((Co * vb + h12 * b2r + _d2c[('kT',)] * b36) * a1c
                             + (h21 * b1r + E2 * b2r + C12 * b3r) * a2c
                             + (E3 * b3r + C21 * b2r + _k31c * b16) * a3c
                             + cob * uac)
                    if p1 == p2:
                        if K813:
                            return (t + t.T) * OFF5
                        t = (t + t.T) * _c(0.5)
                    return t * OFF
                a1, a2_, a3, a4_, a5 = (w[(k, p1)] for k in (1, 2, 3, 4, 5))
                b1, b2, b3, b4, b5 = (w[(k, p2)] for k in (1, 2, 3, 4, 5))
                vb = b1 + k3 * b4 * _c(_kv(K546K3D, li) / 6.0) + k4 * b5 * _c(_kv(K546K4D, li) / 24.0)
                ua = k3 * a4_ * _c(_kv(K546K3D, li) / 6.0) + k4 * a5 * _c(_kv(K546K4D, li) / 24.0)
                if K796 and has4 and _k31c is not None:   # K796: grouped by the left vector, the same sum in fewer ops
                    b1r, b2r, b3r = (b1, b2, b3) if K802 else (b1[None, :], b2[None, :], b3[None, :])   # K802: a row vector broadcasts without a view
                    b16, b36 = ((b1 * _c(1.0 / 6.0)), (b3 * _c(1.0 / 6.0))) if K802 else ((b1 * _c(1.0 / 6.0))[None, :], (b3 * _c(1.0 / 6.0))[None, :])
                    t = ((Co * (vb if K802 else vb[None, :]) + h12 * b2r + _k31c.T * b36) * a1[:, None]
                         + (h21 * b1r + E2 * b2r + C12 * b3r) * a2_[:, None]
                         + (E3 * b3r + C21 * b2r + _k31c * b16) * a3[:, None]
                         + (Co * b1r) * ua[:, None])
                    if p1 == p2:
                        if K813:
                            return (t + t.T) * OFF5
                        t = (t + t.T) * _c(0.5)
                    return t * OFF
                t = Co * (a1[:, None] * vb + ua[:, None] * b1)
                t = t + h12 * (a1[:, None] * b2) + h21 * (a2_[:, None] * b1)
                t = t + E2 * (a2_[:, None] * b2) + E3 * (a3[:, None] * b3)
                t = t + C12 * (a2_[:, None] * b3) + C21 * (a3[:, None] * b2)
                if has4 and _k31c is not None:   # K530 via K546
                    t = t + (a3[:, None] * b1 * _k31c + a1[:, None] * b3 * _k31c.T) * _c(1.0 / 6.0)
                elif has4:
                    if PNMET:
                        t = t + K31 * (a1[:, None] * (b3 * gv) + (a3 * gv)[:, None] * b1)
                    else:
                        t = t + K31 * (a1[:, None] * b3 + a3[:, None] * b1)
                if p1 == p2:
                    t = (t + t.T) * _c(0.5)
                return t * OFF
            p11 = d2(1, 1)
            p21 = d2(2, 1)
            p22 = d2(2, 2)
            _mumu = mu * mu   # K929
            varn = pk2 - _mumu
            if _kv(K546VX, li) != 1.0:   # K549
                varn = varn * _c(_kv(K546VX, li))
            _mu3 = _mumu * mu
            _pk2mu = pk2 * mu   # K929
            k3d = pk3 - _pk2mu * _c(3.0) + _mu3 * _c(2.0)
            k4d = (pk4 - pk3 * mu * _c(4.0) - pk2 * pk2 * _c(3.0)
                   + _pk2mu * mu * _c(12.0) - _mu3 * mu * _c(6.0))
            _muc = mu[:, None]   # K929
            k21 = p21 - _muc * p11 * _c(2.0)
            _T21 = mu * p21 * _c(2.0)
            k22o = (p22 - _T21 - (_T21.T if K813 else _muc * p21.T * _c(2.0))
                    - p11 * p11 * _c(2.0) + _muc * mu * p11 * _c(4.0))
            if SMET:
                vs_ = fnp.maximum(varn, fnp.mean(varn) * _c(SMETFLOOR))
                k4s = (k4d / vs_) / vs_
                k22s = (k22o / vs_[:, None]) / vs_[None, :]
                dgn = vs_ * ((k4s + fnp.sum(k22s, axis=0)) * (PJ1 * _c(12.0))
                              + (fnp.sum(k4s) + fnp.sum(k22s)) * (PJ2 * _c(24.0)))
            else:
                dgn = ((k4d + fnp.sum(k22o, axis=0)) * (PJ1 * _c(12.0))
                       + (fnp.sum(k4d) + fnp.sum(k22o)) * (PJ2 * _c(24.0)))
            Cn_ = (p11 * _c(_kv(K546COX, li)) if _kv(K546COX, li) != 1.0 else p11) + fnp.diag(varn)   # K549 COX
            w11, w12, w21, w31 = w[(1, 1)], w[(1, 2)], w[(2, 1)], w[(3, 1)]
            _g669 = _uv[0] if _uv else k3 * w[(4, 1)] * _c(_kv(K546K3D, li) / 6.0) + k4 * w[(5, 1)] * _c(_kv(K546K4D, li) / 24.0)   # K929: = d2's ua (p1 = 1)
            w11t = w11 + (_g669 if K820 else _g669 * _c(1.0))   # K669G: Edgeworth transport gain (K820: the * 1 dropped, exact)
            _w1c = w11t[:, None]   # K929: one column view per layer
            # ---- inherit: every stored leg scaled by w1
            if nb:
                Ay = Az * _w1c
                By = Bz * _w1c
                Gy = Gz * _w1c
                Sy = Sz * _w1c
                if K924 and STARC and not last and K924L0 <= li <= K924L1:   # K924 (10-12): the ReLU's kappa4 -> kappa3 feed folded into the young legs (elementwise, no new product)
                    # kappa3(h_a, h_b, h_c) += (1/2)[w2_a g_b g_c kappa4(z_a, z_a, z_b, z_c) + 2 cyclic]. Per hub, in the SymSum convention of kst, kst2 and K908:
                    # kappa4(a, a, b, c) = p_a B_b B_c + q_a (A_b B_c + B_b A_c) + r_a A_b A_c, p = 2 w3 AB + g2 AA, q = w3 BB + 2 g2 AB + g3 AA, r = g2 BB + 2 g3 AB.
                    # Against _slices' al SymAvg(A, B, B): dA = (3/al)(w2/2) p and dB = (3/al)(w2/2) q add the p and q parts to first order; r is not represented.
                    # AA, AB, _BBz are the z-space products of this layer's read (same Az, Bz, same columns as aly .. g3y); w2 = w21 of this layer's rows.
                    _aab = fnp.abs(aly)
                    _okc = (_aab > fnp.max(_aab) * _c(K924TINY)).astype(f32)
                    _ial = _okc * _c(3.0 * K924 * _kv(K546K924, li)) / (aly + (_c(1.0) - _okc))   # K1012: per-layer feed
                    _w3k = w3y * _c(_kv(K546STARC, li)) * _ial
                    _g2k = g2y * _c(_kv(K546ST2C, li)) * _ial
                    _g3k = g3y * _c(_kv(K546ST3C, li)) * _ial
                    _BB4 = _BBz if (K784ST and STARC and ST2C and ST3C) else Bz * Bz
                    _w2r = w21[:, None]
                    _dA = _w2r * (AB * _w3k + AA * (_g2k * _c(0.5)))
                    _dB = _w2r * (_BB4 * (_w3k * _c(0.5)) + AB * _g2k + AA * (_g3k * _c(0.5)))
                    if K924B:
                        _dB = _dB - _dA * (bey * _okc / (aly + (_c(1.0) - _okc)))
                    if K972:   # K972: h(q) = <f, x_q> / |f|^2, f = w2 gv / 4, x_q = (w2/2) o (g2 B^2 + 2 g3 A B + g4 A^2): u = f o w2 / (2 |f|^2) = 2 w2^2 gv / sum w2^2 gv^2
                        _u972 = fnp.einsum('i,i,i->i', w21, w21, gv) * (_c(2.0 * K972S) / fnp.einsum('i,i,i,i->', w21, w21, gv, gv))
                        _h972 = fnp.einsum('i,ij,j->j', _u972, _BB4, g2y) + fnp.einsum('i,ij,j->j', _u972, AB, g3y) * _c(2.0) + fnp.einsum('i,ij,j->j', _u972, AA, g4y)
                        _n972 = int(Az.shape[1]) - int(wids[-1])   # columns of the blocks older than the previous one (they come first)
                        if _n972 > 0 and _k972Ay is not None:   # e' = diag(N), N = sum_q h(q) Ah_q Ah_q' one layer back (K594 trims only the then-newest block's tail)
                            _e972 = fnp.einsum('ij,ij,j->i', _k972Ay[:, :_n972], _k972Ay[:, :_n972], _h972[:_n972])
                    Ay = Ay + _dA
                    By = By + _dB
            old.scale(w11t)
            if K594TRIM and nb and not last and hids[-1] is not None and TDEAD > 0:   # K594: the newest block's 64-padding hubs (dead at birth) leave after its first layer
                _nk = int(float(fnp.sum((abir[-1] > _c(-TDEAD)).astype(f32))))
                _pd = wids[-1] - _nk
                if 0 < _nk and _pd > 0:   # _actset puts the padding LAST in the block, and the block is last in Ay/By: a truncation
                    _tw = int(By.shape[1]) - _pd
                    Ay = Ay[:, :int(Ay.shape[1]) - _pd]
                    By = By[:, :_tw]
                    Hy = Hy[:-1] + [Hy[-1][:, :_nk]]
                    Ky = Ky[:-1] + [Ky[-1][:, :_nk]]
                    _ty = int(aly.shape[0]) - _pd
                    aly, bey, dey, w3y, g2y, g3y = aly[:_ty], bey[:_ty], dey[:_ty], w3y[:_ty], g2y[:_ty], g3y[:_ty]
                    if K972:
                        g4y = g4y[:_ty]
                        _h972 = _h972[:_ty] if _h972 is not None else None
                    abir[-1] = abir[-1][:_nk]; hids[-1] = hids[-1][:_nk]; hpos[-1] = fnp.minimum(hpos[-1], _nk); wids[-1] = _nk
            if K594EARLY and nb and not last and hids[-1] is None and TDEAD > 0:   # K594b: a full-width newest block (all n hubs kept at birth) drops its dead hubs after one layer
                _al = (abir[-1] > _c(-TDEAD)).astype(f32)
                _nk = int(float(fnp.sum(_al)))
                if 0 < _nk < n or (K786 and RON589 > 0 and _nk == n):   # K786: also reorder a block with no dead hubs
                    if K786 and RON589 > 0:
                        _rd = _al * (abir[-1] < _c(RON589)).astype(f32)
                        _ix = fnp.concatenate([fnp.nonzero(_rd > _c(0.5))[0], fnp.nonzero((_al - _rd) > _c(0.5))[0]])
                    else:
                        _ix = fnp.nonzero(_al > _c(0.5))[0]
                    _dx = fnp.nonzero(_al < _c(0.5))[0]
                    _s0 = int(By.shape[1]) - n
                    _sa = int(Ay.shape[1]) - n
                    if K822:   # K822: older blocks' columns as a slice, only the newest block gathered (the same columns, 1 not 4 flops per old element)
                        # a column gather returns column-major data: build the same layout as rows of the transpose, then view it back
                        By = fnp.concatenate([By[:, :_s0].T, By[:, _s0:][:, _ix].T], axis=0).T if _s0 else By[:, _ix]
                        Ay = fnp.concatenate([Ay[:, :_sa].T, Ay[:, _sa:][:, _ix].T], axis=0).T if _sa else Ay[:, _ix]
                    else:
                        _cols = fnp.concatenate([fnp.arange(_s0), _ix + _s0])
                        By = By[:, _cols]
                        Ay = Ay[:, fnp.concatenate([fnp.arange(_sa), _ix + _sa])]
                    Hy = Hy[:-1] + [Hy[-1][:, _ix]]
                    Ky = Ky[:-1] + [Ky[-1][:, _ix]]
                    _sh = int(aly.shape[0]) - n
                    _hc = fnp.concatenate([fnp.arange(_sh), _ix + _sh])
                    aly, bey, dey, w3y, g2y, g3y = aly[_hc], bey[_hc], dey[_hc], w3y[_hc], g2y[_hc], g3y[_hc]
                    if K972:
                        g4y = g4y[_hc]
                        _h972 = _h972[_hc] if _h972 is not None else None
                    abir[-1] = abir[-1][_ix]; hids[-1] = _ix; hpos[-1] = fnp.minimum(fnp.argsort(fnp.concatenate([_ix, _dx])), _nk); wids[-1] = _nk
            if 0 < K594T2 < TDEAD and nb and not last and hids[-1] is not None and hpos[-1] is not None:   # 10-09 K594T2
                _al2 = (abir[-1] > _c(-K594T2)).astype(f32)
                _ix2 = fnp.nonzero(_al2 > _c(0.5))[0]
                _nk2 = int(_ix2.shape[0]); _w2 = int(wids[-1])
                if 0 < _nk2 < _w2:
                    _s0 = int(By.shape[1]) - _w2; _sa = int(Ay.shape[1]) - _w2; _sh = int(aly.shape[0]) - _w2
                    By = fnp.concatenate([By[:, :_s0].T, By[:, _s0:][:, _ix2].T], axis=0).T if _s0 else By[:, _ix2]
                    Ay = fnp.concatenate([Ay[:, :_sa].T, Ay[:, _sa:][:, _ix2].T], axis=0).T if _sa else Ay[:, _ix2]
                    Hy = Hy[:-1] + [Hy[-1][:, _ix2]]
                    Ky = Ky[:-1] + [Ky[-1][:, _ix2]]
                    _hc = fnp.concatenate([fnp.arange(_sh), _ix2 + _sh]) if _sh else _ix2
                    aly, bey, dey, w3y, g2y, g3y = aly[_hc], bey[_hc], dey[_hc], w3y[_hc], g2y[_hc], g3y[_hc]
                    if K972:
                        g4y = g4y[_hc]
                        _h972 = _h972[_hc] if _h972 is not None else None
                    _hn = hids[-1]; _dr = fnp.nonzero(_al2 < _c(0.5))[0]
                    _on = fnp.concatenate([_hn[_dr], fnp.nonzero(hpos[-1] >= _w2)[0]])
                    _kn = _hn[_ix2]
                    abir[-1] = abir[-1][_ix2]; hids[-1] = _kn; hpos[-1] = fnp.minimum(fnp.argsort(fnp.concatenate([_kn, _on])), _nk2); wids[-1] = _nk2
            if Gm is not None:
                Gm = Gm * _w1c
                Um = Um * _w1c
            if midt is not None:
                midt.scale(w11t)
            _w11sq = w11t * w11t   # K929
            r3 = _w11sq * w11t * k3
            r21 = _w11sq[:, None] * s21 * w11t
            Q = _w1c * Co
            # ---- extra legs: rank-ARANK part exact in slots, the rest folded into b
            _ka1 = _d2c.get(('a', 1))   # K929: d2 already holds the w21 and w31 column views of this layer
            _w31c = _ka1[2] if _ka1 is not None else w31[:, None]
            Yx = (_w31c * s21 * w11 + (_ka1[1] if _ka1 is not None else w21[:, None]) * s12 * w21
                  + _w31c * (Co2 + (k22 * _c(0.5) if has4 else _c(0.0))) * w21)
            P, Rt = _lowrank(Yx, ark)
            Yab = (Yx - P @ Rt) * OFF
            ok = (w21 > _c(W2TINY)).astype(f32)
            if W2FLOOR > 0:   # K447: do not fold the extra-leg remainder where w2 is tiny (fold error ~ Yab^2 / w2)
                ok = ok * (w21 > fnp.max(w21) * _c(W2FLOOR)).astype(f32)
            Bst = Q + (Yab * (ok / (fnp.maximum(w21, _c(W2TINY)) * _c(2.0)))[:, None]).T
            w21c = w21
            if KAPE:   # K834 (K832): non-Gaussian birth coefficient, alpha from the Edgeworth E[relu''] at strength KAPE
                _v2 = fnp.maximum(_k929vv(v), _c(1e-24))
                _a2 = _k929aa(a)
                _w61 = (_a2 * _a2 - _a2 * _c(6.0) + _c(3.0)) * phi / (_v2 * _v2 / v * s / v)   # K929: s is fnp.sqrt(v) of this v
                w21c = w21c + (k3 * w[(5, 1)] * _c(1.0 / 6.0) + k4 * _w61 * _c(1.0 / 24.0)) * _c(KAPE if depth <= 16 else 0.5)   # K973: KAPE 1.0 only on nets of depth <= 16
            if FARPRUNE > 0:   # K446b: far components never enter the store; the residual is fitted without them
                keepv = (fnp.exp(a * a * _c(-0.5)) >= _c(FARPRUNE)).astype(f32)
                Bst = Bst * keepv
                w21c = w21 * keepv
            _bstT = Bst.T   # K929
            r21 = r21 + Bst * Bst * w21c
            g3 = w21 * gv * _c(0.25) if PNMET else w21 * _c(g / 4.0)
            _g3c = g3[:, None]   # K929
            _gyc = None   # K929
            SDn = fnp.concatenate([Rt.T, _g3c], axis=1)                 # (n, ns)
            fl = w11t * _c(lam)
            if FEEDV:   # K430: per-neuron FEED lambda by h-space variance
                fl = fl * (_c(1.0) + (varn / fnp.mean(varn) - _c(1.0)) * _c(FEEDV))
            if FEEDR:   # K432: per-neuron FEED lambda by the h-space kappa4-core / variance ratio (per-neuron F75)
                rj = dgn / fnp.maximum(varn, fnp.mean(varn) * _c(1e-3))
                fl = fl * fnp.maximum(_c(1.0) + (rj / fnp.mean(rj) - _c(1.0)) * _c(FEEDR), _c(0.0))
            SGn = fnp.concatenate([P * _c(3.0), fl[:, None]], axis=1)
            if FARPRUNE > 0:
                SGn = SGn * keepv[:, None]
            r21 = r21 + ((fnp.sum(SDn * SGn, axis=1))[:, None] * _bstT
                         + (SDn @ SGn.T) * Bst) * _c(1.0 / 3.0)
            # ---- FEED: diag(w1) W' diag(e) W diag(w1) rides the PREVIOUS block's residual
            if has4:
                if FARPRUNE > 0 and not FARFEED and keep_prev is not None:
                    e = e * keep_prev
                    Ez = _wdw(W, e)
                M2 = _w1c * Ez * w11t
                dM2 = fnp.diag(M2)
                r3 = r3 + g3 * dM2
                r21 = r21 + (_g3c * M2 * _c(2.0) + dM2[:, None] * g3) * _c(1.0 / 3.0)
                if mmb:
                    um = w11t * m
                    gm = g3 * _c(mmb)
                    _gmc, _umc = gm[:, None], um[:, None]   # K929
                    r3 = r3 + gm * um * um
                    r21 = r21 + (_gmc * _umc * um * _c(2.0) + (um * um)[:, None] * gm) * _c(1.0 / 3.0)
                    Gm = _gmc if Gm is None else fnp.concatenate([Gm, _gmc], axis=1)
                    Um = _umc if Um is None else fnp.concatenate([Um, _umc], axis=1)
                _gyc = [Gy[:, :-1], _g3c]   # K929: concatenated once below, together with the newborn columns (Gy is not read in between)
                _ep = e[hids[-1]] if hids[-1] is not None else e
                if K588 and hids[-1] is not None:   # K588: the dropped (dead) hubs' FEED total is spread over the kept hubs (isotropic in expectation)
                    _ep = _ep + (fnp.sum(e) - fnp.sum(_ep)) * _c(1.0 / int(_ep.shape[0]))
                Hy = Hy[:-1] + [fnp.concatenate([Hy[-1][:rres, :], _ep[None, :]], axis=0)]
                if K972 and (_e972 is not None or (K972 >= 2 and _h972 is not None)):   # K972: rides the previous block's FEED row (SymAvg convention: x 3)
                    _x972 = (_e972[hids[-1]] if hids[-1] is not None else _e972) if _e972 is not None else None
                    if K972 >= 2 and _h972 is not None:   # the previous block's own hubs: exact (its A is the identity one layer back)
                        _hp972 = _h972[int(_h972.shape[0]) - int(_ep.shape[0]):]
                        _x972 = _hp972 if _x972 is None else _x972 + _hp972
                    Hy = Hy[:-1] + [fnp.concatenate([Hy[-1][:rres, :], (_ep + _x972 * _c(3.0))[None, :]], axis=0)]
                    _Wh972 = W[hids[-1]] if hids[-1] is not None else W
                    _d972 = fnp.einsum('p,pa,pa,a,a->a', _x972, _Wh972, _Wh972, w11t, w11t)   # bookkeeping as the FEED: r3 += 3 g3 d, r21 += d g3'
                    r3 = r3 + fnp.einsum('i,i->i', g3, _d972) * _c(3.0)
                    r21 = r21 + fnp.einsum('i,k->ik', _d972, g3)
            r21 = r21 * OFF
            ds3 = k3d - r3
            ds21 = (k21 - r21) * OFF
            if RESFAR > 0:   # K448: far-from-kink ROWS of the new (2,1) content are dropped before the rank-RRES residual fit
                ds21 = ds21 * (fnp.exp(a * a * _c(-0.5)) >= _c(RESFAR)).astype(f32)[:, None]
            u = w12 - mu * w11 * _c(2.0)
            _u929 = u   # K929
            if FARPRUNE > 0:
                u = u * keepv
                ds3 = ds3 * keepv
            Rres = (ds21 - u[:, None] * _bstT) * OFF
            Yr = Rres.T @ Om
            Yr = Rres.T @ (Rres @ Yr)
            Qr, _ = fnp.linalg.qr(Yr)
            Hn = fnp.reshape(fnp.concatenate([(Rres @ Qr).T, _k929c(('z', 1, n), lambda: fnp.zeros((1, n), dtype=f32))], axis=0),
                             (1, rg, n))
            Gn = fnp.concatenate([Qr * _c(3.0), _k929c(('z', n, 1), lambda: fnp.zeros((n, 1), dtype=f32))], axis=1)
            Kn = fnp.reshape(SGn.T, (1, ns, n))
            if FARPRUNE > 0 and not FARRES:   # K446b: far components carry no residual row either (fully empty)
                Hn = Hn * keepv[None, None, :]
            if FARPRUNE > 0:
                keep_prev = keepv   # the NEXT layer's FEED rides this block
            # ---- birth: A = I implicit, B = q + d, one zero FEED column/row for the next layer
            _hb, _pb = ((_actset2(a, TDEAD, n, RON589) if (K786 and RON589 > 0) else _actset(a, TDEAD, n)) if (TDEAD > 0 and not last) else (None, None))   # K570: the newborn keeps its alive hubs
            _g = (lambda v: v[_hb]) if _hb is not None else (lambda v: v)
            _gc = (lambda X: X[:, _hb]) if _hb is not None else (lambda X: X)
            _omw = _c(1.0) - w[(1, 1)]   # K929
            _g2n = (w[(1, 1)] * _omw - w[(0, 1)] * w[(2, 1)]) * _c(2.0)
            _g3n = _omw * (w[(0, 2)] - w[(0, 1)] * w[(0, 1)] * _c(2.0)) * _c(3.0)
            _w3n = w[(3, 1)]
            if (K940 or K940G or K940X) and li >= K940L0 and depth <= K940D:   # K940 (10-13): Edgeworth dress of the star vertices at birth by this centre's k3, k4
                # E[X] -> E[X] + k3/6 E[X'''] + k4/24 E[X''''] to first order. b_k = E[relu^(k)] = w[(k, 1)]; the Hermite recurrence
                # b_(k+1) = -(m/v) b_k - ((k - 2)/v) b_(k-1) gives b7 = -(m b6 + 4 b5)/v. b6 is _w61, formed by the KAPE block above.
                _iv = w['iv'] if 'iv' in w else fnp.divide(_c(1.0), v)
                if KAPE:
                    _w6 = _w61
                else:   # b6 = He4(a) phi / s^5
                    _a940 = _aa if _aa is not None else a * a
                    _w6 = (_a940 * _a940 - _a940 * _c(6.0) + _c(3.0)) * phi / (s * v * v)
                if K940 or K940X:   # w3 + K940 (k3/6 b6 + k4/24 b7) + K940X (k3 (1.5 b4/v + 3 b2/v^2) + k4 (0.5 b5/v + 1.5 b3/v^2)) = weights . rows,
                    # rows [w3, k3 b6, k4 m b6 / v, k4 b5 / v] (+ [k3 b4 / v, k3 b2 / v^2, k4 b3 / v^2] with K940X), one stack and one product
                    if _c940 is None:
                        _c940 = fnp.asarray([1.0, K940 / 6.0, -K940 / 24.0, 0.5 * K940X - K940 / 6.0] + ([1.5 * K940X, 3.0 * K940X, 1.5 * K940X] if K940X else []), dtype=f32)
                    _r940 = [_w3n, k3 * _w6, fnp.einsum('i,i,i,i->i', k4, _iv, m, _w6), fnp.einsum('i,i,i->i', k4, _iv, w[(5, 1)])]
                    if K940X:
                        _r940 += [fnp.einsum('i,i,i->i', k3, _iv, w[(4, 1)]), fnp.einsum('i,i,i,i->i', k3, _iv, _iv, w[(2, 1)]), fnp.einsum('i,i,i,i->i', k4, _iv, _iv, w[(3, 1)])]
                    _w3n = _c940 @ fnp.stack(_r940)
                if K940G:   # rows E[f^2]/2, b0, b1, b2 dressed together: their k3 and k4 partners are b2..b5 and b3..b6
                    _h, _b0, _b1, _b2 = fnp.unstack(fnp.stack([w[(0, 2)] * _c(0.5), w[(0, 1)], w[(1, 1)], w[(2, 1)]])
                                                    + (k3 * _c(K940G / 6.0)) * fnp.stack([w[(2, 1)], w[(3, 1)], w[(4, 1)], w[(5, 1)]])
                                                    + (k4 * _c(K940G / 24.0)) * fnp.stack([w[(3, 1)], w[(4, 1)], w[(5, 1)], _w6]))
                    _1b = _c(1.0) - _b1
                    _g2n = (_b1 * _1b - _b0 * _b2) * _c(2.0)   # = 2 (b1 (1 - b1) - b0 b2), dressed
                    _g3n = _1b * (_h - _b0 * _b0) * _c(6.0)   # = 3 (1 - b1)(E[f^2] - 2 b0^2), dressed
            if (K943G2 or K943G3) and li >= K940L0 and depth <= K943D:   # K943 (10-13): the rest of the first-order g2, g3 at birth (regression closure)
                # rows r = prod of the five stacks' r-th entries: g2: g2n, k3 iv b2 p, k3 iv b0 b3, k3 iv iv b0 p, k4 iv b3 p, k4 iv b0 b4;
                # g3: g3n, k3 iv b0 p, k3 iv b2 b0 b0, k3 iv b2 f2, k4 iv b3 f2, k4 iv b3 b0 b0 (iv = 1/v, p = 1 - b1, f2 = E[f^2]); one einsum
                # with the 2 x 12 weights gives the new g2 and g3
                _iv3 = w['iv'] if 'iv' in w else fnp.divide(_c(1.0), v)
                _p3 = _c(1.0) - w[(1, 1)]
                if _c943 is None:
                    _c943 = (fnp.asarray([[1.0, 2.0 * K943G2, -2.0 * K943G2, 2.0 * K943G2, (2.0 / 3.0) * K943G2, -(2.0 / 3.0) * K943G2] + [0.0] * 6,
                                          [0.0] * 6 + [1.0, 3.0 * K943G3, 3.0 * K943G3, -1.5 * K943G3, -0.5 * K943G3, 0.5 * K943G3]], dtype=f32),
                             fnp.ones(n, dtype=f32))
                _W943, _o3 = _c943
                _e0, _e2, _e3, _e4, _f2 = w[(0, 1)], w[(2, 1)], w[(3, 1)], w[(4, 1)], w[(0, 2)]
                _g2n, _g3n = fnp.unstack(fnp.einsum('ji,ji,ji,ji,ji,kj->ki',
                                                    fnp.stack([_g2n, k3, k3, k3, k4, k4, _g3n, k3, k3, k3, k4, k4]),
                                                    fnp.stack([_o3, _iv3, _iv3, _iv3, _iv3, _iv3, _o3, _iv3, _iv3, _iv3, _iv3, _iv3]),
                                                    fnp.stack([_o3, _e2, _e0, _iv3, _e3, _e0, _o3, _e0, _e2, _e2, _e3, _e3]),
                                                    fnp.stack([_o3, _p3, _e3, _e0, _p3, _e4, _o3, _p3, _e0, _f2, _f2, _e0]),
                                                    fnp.stack([_o3, _o3, _o3, _p3, _o3, _o3, _o3, _o3, _e0, _o3, _o3, _e0]), _W943))
            if nb:
                By = fnp.concatenate([By, _gc(Bst)], axis=1)
                Gy = fnp.concatenate((_gyc if _gyc is not None else [Gy]) + [Gn], axis=1)
                Hy = Hy + [_gc(Hn[0])]
                Sy = fnp.concatenate([Sy, SDn], axis=1)
                Ky = Ky + [_gc(Kn[0])]
                _n6 = [w21c * _c(3.0), _w3n, _g2n, _g3n, u * _c(3.0), ds3]   # K940: _w3n is w[(3, 1)] when off
                if _hb is not None:   # K929: the six newborn hub vectors gathered by ONE column take of their stack (data movement only)
                    _n6 = fnp.unstack(fnp.stack(_n6)[:, _hb])
                aly = fnp.concatenate([aly, _n6[0]])
                w3y = fnp.concatenate([w3y, _n6[1]])
                g2y = fnp.concatenate([g2y, _n6[2]])
                g3y = fnp.concatenate([g3y, _n6[3]])
                g4y = fnp.concatenate([g4y, _g(k4d)]) if K972 else None
                bey = fnp.concatenate([bey, _n6[4]])
                dey = fnp.concatenate([dey, _n6[5]])
            else:
                Ay = None
                By = _gc(Bst)
                Gy = Gn
                Hy = [_gc(Hn[0])]
                Sy = SDn
                Ky = [_gc(Kn[0])]
                aly, bey, dey = _g(w21c * _c(3.0)), _g(u * _c(3.0)), _g(ds3)
                w3y = _g(_w3n)   # K940: _w3n is w[(3, 1)] when off
                g2y = _g(_g2n)
                g3y = _g(_g3n)
                g4y = _g(k4d) if K972 else None
            wids.append(int(_hb.shape[0]) if _hb is not None else n); hids.append(_hb); hpos.append(_pb); abir.append(a[_hb] if _hb is not None else a)
            nb += 1
            tail = PROJTAIL and old.U is not None and nb > young and depth - NOAGE <= li + 1 < depth - NOAGE + PROJTAIL
            _sc690 = _K690S.get(li + 1)
            _LI690[0] = li + 1
            if _sc690 is not None:   # K690S: explicit per-layer ageing schedule F (full absorb), P (projection), N (none)
                tail = _sc690 == 'P' and old.U is not None
            if EARLYAGE and nb > young and ((_sc690 in ('F', 'P')) if _sc690 is not None else ((li + 1 != depth - 1 and li + 1 < depth - NOAGE) or tail)):   # K475/K690S
                _k0, _p0 = wids[0], hpos[0]
                Vn = fnp.concatenate([_scolx(Ay[:, :_k0], _p0, hids[0], n), _scolx(By[:, :_k0], _p0, hids[0], n), Gy[:, :rg], Sy[:, :ns]], axis=1)
                meta = (fnp.reshape(_scolx(Hy[0], _p0, hids[0], n), (1, rg, n)), fnp.reshape(_scolx(Ky[0], _p0, hids[0], n), (1, ns, n)), _svec(aly[:_k0], _p0), _svec(bey[:_k0], _p0), _svec(dey[:_k0], _p0))
                Ay = Ay[:, _k0:]
                By = By[:, _k0:]
                Gy = Gy[:, rg:]
                Sy = Sy[:, ns:]
                Hy = Hy[1:]
                Ky = Ky[1:]
                if K1011 and midt is None and w3y is not None:   # K1011: the aging block's star weights travel with its meta
                    old._stn = (_svec(w3y[:_k0], _p0), _svec(g2y[:_k0], _p0), _svec(g3y[:_k0], _p0))
                aly, bey, dey, w3y, g2y, g3y = aly[_k0:], bey[_k0:], dey[_k0:], w3y[_k0:], g2y[_k0:], g3y[_k0:]
                g4y = g4y[_k0:] if K972 else None
                wids, hids, hpos, abir = wids[1:], hids[1:], hpos[1:], abir[1:]
                nb -= 1
                if tail:
                    old.absorb_ls(meta, Vn)
                else:
                    old.absorb(meta, Vn=Vn)
            w11p, w21p = w[(1, 1)], w[(2, 1)]   # K545
            C = Cn_
            var = varn
            if _k555 is not None:   # K555: the far rows' part of sum_a k22o[a, c] is f_a g_c s21_ac (rank one), from the factored read
                assert not SMET, "K555 aggregates assume SMET = 0"
                _XP, _YP, _lbn, _bsn, _lan, _nc, _hN, _pN = _k555
                _ff = (w11 - mu * w21) * _nc
                _gg = _u929   # K929: the same expression as u (before any FARPRUNE mask)
                _fX = fnp.concatenate([q.fx(_ff) if isinstance(q, _Lz2) else (((_ff[q[4]] @ q[0][:-1]) if len(q) == 5 else (_ff @ q[0])) @ q[1].T) * q[2] if isinstance(q, tuple) else (_ff[q.idx] @ q.a[:-1] if isinstance(q, _Cpt) else _ff @ q) for q in _XP])
                _A1 = ((_fX @ fnp.concatenate(_YP, axis=1).T) + (_ff @ _lbn) @ _bsn.T + _svec(_ff @ _lan, _pN)) @ W
                _wg = W @ _gg
                _A2 = _lbn @ (_bsn.T @ _wg) + _lan @ (_wg[_hN] if _hN is not None else _wg)
                for q, yq in zip(_XP, _YP):
                    _t = yq.T @ _wg
                    _A2 = _A2 + (q.apply(_t) if isinstance(q, _Lz2) else (_svec((q[0][:-1] @ (q[1].T @ _t)) * q[2], q[3]) if len(q) == 5 else (q[0] @ (q[1].T @ _t)) * q[2]) if isinstance(q, tuple) else (_svec(q.a[:-1] @ _t, q.pos) if isinstance(q, _Cpt) else q @ _t))
                _fa = _ff * _A2
                dgn = dgn + (_gg * _A1 + _fa) * (PJ1 * _c(12.0)) + fnp.sum(_fa) * (PJ2 * _c(48.0))
            dg = dgn
            lam = _lam(n, li) * _kv(K546LAMX, li)
            if LAMDUMP or LAMADAPT:
                rl = float(fnp.mean(dgn)) / float(fnp.mean(varn))
                if LAMDUMP:
                    _RL.append(rl)
                if LAMADAPT and li < len(LAMREF) and LAMREF[li] > 0 and rl > 0:
                    lam = lam * (rl / LAMREF[li]) ** _kv(K546ADB, li)
                if BETAADAPT and li < len(LAMREF) and LAMREF[li] > 0 and rl > 0:
                    _BF[0] = (rl / LAMREF[li]) ** BETAADAPT
            mmb = 1.90 * _kv(K546BETAX, li) * (1.0 + 0.0 * (li - 7.5) / 7.5) * MMBETA[min(li, len(MMBETA) - 1)] * (LAMN / n) * (_BF[0] if BETAADAPT else 1.0) if n >= 64 else 0.0
            if RADIAL and li == 0:   # K470: convert h_1(X) moments to h_1(Y); layer 1 is exact (z_1 Gaussian, mean 0)
                ra1, ra3, ra4 = _radial(n)
                cc = 1.0 / ra1 ** 2 - 1.0
                if RADIAL >= 2 and dg is not None:   # exact diagonal kappa4 of g = h/r from h's Gaussian raw moments (m = 0)
                    s4 = v * v   # s^4 of z_1 (v = diag Cz of this layer)
                    q1 = 2.0 / (2.0 * math.pi); q2 = 0.25; q3 = 0.5 / (2.0 * math.pi); q4 = 1.0 / (2.0 * math.pi) ** 2
                    dd = (-4.0 * q1 * (1.0 / (ra3 * ra1) - 1.0 / ra4) - 3.0 * q2 * (1.0 - 1.0 / ra4)
                          + 12.0 * q3 * (1.0 / ra1 ** 2 - 1.0 / ra4) - 6.0 * q4 * (1.0 / ra1 ** 4 - 1.0 / ra4))
                    dg = dg * _c(1.0 / ra4) + s4 * _c(dd)
                C = C - fnp.outer(mu, mu) * _c(cc)
                var = var - mu * mu * _c(cc)
                riso = 0.0   # K470: isotropic sphere kappa4 into the next core (lam, MM units)
                if riso:
                    lam = lam - riso * 6.0 / (n + 2)
                    mmb = mmb - riso * 6.0 / (n + 2)
                mu = mu * _c(1.0 / ra1)
            if _d853 is not None:   # K853: pure mean shift of h (central moments untouched): only the next layer's input mean moves
                if _kv(K546CORS, li) != 1.0:   # K1021: per-layer scale of the learned correction (1.0 = parent, no op)
                    _d853 = _d853 * _c(_kv(K546CORS, li))
                mu = mu + _d853; _d853 = None
            mu_h = mu
            rows.append(mu)
        if LAMDUMP:
            import json as _json
            with open(LAMDUMP, "a") as _f:
                _f.write(_json.dumps(_RL) + "\n")
            _RL.clear()
        return fnp.stack(rows) * _c(_radial(n)[0]) if RADIAL else fnp.stack(rows)
