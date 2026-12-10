#!/usr/bin/env python3
"""Three-seed encoder selection: native PST training, complete validation, locked testing.

Place beside run_reviewer_three_seeds.py in Fish_temporal_reidentification_rev2.
The archived reference below contains configuration/identity/validation metadata,
NOT test performance. Original native training and retrieval modules are reused.
Default: reuse the 60 hash-verified recent S8+MixStyle checkpoints, train 420
additional models. Older seed-42 ablations are inventoried, not silently pooled.
Run --mode plan first; optional --mode benchmark measures mixed training throughput;
then train_validate; examine the validation report; test.
"""
from __future__ import annotations
import argparse, base64, collections, contextlib, csv, gzip, hashlib, importlib, itertools
import json, math, os, shutil, signal, statistics as st, subprocess, sys, time, zipfile, zlib, copy, tempfile, gc
from dataclasses import asdict, fields
from pathlib import Path

# ======================= PYCHARM / CLI DEFAULTS =======================
ROOT = Path(__file__).resolve().parent
MODE = 'plan'  # plan | audit | benchmark | train_validate | test | all | report | export | self-test
OUTPUT = ROOT / 'outputs/encoder_selection_three_seeds_v2'
PRIOR = ROOT / 'outputs/reviewer_three_seeds_parallel'
LEGACY = ROOT.parent / 'V5CT_V02FAUG/outputs/encoder_ablation_causal_saturation_aware_v2'
DEVICE = 'cuda:0'
JOBS = 12  # previous measured S8 setting; mixed-workload benchmark recommended
BENCH_JOBS = (4, 8, 12, 16)  # tested only if host budget permits
BENCH_WARMUP = 4
BENCH_MEASURE = 2
BENCH_TIMEOUT = 1800
GPU_RESERVE_GIB = 8.0
RAM_RESERVE_GIB = 8.0
PROGRESS_SECONDS = 15
TRAIN_WORKERS = 2  # match the verified recent PST experiment; do not change
EVAL_WORKERS = 0
CACHE_GIB = 3.0
THREADS = 1
# =====================================================================
VERSION = '2.0.0'
SEEDS = (42, 123, 2026)
FOLDS = (1, 2, 3, 4, 5)
SESSIONS = ('S03', 'S04', 'S05', 'S06', 'S07')
SOURCES = SESSIONS[:-1]
DAYS = dict(zip(SESSIONS, (0, 29, 59, 101, 122)))
VARIANTS = ('orig_gap', 'orig_gem_bn', 's8_gap', 's8_gap_bn', 's8_gem_bn', 's8_mixstyle_gem_bn', 's8_fusion_gem_bn',
            'fishencoder_full')
REUSED = 's8_mixstyle_gem_bn'
METRICS = ('image_mapr', 'image_rank1', 'mean_score_rank1')
LABELS = {'orig_gap': 'S16 + GAP', 'orig_gem_bn': 'S16 + GeM + BNNeck', 's8_gem_bn': 'S8 + GeM + BNNeck',
          's8_mixstyle_gem_bn': 'S8 + MixStyle + GeM + BNNeck', 's8_fusion_gem_bn': 'S8 + fusion + GeM + BNNeck',
          'fishencoder_full': 'S8 + fusion + MixStyle + GeM + BNNeck'}
LABELS.update(s8_gap='S8 + GAP', s8_gap_bn='S8 + GAP + BNNeck')
ADDED_VARIANTS = ('s8_gap', 's8_gap_bn')
GAP_CONTRASTS = (('s8_gap', 'orig_gap', 'modified_backbone_GAP_fixed'),
                 ('s8_gap_bn', 's8_gap', 'BNNeck_at_S8_GAP_fixed'),
                 ('s8_gem_bn', 's8_gap_bn', 'GeM_at_S8_BNNeck_fixed'), ('s8_gem_bn', 's8_gap', 'joint_head_at_S8'),
                 ('orig_gem_bn', 'orig_gap', 'joint_head_at_S16'),
                 ('s8_gem_bn', 'orig_gem_bn', 'modified_backbone_GeM_BN_fixed'))
DISPLAY = dict(zip(METRICS, ('mAP@5', 'Image Rank-1', 'Score-fused Rank-1')))
PAIRS = tuple((s, t) for s in SOURCES for t in SESSIONS[SESSIONS.index(s) + 1:])
VAL_SCOPES = ('validation', 'train_validation')
SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
CAUTION = (
    'Retrospective fixed-validation comparison on the same longitudinal dataset; earlier tests have already been observed. '
    'Identity folds rotate, so a common selection across folds is not an independent nested outer-CV estimate. '
    'Only strict temporal validation selects the common encoder; all-candidate testing is descriptive/exploratory. '
    'Nominal paired 95% t intervals average seeds and pairs within folds (df=4); overlapping training folds and '
    'recording sessions limit independence; no adjustment for multiple comparisons.')
REFERENCE = json.loads(zlib.decompress(base64.b85decode(
    'c-ri}YmXyIaxM5*3iat;Y^&Q}=8yigqmgtmSgbU-(#|d*3=;nAPEEaTW>&ZQ4(7k_u^=;;S#&1Jh#-?yVogt06q5{kn46oOV{UHt*SGO5|9tyPz4;K|*Za3W{`=eCy?b}_kN^3p-rc^hA0F;+{^{f0&F??H{}k_T?>~OHQ9@ZM72QZHgB0KY@7qsrzk6Fh<d3D^-Nf`RKHTDMIexy6?{4nn!{@uzEAiKOS8sk%Z~j~U`02Md^1uH#`QL|6|M|Od5cfYvMfUBFf1NUlAK%(&LU81j6gI?2rKKcYb=4~4NVO1Et}->BgfB&CSG3SldM885$&{H7f&ti~bXE9rEwXh@Bqv%(AyCbVOf1@xv(ed-nzALdC>@@_H!qcoDZTyMcW?8@5AF7+dltgOUA+Bp^RGhR{DL9i?;qOj{m+j>Y@gq~<9EfJKfk}Zf2g1EAqio=yZz|{OYP>@di&GQ4|wr=ftTN7gb#P0>vwNce8@lF+~5B1ir*=Z@2oe!zWq_~+e&<hH+LUD;$v@r`1#}e`a`L|{O}L;{x1(7KmG83$8!6_ZTUNX*AM@IANTd)=AZxNPdEAF-CfNOwcI?!pYDG!|MK^LfAc^8<qtRi`2YRe|NPzW|Lq_D;pWr3&-a_R33>C+|M>sj+<thdclUS&g8gCjxc8qwefoI!aP#To$9FdoYJeHyiHUdbe#29K{B-jk?<)1(LmY-IgnahfPnac$2#-d1occc9l-u|ChgA62r;qt(NJ$I+71V1O@$LKgQ@y`|vfbQ&dUuN_r|;gjkMGL;&BMo=yU!o6ETE)6VKDXXx2JEvEfDkV!*9bU9)G{S$6I~?4E(1GAwJ;sC&QNY?*xD1E|#18j#Y<P_P6hUdO9obVye)*_n3^IZ$JDrJT0E}-QD`RHDB{>S2wiZz2&diJmYt7KR_{t2N?#)|N8ag-CrQ_n+lD>$L#Z0hZ$JC{PFX{r_T@Dn()Wp^3U<^{U7f>{s*LY|HGf?_y2bDC!zl7cmL1-_+j;-`yY;2ML!&%<QUB__3qcZ+XslI#dr76;ZJ|L`M=)&sD_I_;%WKn-Ny$!80KJjT>j_%&BqV#e%pNL?jvUO;qLb4eZ2c=cvP1A=H*}4ul%piPiJzik{HKb{P36e^-B%Jq})fCuVDb6N_$*q_qCR{KN`hX?^a5VFa89rf}+GhM;{gV$s3?7w;A6$=o!EN4qtr#u|4nzKfS|(dz@k^_!pn=uzc_9{XIU7k3oX`e!j`WO<66`aX_nAS9i`IKYw@_MRWh~+q;UT0_FMunSb~8q27<u6zhMEDh|ts!M|P4&hWeS2nHYWufpKve-$+Rw8KxwhMpJbUxwLPFLsvj@R9Xuc@*`Zhj*}weOxb{cE=tH>U?)|SKoge^w&Il*YI+^ffByEg*Fey@abHO@Ac}1M_c##!!2(29t-%nsl>f+%SuhZlq<CM{pU~5W?=PE=tGXbttXWJ_Fcz#f4sZ>2_pP-HQHCB{mmKeQMs?i`f9Ad8Dm}F-=q&$dwsRn->AJ_>G#!SUrqKmV6yK$=px_kYPYX;`&+f!TS|U4-dE%OZ5Z#X)xKKoZ`W#H&Gpq>e^ciA{q29Q1bwyJSG)b~+U+mZ{A$3j2K=iv;AXAa=9)=zHQ(Q=`F=skug3c*<83a$cz;`F+sriE*Bp|ox&CI&^)-j&YNo#>GkuMVTrKstY^kpSk*l%(28{JJZ{%vRzj=#&%^SIz?QhO(U+wkPUVppx`f8}JhWZ;Z)Yn{*tHu5=V6m^cB3IM>4VZ3P>oi@nM6QPWTQ%G-DEZZFA7!@b0?hWeVz6nZ!M^5)Tn+U%YpAdJAy)(aZ5Zfl6y$27zhxVJ4S!tC^jB@BuQ?%CTm8-3>T6EO)nI=^2K#EMua^4TwbWM=eKpZvy@|f&fn06%e*s&4%>%g_?XTKs+qE{^YX->GWPhtB`voPx8tkJCw!Hv@{q>t_JJVEOb3d*o`kOV;*W8b*Y5v+x^EKviwa(wNb-o5Wt_J!mHPF|5kE@mb=B@NK-{WekzX?-)wb54_{q5T5t8u;>=dai}UvoUJR{FnymA>Y9T+Q`YWv>6WvYc!V%Pq_UD~(dARnoRKt*pu3tLk#d!9{C)Q6ZBuCTKFP*^rc0Ste0aZQ6#CQhU3(=gQ{b`-#}9VIkgP%0ECt_@00M(;xof55If!J1N8)FaF2hzxm_u|4{MaclD>3e_Ji;!G8SvU*D!-PWfptD|Th(2EpCqUXM@DDo6Zi-U(|+TB)Qq`0trQ_uCQu67Oy!Yt`E)n@Vf@!j|Q4-#s6M){lcwy9QyM4L(3t7>hOX6oXKYgV4JMVLYS|gmNx8&DQyZgD|@W0U1bE80VbyN}pm7{&5hrdk~6ru+D2C<w?dM_UfgT!jZC`tnfytJ%cb420^q>FQEw5d+DSVI(Vl~Fo=yLcIu@F#t2V=q;p2oDFz|;>7@&PWhJy1%4m5~N$k=~=V757S#nZJ?@uv?{q{0=HRyz}P8z#!HfX{ijNhl1K?L%!+a?%-a-3oin)c~s5HM0~th7+DnI{>9-=~*BvnnVT42*;nCz%er*IqjITO<av=}4bK65;^GG!D{m9#>(nV%jN^kb51uhp`UE%7Ck|R}%Il1~W(<gjR~IlHP`sNJ8&bO#W`6r14NqOv*_mu~RXFBNz#%0XMDk_7sw!eToSmDu5-N5l#RLy9sdOks%%gt#%sCpjauqAg}EtpnJ$L^j_@*kXXrMz<J?B<Dk6?`fM2fMDnm|pN<adL5wT3v3{=`nK%xX^By$~axDw(oT4c(>yUXd`_*)Xd%aRxOL8X~huW{FPt`+*(~M)|TzBfJb9zu!OW-1>8b;Wwrf{oDz;1Z>778a)4=4AlsUM&pNiCozZUWXgYFc)yDQm@}4N)f=hFaK~P94V{96E%UPVvRGm#c?hB!QX=sld?8iS%J(#&_%G6Jz0>oB%bBa%<{U$6@Wuin(7Q?A#S$&iloBzatM;X!y|e&(jP;2J^Be?iavw1o3pg_@(dNcnEdQ?^S~4YTC5tRr>+t93Xq(Fg78&7qrd~!OHc|lL$kY{pRn{;tV1=4jvph41Iu8wmLX4aG(RLy*|Y#hJf%sr+kzRHq#b{*{`5-2<Wd^pEW0uhTel5_pi@s-)m>vL7HX<&B7jd+AyS>YZfPcuTpARBzWNW`U7xa(3XT-|D=<QLN9Cv?X<a9b6xSI?^RAL3;GWIUMrTxd<TB7I{@){a?+^vPkWl#wu=M4?bMT(20+UrzvBj=+~N@MxB+ai?`~J?hPb~n(t5i$958P@RxfM}=M6`n92_1soZ$95Xt%~hCP;16NrxkaJ2hN9ZamKIS7xyeu^9@&pLV*`J~KN3Kpr&!zdVpU(z=`+Q69H`XmMnDoIHYG9AX~nZ)Q`Pc>|!?9^cMek~%C7FpnER2#X`lBX!U&4mpn-fZo3$6Wj`WTJU`1Pdgmx7YCtVo+NzHhaRxGJuet{#Ap;PACf#q7=E^Wob&bm0Ps0%$I$wxKjC0DSnpKO^N7J%zpx*lGngkZPcO2AIcqRVAA&ho(MkcjWz1RTX(3)eXE1>lN1w+`jB%&Np2ry0U>Ap;$9%mGiv!O|wv1lm+Ycb|{_&&)Zz;%Q0mo4@v3!K{n6J0X!_R5Uz`VlOJF&2Xw<lD~W3f)BQ0GArV6_aqm@}BLFzP(++tnd1Jgf|a7>)>>QWjpFGy;0uV5B%;Tj(fuVipmNS|pry+_%#q!Oo|9()NUdk?w#T4o$@Q@|YSMq&wxrh=p}_mT2_CxbxU0BM-ox$LPtN(I~O-X8MuBFlJfYdF(1#INW*U*Hc(F+Ig&Bv&%xwBfs9zvQYC_)mwOL{YZRufJt=g)HW}zcW%kS{F!Sa+<v^f$v@ZpmroyWKk%{rzYgDUBZN^ue7b)aYd7e1?FQYc-S7iH#Ep>r>CMe<?thMoECv#rRk{WnLW#N<qC_dAWTP{|X5ET2Uer=Kj!QOMo0}(-lQ0y84Sdi&fBevHf4ccO-a~G0r8XwYWQ!EIp=~<jKkK3w)S?MglE@Te1LPoyH;ST@Q3PAsQc8wB$NR{VIN^x@QhyunzVyIL{Zu~`%<C;z3;65bzI(f#<6Uv>jd9tB0Pi0@7YzFCAOH2=_Jzy28p5ia1(fBfQ@#KE9-{qiBT8wK;_?VU&}69!A0p|XO00r%@ZL0PMfyNlwxr1^DRZTuldqwuDBk|<yXh*ac1<w8B`A?g@K%)&Ymv?5nyAQvIdsMAR&~`XXYH+sK2=*=t(ihpR+O-%l0m6NJ_&)@v!Q_js8E#&_zLY?@tF2#Yi`o08jDsX6)bANuUMjhKJ8V>1xDOe$pr>JQ6<&sRdPuB{8A%L^^R=Ftp==OS2LbmnxI3G%0M*@1PDw-kz_T^+7N|HkZQ11wNT?Mjnup5moO|5i^E(sS46Uk1XhGoTG;HG!rNdBQZ8Oe_=5^P&?QG0B^9_}!<I%;P&HvHn-9W8M@<P|oPhQ?Ps+HeobXL$sxk{xOE9vQ)*udDBn;hNja*>FU5#8|;1e}cpTS77)8A6b7_qcc4!OeVkafW~;L=o}axr+J0;!DWXZ9>%HJk9!dh4qq_BmS3Qc1IGf-4n>TY%szYh|dGinlP$84k~7j5B*Jn}h*3F4d-#)Ur4XG6_wM{FX`@>$S<T>81+FlwB6us0>@C@E9s9lfBAtxWPMoUIxoT5yj+!n@ifOk_(KutC9;0e4<L4GpOWnP~c0IRG{M?ASYSde9G{~SwylHE?RIbN0};wlvtF`HK?7?Atcy?7?Y|^>RBpDyC&EQ@<sDFusEvLR$G9IT2d$!buLkA;cd<a0~F+vg)U&qg04OXS7=KmwNt88d_re(%}bRN>`n|SrmRx%q*F~EQ%lMPm!l|I!5}FBL%fONUX@&6#9ftKVBix~l1{IZp=TsZ#$y$yT81}Ct(uw*7IpEy1z1a%LodCpL<VjnJLzy?d`(&uI3W>sYou9gq?tf&5-hQ|aA@Sc%&C+L8G9^-0OSDA2-?P=%1c)<;nHWy!oeA8Uu(;<Y-ywdJ}yQYCsQ?q#{r+fwRIK%OltfKgaM2}))2F&7$^+IyRi670!`SfkqeBttC0%~{6yr&EMO#M&q!t^Ag2bSCmlFpU==LBMyrhjs}VAK_=TJ*2xK5<YfTcaBEu~JB>6T=C3ljW#0$Md2g4v0%R9n~Crhf7g1MAT7cj{I7NbNMiz14EW2~MM7)8q4P%>7pqErCDMiSVml!B~jU=4Ul*+lSpI!8ln)Rb&mb4GY0e8{vY_p9Xm5%;0w{DGf{+$^AyBzs8G5HPSeV1vThB8>nJ0*bT(_7aZAX0o7g5^qmUXe%22l0_xZJS^HgOCxuZ8v_pML$eu_3-eX1P!)@yc`mGGQo+Q7W<@TcXcT}3<|QUBFBPSQiP)yw$$-6iLn`@ZKtFQD*kN0QN?3crDXTpenX!@-03bXdX4M0qF?_?9@72f!M%>lN1qOa1a<hO&hMq>&Xfgo^TVQVBkyv$w4YcgHqbHet!UFWr$RrX-odj~Gh|g%9Yzx`X(#YN1#+MR`A|gz(1~moK2N0{lS>{}#Vs^5s-f68W47VyO!hxwEL$)Do(`{8k&cJIR6al6k_$?MNWXdr#r%CDP@R}^bT41rr<>LVKgz|Wksm<=^HuFc^ciZy^ej;vjGPjKdRU4p=#>%z8-wlsfg^}6^Sq+xH!qP9%0AfcGI4%jmBBKVLtkBsqOC@)58?Y?Pao}1o1O?boTZ#>1!6>69D{Y3+0D2=12{&UfeiamkU<)9<+2%G%XUVFNfxDb-AQ&3hIaVMRIJy$>=mF#y&d#@%IdD@nMX-_RsyBYGN-i+sKDU`a@Dp*HB~+5rYPRXNVVn(!nBWei%*w%W`|OOy+EYR%?@Yx<flvT6i`O!_s-2J3XcF>;2+&KN)%TGbxSk|^Gzy&FIp}^8@J}rlhiL&w0;qyX0wb#!Os>EaWZ}}9svHc++Yz8<pe&$iPB4d~l9{WLY`m;QDwS;2&520K5M^LNyeWXfc`FUv$9})Pz=*plxxm0rL~dw-FuCt&q?HAvhH|z^!BxBHO(CEWlN%)GOAf%`fYyLPR+W~p{&aB0kv7pK^0PE@C%0)Ve_xG{;Q2;1*^0`d4m%?S6Rijayg~z15fHnTE-I`W*a{f*nz#M7#(KkNMNrKd0zgU3hXvs&TO<QNprvx5R%;5_TQs6c7(FFjPGEduuSPB~;=YlbKkyTAn*}t|blJ8Yc3!mxT*l&(cr<teX4-gJYk);SWJz!wIYzJ_U}<nZ0lgJ~<vPsL$er9qTHL-w7;YOeLXsXPMPN4I`l#|$J3$&2qh*_$cEE4O6(eEalWTh0ZTplYkX-gaD1=!n-f)~GRVlnKHha=sW4`4EH({em!3G+3M}V-M+8-rfV8mUGTwvfQ;x@Ddl5{;J8H!V}y2RnfT4DN{;9LL)T9c(L4(u8Z#(;ur&s$kwd|3nyhg4xH>nxSrNp3vHN#L1WkXQ(|dhjX-uf$u&a7ZosCXzQ6=D>j;U=@Kj_+(($Wz5NLsibfvRXm%<djN-9gMWppXd!b|m_?2;U}B??u2oS$J)~-Y&G52dc6R^n_5vgBs^kI#KM}cEKqVEQl-*KE4FC?;!JDtmWZ|95PQnFL4fK*@g4rxa7nyU)6`BZAmt2I_O1!^?c}Q|6xq(GiupJ6U1n3>`Ao?g884pwjvr&r(H43c^Da9U9sR~0LVyv(i)V5X91%bCmTaAMiX~Nj-II+fqkBF3;z+(p|Qw$PbHYUZ)L1||tw8x44Ve$n=+*Qd127V%Pvw%v5zLA7vOcHn+CW2UJ(s*fjmn-N3uV9jafZ-r~Rk)P87F|M2p0Lo<3ker5brjmiZ7>14TIXTGy$C*YmxTbogrCl8a9IV?kaXoxU4i{+K1(JHU=IKtdYju=z>eeyh%V)lc=y?tX5m5s%ZiS$T#+~EBz}mffKO6ll2StfN@-<(1ZaT~cQtZ>fuD%m*d?;kdgKPo8D`#qI7<m}8I!RpAxi~+1DD-OHWE*0v<li(fNK~~<FzOPph=5)D!G%~c(7NeQt>b<<Ycq8MDjqiyjozrZSqmWKxi@?EC?i^1eKhZ(NY$1J4~)q(y@6i&1qx=BZw(BiczQFIXZ|H2lYungjzNb)!Zz+V<j*L;J5?m_WTj|!{qY^ej;+SfJ!Revyw6aeW)ZXX&D5-IiA%3D^n=!Tr~Ux)^~D+b0aBNd~ERQKJrpjVU|knWH$l0Kcp%=Aic^8E-2X8far(v<i-Ndh9CtDgE0)}IryS<YqB(ej3PP-7Y4XjatvEEOlfgNa+I}LiFF1Kk;z0aad)i5Or@5bbyWsHg`xI-D7nChcO+cQ9{7pa%@S5J^q?eg4^X&do5xWg5=on2;KXCGu>8Qyg@njXi5Nf>Jw9a>fgzGBLOVB0C3mu$0%}P~u*?nUW6e4mOkP#KaYjhhF;l`ch^$(YSSy@BT{HLeg1It!dwbhdJcfvV$io3H_IP5Mz({0lnGeHLf>VXrkwJz4hZ<LjWiA#02Dn!x7Z`DWdwc%CPsDB(QOVFzNk>W(AR}e3gakCkf-4!zH<Dmz<Y6eAwG_aCGzZ9`lCdNL)@}{YKT9QdvKv_x^j~El24w)1Fql}1<_J`-8Oz5G<i9u$+ZUiTFxv#IVY1h}<+jaka+a#5NGfDJE4-Vtm9yxz#C>toQnk%gt1306kVP(*IOR*_K;?iF4hxL9&u-=q{6y?#36(Ux6AoZ)!dCVMpf%oM9SSF_Erz$OY?Dq|*SL3^gL1l}ImSWI?py#dU8apnLYEgibR!$?kEw(kGNLdX%gh?!8Z%4^XlKjPI#5_r&ZnrUf{Q62D_b0XyB#R^R!Mj^X(eYb7@+?&&;jd&pk%d#q8JUB21FK$N+FfZ2Uy@YE0Nrv1hl}2`(erX1D{K8h6*qz%H9p#GY&eyD(dVU&@%Td$x=YqusChfR$7AR_C*^G)FuFO4>Y5KR3L&;XFE?Pck&yjF?lcqo)Zv-wZi3UQ-jCSY_@@H9sHjG5fz*y5?qYbM5!*DDofl3lhBAJES}F<<#`e60HO<5i@)F&YqAokr8bvrf^+qzCEYk76i(9yvp)#5z=-?XiSq|Om*1RHC%x|y9BwGeoW@%$G6G>#k^PL$(m_436jkyZti&%FX-26)B5e(z=fIn@baE%bX%S!uMhEm#!4EpD_+&-G+)|5CM%W@uxg-*e)0YIiA7`^xjM2rK<#r-a)dH4Y@IFcs60@or+=9)<5=@ZBga-IhqTn?MZ3Zv#1&@^Q&`BL|$YFsI_Y;BU4}31cIiXJa9-3^*%aTOo&4d!outS@ii{x|jAt@oO5KRgLZ%tImK_{I9DQ6pM^gNZ^otp-J+F-m@=BxtO02o}3hR;eGxWvqf#=Pr<#RU3az+U0hIFFk5lw!wqW66bp#~^N14GQ1@lL1yVP#6G;gBR6&@XhgYR|#JV_R20&wopZi2V_ewFyj8XoB0EuOK?tUCUq|p$nkbm!9vq2w$k8xK&bh+B4w8#ih{MC3CpqQK()b&>Kq#|xxvQ_VD229+{tiatww<VbG}h%4igb8ydPkaO|=4O7@**sJ?Lc+?Aa7pX%J+y0u@u+`!@=Tf_dd?ADnW{A*>{u0}}>a15#0v-Du1eoEdLvus|GRk-?G(D(d}bxaW_!Zzkstd@jQ|rB2FTAP9n#DneMA1r-ySRzRi$MHN$#5T<oNk`6||1Hb5$Q*?M47~a4qy<jKj9KG>iR0g0uNe?3q2G&Z_8r;7X*lmu&HI5HREER8~teWt;OVwkA0oQH2?h5zEyC)Vtv?$>L<FM)?$eV2<IpC4R&8KztoTts;1c0n~1MvXxrTw`;3yip{lM4*|R1{~4j7iZu4kkzoLvRZXOH5Pd!>~Xq(Yh>S^D;z$5{SdsW=spN$_&jdoN)rssq`$J+?}7MLuA%kh#F~5<If=bGPGI@+h{ETt^zEDfqSyB7no%537LX#?7+4uj>gQ}48p<5VNTTyJCA3s#YRWfxK^D6iUBr@N@YAHmC7|F6xL)F`y)XMjJQv6<`4W-6laOUH$B%4uF^ym)c{Vm2rR<MPp!sc0hSwJN#=tifRoV*I0nucq9U6z&VmNEd1i7a!>KWYV)ChSf?r~OX#o@P<r#}22H;p#Ipim}<_XmTJRb#N_^O2_#CG|WY{1>3^*R)nVo{~pN(p)~bcB!9ftLUZ1|?yWDiBMECXp}2R-tUk`{CsL5qDK`fq|cj;Vht%%5>9#xIPG%vG6)l^3r5Zhz35<RYGbl3*Mlz5ORf|5fzLMkXuD%WQ`z$vvhJN#Yy0nt{PZpSAm^;_C<MH7+DmZTjP9UfD9s_vJ4jCpbpGl;mL%J9i5DdiLX^nXaE!t*O*LA(q<q!&MOfxSs}swriw4%jEJUl7Q923c{^+W5ykl<?&{<M13wkTS>i-kk97~HH28#9RVqlSoROSnl}N&BDiA}?n&gC230$L_fd=CZz$)C2MR`9<C0{sx6HKwrRfbMl_{h*ptKiw9>ns{9xQ{sn%atA!P?^A7R07&pWb$_Mg$I`)DKzc{s$nBce@%vov4$TEc+kij(ICLB6oL%`R5MBlP-beywgZme%pP$+U_O7~r(!sZ90}{4QUrCQ1a_#1>-;d{anQ6PLGF?ef}2{2z=!2+ZjiFePRNWk&#5g%QroSQbI#v@20+|O4`(e(6-*9_0zOk*%R~#%u@Dr<e`|rVQk*=?`ypI8O9FXp>0~iA*9sE`9v}$h3<$aD<TPMd42tQ1&`H(QOw5k==?b*T0rgo8&a&TiFEHY+PA)L;Q!$(+lFNhc?sZGDF)BQDQh18YXGFlP6U0_UlgTPkip)t8XQdfwWHd5><^knYCuZs7?oAv_9{Fq(ClpkeY(9vmo$#<P4ggIA%h;{vkU(20sX*T7pt;fxY*X8g1Uc}I2ymi#dld7<hv48Lw6Y)^UReM%#UUK{--4ThiFgx1kwXPMi~DtQff4s3LGuTGDuzR+vXiMb;)QE;jbMLG;c*FUu1Z0ivYe95&T-l<R&~zaLiU9u8&b{IbCyo-rZ^UyQUX9g%GLmptuu$6FGJ-l;0O_k%8=g*2&}DaoX(jI41|!rQ-q~(S`KF>Ksl7v%sR+dpg=G=E?Agk5XQEoIKy$+L$G{yAtw`rIG|G1{1NXc!ZLf{r=mC~vy)Qm;0QkeA4>$}PR^E6eboj4g@dsb&YFzQ0P3)qR5(r!z9+(vsy9m~cTyZ7z*n*ImDI(8af%^JP8BSi1k;de9LQ+P7QdF+Q3YWT0p?t_>{2I9jhS4;EknyS=awq&Y+ADLiy{aPLYIP<y-Z#yRlM=+8y(=95|Z|(sVy+#ewy0+fuD-vEO81)^+G|$lW~+y$gYK;d2y*+vL=YwH83E^B6$PKt+CQeFcD-f3-BSQ66HKgCwJ$mNzeHpFe(7M9C*`_%QVW=bO}Br3tkB%Z1}(*hFS{12B{&rnhFg$tX~A4i>Su&0ZUs8K{3FLT`IBG#*YnU!ZUe??;z0T920bk@75ZaOOX3H&H^LuN6hCB{8SugiDNjuJT+hsA-N13+%tj47@4&n;uA2QmQTjpqzxwn7Ff_w7)-)@C#eZwQ@%iP<{ZPp7$i9#@vRNg6)a(nH}fG%CZG6C_BlqwrAL6|8xv7Je}xaEqPESX$%Zl?eq%imNd!D&!(?j9$`Z*yF+dt}=EpDzz%RKZ9qx_!Cb54LXMqv-H@oK#{8SWYiQGxwGn2u=_$&4*p%R4}nAU)K15CPBBbHsLhUp^>JNoeFLIR)HVq~F4c9u@=q&UW96)jgfz(O%naPY$?7zj^53{9yPU@U}`)^I7KYy(&>b5N}<aN4#`7UFWrz<b(j+}0S$rX@%))EYgwYy-J-zOhf0ycB~Xn7tGd{-q8mGO)mi`?P!hz)wYSmN<wLdOB&1z=AFKe@mqWuscz+PYMpkYba<GURG~Z3;@lItC?G1C17{%5aub((#f3^r}zZ>UE$tbgEs`H62)hsRft+BE|&*h0G9>H1LQkS`bt)%5R{Bol(emr;As>%!OQEWo6z_qpa_A=Rx98T0tZ>LEY_qVIhzz94zw74gHo#d6EGGSabG9r5ByXVX9+v0db>D^5@#<*EGlYITDWDOtW1GxPiE1I@&vgiDReD>&cMzdJkU@QLyv)3I=PeL;A;Tlu~MqAtvF$nE^vpMU?ZBfCRb1gu9&QY2G1nJYbjeQ0BuUsc3Hoi6E{5YxoA^b(fmhREXEuf74QLmNI+|C8{WhR06EK{_y&XHBkfOATVTZfoyGYBKNZEXr=mEi^2RmsY6ED|(O`{18*LDLp4%!sHb6=(Du-096F}vG;6MnpCk7p7>Eup|1N7h|m_mtOCCO1J3koZR@CNJvzN!L<QQ|T?u-s0=_GDP^TB{^e<@PpCancf}fqTJcIb5z>c!xV!;5I@Ucvg@TOsh3Ea+D<jV|&h}RaqK&Kt101BktSD`2#-{#aTcneeVn{W#O}uT-*lin{$6kb?`kQf#HcX?DJPXKw=y?dDL8|7rv)?-<S=`Q6(V_yIlVp!1zR1A|~=#v{GO!a?pI{JSo^~p_HlAoCUviRi!KffJfu{qFjM-yF_$~f<%^BMBW*I=BS5|O%s7CfQ#f1pRSTCyGEcBg*oO#@B&W(eNp=(K?{tyf2@1{z~@pNp4n3+Pr9B?3J2T>Ct#`vV^hol4e_BIkVQbr<U=f!Dll~AN`725+Q2PwQgZ}4GP87YC&dBGNMHkvvgc+RBy0_Q6eXIfbgW!C0&50N47kj~E=6C4>_ohcCulo&65i7>`X$9|z(iRoreK@rB3(7Z5AgHG<iTef{%x7uvDpLCvr+6n*S)}q`*~{f2R@hLoKh#dHF+h|I%l|JOHE3G&T#G%H@31hQ3RXha}hC-Z%qJ1CNf;WD;M6#qR?jP<W7pihpHsk2`yahCJC5{Toq@0Y0j+?aET&h%?Vqe|FZICug$H&7GbPm+fHi6zR(Q`9}vJ{i8q;}CeSvQjKLD*<M{=U(1QvVsDT51fxFaIbC`C&>z+U2eyxG|1D{KAPN|c!>%2vQ<UAaK$!5sD6Zi$^O9PKPFS8Hedwi%d_y|?3K7<BnPErAXg6GUqO0zq%Qo;IFR;>{jD%MLjoYjh9C0B&x<{nXCJ~PNBAO;sHQw)Dw6aW?5TZ<gTHZU?WaTg0gxHo6Ta#@AS?U6X4Mi_1^0|Lh#jtbYGfudz^NemQZUo2?$i2JqF<_~->$2p}^Qul0kGcBcNYfBE`8IPC+pok(M9Ti;!#0<@3>oiwY3t&0|{M&H`Or-c^yL*aG?&LU}NDY8sJ#VnfESuwFKt>eTQgK|2utY#!65iGtWGI>oN^o(b%FAindGn^T^4z=HH-{O{(SfW6AeY<<C+WqSIYm);k%6H3<gf;xE5w<iS?}NOUSP!iRJHj7pUZJhYA9t-DdB~QbMQ@VGCBbw*K)Qkf#oGmIp;zwPHT!X+o%k%jMSQ|#5%B}s$NjaIj3=~)tp<Plv7s1IVn-ONuYy~kzCS9woov?d~%BG*TXxC0wiZb;{zI<N<qY0Vt~WESHN5ZPv~5L9!aej{5i>cf+<(-LszjJfu5}|KG~MJ&F21GwfQ67vEMy=;3s1_=0r9AG$ptOjsI-n{HN&1!f6jcQyJ0$fRcO#tl_+7J~<5BiT5yk$<owWI=TBa4hTY$UVH6~0U}GzHCc>hAf-j5tPQ8qslfFnYSm7tS_PJrwpr!29W-auEGYt>Kxw#6A@@A2EhvGnkzBhX<ifo?DtE8QIdSvMX2}?d-{<{l<_nCtpJqOP;3s1_3+SW~-BXKLf>9f+V{RxC43|Ys-W5KUsUcklF&e-cindsvxZ*6g`vp30xTaY;xw{um(p+gof>CmX##SJ9PNb0@0Jrg0oejzOkZpo#l0tL#A{RqR36CQ>%)1uQx0K-XO5>9&4CpeSO@;q#xMQlac-~yK1qRND2==U^pj5ej`vJXh=8w3~yyp-6WGrWiMDuRc9B@%InTr~t7#4^KCO-g3w-ms<*$oIF=wdCE>`DOw4M{;j2F4Sw%u>poEGHOPZj(VSrGcj_-Zk5d%%NJY2A+W>V59@#pO}@z-QjY^x?!7w-)$R8B?4}i@hGq-!s63heWJt&A80uSO*U5IlDZ})-aSwagd|rFM8hdI`^)^zA8|i{a{j<i#&VW0l-=FM#AOi;CkZH(p^{1yH%4wwX#i&6NQ$ADBt-><RIs5|CToo6C|oOPmQL<2IiQjvhO|1x1kzBAOa)Z7Dn6CRhtmq#T9OCEEkSDmHcPx+?~KNjZ0|0@LV3I;a@rkp-N4b41g;A3VtlJL7GJOkf$xIgFEa2DnBGzWZe-XWqFi9aeU>wS;3s1_3+SZpk(?ZIw2}*y6AU6R?+}a)0;H~ZE%Z>o3NAtlR$Lg-Y8qfnlLE4V&)BV#a}MMvEln=50+sQp0?ZlcRRlicynmtLyr^(M&XA8zC+^InJZKlz3QUUG?mr7k8k7b%t}rHHD2;?k4vt{5oXsf!+hv`z2BeOKV8IknwTL!@jKC@E?;AgV#Qg-y`2#;0$yp++SN0GkRu@z&Yd{+ZkPO5FNSy<h4hhO)JvKae^)+z?L^4hnb{vod=b6gZW+~<FexHr2b8|8hpNIA-C8HdCl&eBgfPHD!u#@s$2*3=fVVJn0HSZ(CRBhJ_g2`yU6~PDpFmswu4_c5n#hoHc<C+T*YcjzS2^j$4d?gF3BO)9`4f{{zEHL7(QZ6v?ld+s7jz5@Qtv`5VDMIiXu%&WFK;ZsC#ll`@tT(Qe#5H;wcb2Xhx@a|CbTFJYX+dU|QtqTVUh(wF<^@-Q5iT_F0vHw>NC$4Mp_(!U3NVZ<$|7=7h3jLQA&k6jDP^@V_=@|Uabg~Cfs|CK#avdD8D9nqhkt3WDjx^*hJtd%0Nup>o8AkIxNj-v5By{_X9-K$EkMb|-eUz&3@TLN5(Qa!yV2lZ<bv>tn+YUMWZ`h4DK2VHHV=VwrPVB@+<hiT79Ct50q7M}rUYBS+jT(sz!gGr&rxlC1db3uP<&1>ahY}IUe<Lgt4R$WY^Z41e>_Jcu0&5U!eqH9cuIqSQ)G@@a)jXlh*kkCT0<!6fb$OvjJR(p=MVg3G-nB=>~?)9x?~G}XFv&)7u7}qauZX)3KTvzE~pTj2SSfj@sJ@iP;W^n83WAcET!CCc%WrIDoG>+fzwJXf6fx&gQ?aFWrp~khs7!Dj&GTyl#KxCBv{3EX|<ZTswftlj(qgGWwJ0&O}R|jH_eST;b?iq!5A5pip`M{Cf~t5R&_wPruif8Tgv$ZKN-(iLMd&JeAkd*BOO=bb=*rs03~z5axUNrf6i^sD^{T|jW{oww<DTMqOu>-wZ7oK=N!wy_t_W#$tVcJjp3R!fe$T%b86L0)DF~A=A5|~Kn3)$n6}_NkS_4Y_HK>>I2L#}9@UzV3LKnu-WQ%@h#&_MF|pk0y(Lw-k1<?^f&^0Gic$Nclnacw9}t>9@RJdpMVgWHO0-lRxb{(%hHHG`*?BJ?7L)VK@i*80E8H$wIRV)Oov`9_QCu1<!2z{dO1YEh6fOmdMFKn@6s9&MnC;L&WOL@U7bW2yjUM{N1<^crc7yY@I*DMa-9EkuAZ+l-3PsQbOG`N00#PyrK#W_l7<gUyzG?zgNIEb&m!JiiyaqPh&%PHJaX&$5{=iR0bQVxb*VD<QxvZfGC38hjj%#QWy$M{{98QSaFOp9Vz}+NHpyEb>k*kF`2hWl0ES=oRb7FRYL>jh1IWv@mf(_#8I3_#zre+Ga+w@$<6^6+*!x%WZ$fd7~x2m(nSaGA`J+Pb?+zyU%0F8CEL2C#TJb1}iE0v%@`%1MII#Ypc2ot?ON;!YTJGK~S5By|2XOTu?y-Z5RI~8k?^PxZ(QzKVP=Ab0>v1J9p0fuKFNF8ef7lItLt~S*YBRJ$NrQFSPI9s!oq6FB!^MRv%kt;ds)cD*vZ!huh@OGaXrh&M+8NV%A3o^DHI_Le43J4cLkwM=aDI2x1+*g1b+OW}2H3Y%_kDpV)StzbL%BAqr{)o^5BkqUJ=MVg3JZF*9V!bdW3}ob<7uG;}k&k&gEx>b<pu#(iPFp^wDN~f*a@qJ24A?r==)D(DT6a%T%AGu?C=h+CqTm`)*@A#+&8PM-+W=^;!~{ztBpF5?QowPF#$91jh6==9)>;cPYwmJdEUbwSK59HtYldM<w!FW>6-yo1i6O4F0Hoqs1&UPF?a!oKV8nf;oImiB@th?frIB5pV@z~a5pjEIrCE;f3BDvQh?<iv1hwQ6i&{cUVJU6p?oP(Zth`jiSADv>{djj%>iz9c9|pNb%-c<6rTpnO!4rHh1}%BG`}huW`S-W&uHOHA^YO#G-|!^=F-&iK_wMbV@vi%an;bus+Y%q@llR`$PwyhX`{_S#%I*Eb?YnpJf#tOR^jhLKpFY03%`7hrgYSm7+&s#Jrz$?goAevLWSD=J{=?npy8gx8$B!)9AAbJ$zWz|^FF*Y8xBPRwd;iC~kN<%?-2d=Tw;07kegEm>9iH;8-eT4tZrg2MebHV0Mg72cT7T1heZXLUs`q?X7_!DGS*>Yh0T=-e9k<|i(HdVA;Gi-<h-CQePEuNN2lbk2!%P%l)j`pIxy_Z0%I6Y)6yqy5AL4s{`Jeyvhky9P@80}Q3h~B^|MB;4{`mVpFy|TO<kye9ydYf6O8w7=diP;?g!>PbM^^w0?(PN|wFr6M`$x&JvhtM3@6>ntJM$eu;y+>DDl1g}_-Qp?8*$?fD+~4Hr9boHtDkOorrIrk@n(s?{jtS&_xK{r?L&>9SDMQ=)#5uV{yZoet1m14!`*Fuc(b|l-?28md0*p)H}8M<$N!VweEg-}y=fosevNnK&8K*KcmD=@_2%K{yISAya=U-?>+QqOw;$eAsOy_yCE^>l^slqLFcN6;T62c5os3>(uD@sspK(syl3j?FWJ{Sy7EMyy$b}%QHmWvo36YWky2H}qi5UijuQTd9KAy*h;LoEa7!;HZ%3J8wZT%J6Jxt`V&c6Tj+pxzXmDi#=c#x*~ydrpR!(vrj@J1xvR8tOQSiqGiN!&K9*u)u+;3tmtbiDT+YXFu}{r*4h2m4d4m%xg+F$a@8$rwR(tP`n}(!4j^x=1m8bwOHg*{!*slTrW+Ml|>Q=2$Wh_p4E7czo_}MwZ*!i$+{K+=F%%&v|n&I#?61+RY}NG)%h`Aw@nBjDNVHxW;(nd%wCTu%1eqTd092i_)BLo=3%9%Pk+Iv2d=y*j!6ERffh^N{|?rAQw55guVMbtl-ss2ZgyA=4bT<m|~lqH=1jwVZa`6n)mi8!|&^o1?(d{I;f9HLrdU@b#5}&b_K3>oa1tTmw&jqx&3haaC5V|DJVM7so}zQS!M~})e=0B55cwsk_u5)Bdg(H2Os&1CIH%U^B(RiOtijf{QT2<7@}cCtcS}Y;5yB4SMX-sMXLeQ;T9Dbg9_JB=41chy#ok#$yg5Tfn-FdfzQ@=&hhg-RBmPG9tP99GTfsP%)i{+#SedZzt+eU!T)>;4n~XXp+?(`#t^tsQ%*8_%#0Xv%&k-@XT|Zeq3bWOBe2r?d)a!fZs-!XacabQ1`xf)_#2iL@6(hbiCc$}(_WP%;G84}OC)2c1X~)y_#lt|A*Pkz=sXfX$>$Fr_)YKLt=%xJ!K2nvDHL+7u+7R-Zoxx=u>!IP6;2UOlXvN51J7SQSmOLKa;b1?t!nFmy!&{Md#|TIgR;aRQV7X%Ki!12?MjB)Bq)2sFI`F{vffqV$}_HtsIm*Be6V?a%lB+;6THp4+YfcmT>Z)3w9oJ0q1P6iA8=)<`Ki}yDMONcGLjoN5+>4s(i^U#r6jAR<tDh*OQAF<D_|FK=V2oqR+v$So(_xs|Lup*dv)mk_CJ4xYagfQu3|3MQsO!(!suAwBVjC{Kq?a?Ei`1WJexAzf)+4AFikpCP6q>lR*DmQ;^S~I|LX^Ih0j$(ih<928!i@E8=rB|oY{ye<bo^;>mqQ02hSZf^uUIgU1IXrcVvUX9_`Dq?^!LICyOx1C1R;CKet8*OYkFJTdtGWV)dL>6F4_LX&7<XTRg1i7HCigYL7PMKED5i$y_UyhdG5yfVwJ<8wwR7CEgk}T=tdQzC)p8RWRk8!_0|uqQS`HyMg$MTi^6EAl9S3hI<Ji_~N3=;Lub9gco?uwKYU6>WmQ$t&ly8FlXW^KAa4z1tK?4m{0Fu_BKr+AK3k_5Heo-yZcWyGmd)muR^~8)P1wT2X8(DTi?C;JziWd;x}uM_XspbWP|&{{qwpV+~$YR?}zcL@6GoNrGZsG<X?Cxe=ojgFY*Z}^5d^VWwY<)@XEvO`}h2BykTgf_3-g74}s_J>3jKq<j-;-62q&%+^%uD_+E+emm6UG1pfT^?|*%pc%eNx2RcUZo?)qHz!l#F;PX?xc^^MPQsVnS63Yx25dhLU&i!Bgo(-@Z-rxl$M8dQNSW5+l!O)0refR8L+H;{*x4IeL^<lIJYuz1~j8*)b|Mj{1`seq<Z-y5%C+Mu+x0Q~z?_AE`zFSB(TCN`6IIBIkP~MWwmruPd8_AUAG{T^B3Ii4mh!En?!dT_Eh2ho;@~AI;MRA)q4DUacZ0tE@0}UAz0EWv7%azc+kPST-jqc0FZb|SovT;*n!$&YCEh1-!hjMW8K=qwPG_D`R%Sm3|A~K5!!wauLWIz;j0PGK2!tncLfj2#|Ie1@q#Wl2?XdKK65qK}a9{`})7R?S}sAm?%yyBwS7RHd#H)+-Qr#{zr7R`Qxa>7M(fM(Ew!r=5MZb$)EK%wJ$!qY_~7{qij%9m^F)f8o0HoPM`Ni<B}hd(wbZS@zT8C2k`nsLC>+pVX!Qx$_Tt6Np2bV8}lG8vVE->A+kj15}d(X?JKC<@^f=qI<)a@xxdR(<9*%&WQClZyfmxteut!6v2NMydyy3%6xrPi;$2E*awHldz&%aSsQv4L|G?pTp06DLD0D$<S1)2V@qw1gzv{vGRgZ>JCwu#YEw`e*}C9oGy@<+g6fbp3~kP-u9X0mEqNv&vKG+<OUd`h}}(x<~;{(VuxXQE<F=oZTWP-yPoQOycr;x@#L*GlOiSOiz4mS8Cpy-{&BUClhy_`bv2zEyB;hUrQKAM8&-D48fBfZ7X)2*Jp49r9olJ+sTW5@MF7<RDx3*GYp#o2VS(M_Pj{>=^bT3*Em_dZ$aQx!^5ukKwd6nipi1^bL|$<r_Vv#*3xm!n4Bpu@T6>O~0h8!Xh)A2D#N*Fh216KU<@nQ|N;dYKvLOQ#>Wx$?1W9&#)jVA?__-rww7SRU=c#1lCdo!lTtuEA6K#glyUzNrZxNXVg`vC`LzP`=Y%d@mNNF!NKhG=-dro0^<*j#~TXPCd%iFdnPc4PBYKKMH64`65nr+!|L!@boMmxqKk{gw2wx!!q6X04Je_ouP&|<Rifg1#Zybx*Ydl>$imN28cY&F>yjdv5(B*?YP#bAaG9+zcX_sgOKT{S&9h;|fO3j=JYV8Mi?xwJ^*grMtmS#Xe%cdbDBgXx4ywsz_+J?J`F6x^VAcuM$O*W22(2gKrehtz(t^K~&%*U6$GLk<jwC8N0(^R{RXN}aIJW3!hOc9l|3H70I|r~#lbQj?dqgEJxSI$0Lpthe$o$^9VOR_@GK7I>X38YsysR-_ym)rq3H=XS&HFfPv}V=gH2%9vr=0vd8NC8r(Xe?1rUbg#?$uP*XBRWd%<)kAwLKz%xa*F%E!=Mv0>$g9*-btd?g&BdbOa&cc{<TZ$?fmgE%oGI^t+-Ux@FBWM%*xOEic4N6iC?8f1PKOTLg%ehu#-FbiB09M!oL-YPpi<u>yZ(?M>l0B8KTjV9IJscRtJOoZnz&A`mHpz+rG!`y$Ev*BGA#=5MJVW%EyomWI{Dc_eujvS9(L_IrsH|&UGCb(d=@6rueM+o6pfc;^bmT-!w)|BOH;CCC0=vGW&$=1Q^RH+Q%u2mOt&9)tuHHVHUW%I7KP!W6x_T{2PLTo)1Uu&-SsmCjhd-3cmVOiXc+Fmy_M^He!Ds)55S2h#cGa%qiP-4aKezYlY*(Qas28CcRN)yCai*Ho^5My5AULwEuB#`7SA)BBQbzi9m&|kjvH--)-EU1I#n{H6z4#DhHB0S*$K5ii=pih&GWE5ZyQ}qsC9Ej?a1Zi-D7moIk6QeIzQ>30AHs*J5UH`Jv*x$aSys}h<2EjeYUF9B}G=JN`|{eK`xsAA{jad(hkZ9zu>^Cly2&Rp?xXguevoc0liL_g))P`A^Z<Cri0|S6yWR1VjZ#$CrKvI7dyOPVHT_R6H|C$Du)MmOz(OJ^PU?Ibt&leh<v=svZ1i@IU0slYJK4;@pMkvSOsXtwVAc@@X6a=$88;v=%Tde+o5MTp>+n?m>|}Bm|9rf$#JEvr|!vy&TeZDmkp_@r3C!Sln`+bBXzllv<}Z)oGJ@%tW&~(?HEnn6XNnYJlSDhw%+wxOK3UKI8L(Rv@FYQeoZHXek;f5H8YXiyj<X84{F(g9&_Rz_XzoF4r(2q<T+V3K6r0<cSBi;uajTPQLV#8Gi1(8JF8{gD&oXtI(j?DuWNayB)~d1F?#}3Z%FzSO8TiG+q2}q9#P$AvM{V%yJYQ*_vV74N@sX_3$<q-A%bwY?xdw{rEFeCrGYcZh5%27VgriZF?A9N4#KhLkHj8RFKn_2k!w52k)@tFy{MvllS*Vwm5nFAF1lwlFn$Nv9)#Y)v*bQY7gZx`s%)Hct7j+9gzc3NJ19f=qDy8Comr<XDz(al^+E@GaRqQDmCTwhj8!cl2Kw5mY4O_EtrFF%G!UldyQ=lm3af@Zg|D$lmJd@?48&@=1Gf53deWs9cs)FxG+8o649kF<n3`aF;p;;@%>_qjr%HxgSk<Z2I;;}2z65UvZJ3@v!{GFyG3%oy<T;I+wy_(10a<s%XSWWlTuyvenaP`B&m$xk#0C$KtxbM<|HycRB$BdYX}3;hUB>yXGswnqa7{u$(s*Y&J3juf5}s$uz?c-14SK4BUYE``_}eM{EyiRg%LeK)oK(WPQZ!LEuNrvl2t!Raug}6s_FIU;4%}m68G;qz6P7FexJxUMJSo{=vM|WWq5P}SMk#-B^`hyV!m#95Tce!ZW?iTL>p>Bui_R{XDjVR|)nggrb_JbM1ee*U;0V!(sUZ{YR?8cJ#`8fQ_0=crm<44c)oLAZ_xjMw#Xlg3aF*cO8H52PF+)8Msa@!GLOBr2o+<TWCYC*R5&0Ed^IUf=n6IWB!6Ynu>>?5?t0_&8(sr<{d9D&)U4DV|YHEb`%N27m5!z!aYN;p9p^r-yU0F`v-su;iyNrZ_BfRirSs1k{2xN_L+UsvGCOcU));(73py0Pt%^9&iKdkW;;@YXQA(E@P_5v)ZlMZR0+tyu`VV`^Mi;BvIFmXkB{j}PP`znL7Qy<<#7lxcZK3(g2b+(`Hh3l^`COcI$PMejf;PQo{vt;~1;p%fWBbx$am73~>*bxuC9)R?NxZwU<M<jnv7KU6uC0Many^Ngar!`(VBgdUpHo>l+M;aa6R|;Ico(f#o_QC34#l`PjOsQTlSu}dczA=t_FZV+AhctRT*OH+#3dWLNPqpSAn6A@D_K+Mlx5bq&r+C3s(a^d~tQRH()rmmbLn`P#=SRX`W|>%XbUVydHk%_hHWywdWnR_TBN48V>-kngv9(UV?3a7yUvJgeV-c<$0{Wl;60EmV<nN#}a_2|52a9INtDgpN{c7`+V~%urU705oH<&I9wQ7p!jN<}S_QD(9O{#7%HFofPUq^n8)eVTIMk4)cCVhZel@k%%*`e(b$5$pxMwy{73XF#hMs!jyzQ}I8_~R?f$;OgdJr4LFE<5n{xi^-V(gxuSvLT_@56@Y}oddRX(8lTcQ)iEmjhXI{S5xhPaJRdzUgSYav)I#nBZkyj&i0etG{3{PMlbo$*Hqa!JoONY6jmA2slDV6+V(j=iaqAg*QS*HvCBrT%1|3C!4380;@G1OI!%;@_ipG$q`9b$bQfL|WYQrpsl-$$YgW&rJ$Fh}U*{n(>D}Zc^QV4OU0OA}NdR`bH2D0^AdR2|nM=zmr?U#f3aQuU;H;9JlnZx|**MqUxjn0JxWe5K9B>-r>10+PhFQO;194fHRc>~_^wBN6S53T~<!-B&TafDrEHYUdUP;b;#A+cWgxt>K@&|RmJAakga|p-Tbp;{q1y{lEw6#8@RODr&*iBacvCcVsaT@<pOU)jGVkb+3#HzrOf;Uo<E-l%78gA87>vnS;;^BF<AZ6WGid!X3?$_mwCCdpG#)OM&y*mxJPL>9M2rL2QK!$4w_41OQwvnM%Ye{qtX*jL8rHUb@|J3O(<A-0{$DcdP;XF|vMdtMFX3ilT;w%DI7Da(<r?`bZsO$Ul_UA&LzUj&l!ts;azT2moAup(v*AZ}I^3&rx9NdW#7Cg9H9O&5}dnvuV&LA7FmC<0rirW$SP7029Uo?U1ie}R}aQOL(i>8B8t)04R$XRALPFkmJFDX_(?E>dst)15~D0Q+l<jT81Ca}?+&KU=;qE%bH@#ib5N=G<GPVMP6v>D}Qquwa(E)BI!!m#0`y21~4@%F>biwU7_RUJkeVSG4sJ1b?vD+FX`ib(i%n;tEdr)j;cU(lM_GNJR!g#7v#hA~);ox(ZxpcLyv%c#y4kv+eNAemJUBV&XRwv%%~2c;ArnpZGeM$-}t#H^*|)=6&Uz#x}zW^|6FWfqo+^Q(g`<h;dy9jtdqhS#AH$#bl%r6pvCXanyIsZJu()`QQfZGDbK)d^=CGjCOimzqB<eg5SfDnyIR2vlIm!q!GWoqEZFUncF$N$oj@9&O9Wg;^pBVtv|>dz~6{amINPT(<Mn#;j}S3kRRx-J+kh39ukOKKS^{Oo`}K)fq*S&z4=DMCjZSv2y4K<v=E_(T*l2E*yH4Y(evTCIK0<W=!1w)c8)q?bcbbE--$ci!9GzXATw+&10O7R&8zYbVktP2@I!SQ)Xd_c)QN+x7Ne+cOcF4L>4tKhw$`kYH0yk5b~iFs<y)QVDUjG5f9DpKmC&Ga0WeVNe#7+l?#RoVfRwG537!LeoTDuajJO&@^0Om0a(wuUJJH^q7|<Ihz~!Cr`;?S8jAP~UEEFBK9G0(_T1@Z(93vuX=CA#WyD)_+~oy!*!Ixg{+*~vA~`zo;fV51Gi9PU;ZSlPdxGKcJ=5~+&o0x#=cG43PbMNdzlbcT0mp1eDbXu2_#_*Gf9`Tl&v&IxCLnu$0U4=RyO<seOmq&6kbEYi9pMOa(kQ?Ac`^}ADuFBItYzjrN&e3S&5fFu-se5Tx-v`4#CsSYDL@fC1?pvJKF^a;=az{*zf7FdEBhdvHa#fppXNa9IyS%M#$Ih9bxNzztaW7hET@&)4ONqS@tS9L_LaTWl$v7m1muk#)WdTXE!hhVKR2>7vu)0xLfaDBoI9aukzx15*oLL^D9#{~UY%Tep-S)pkzunA#u%975Kf**;m==nY^H>SS{=(Vusgn6X!;p>bgwKSI=h5O8#P4JZ2(M`+wPnWI;ukl*5aNmA$xWSVU4X41|TM9I)H}`DvEP>PKAHXYGjjE83n(J<Or>8KNo*ajnLCCE3>pn9Aq(+8s<(kvUkYqu#&P{%}HNtSuHLhtJXTh2PT7*o!&HGCTh*gs_<tIA6q|bRq6F^lNfkbIBos+(`yhdEFW)Z-4D%c<$6}<c`=Zg#mY{vK)s`K^E4=6K@2G;8WviH1)|6P?9t;O<^_+f;F8`P#Swzs#YJ!?VB(n)5pK<(i5pAwYWy7#7=4Av@tNdfje*zp8dld?O})VJQzpKvis<trWip&0SaBu+nc!C8KUhsXf4_6uv(WL5LJ-elVkVq{nI8^_othV{kn6|SLYM`LMV@{cnWbgmIT1<VKXTgiQqhBc{%78)pwq9T#U(Tp{vQ5Vr$eV^h<_f<GnW!JK3G6uUdYe6)yA)}%2|JTzIy`XohK3R&FZ|Wv`T5wYYFwG*O_x(_4F#!%dwuf(*UR|6nFIuib&hnx4cslCY*SoLdHRucZfY$?t&|)rN_R?`MM+g^E?T0-8YWu8Mr2E!_-XtLt~!jPbZ!!ATn;~QO}iomFv_swg;ul9$E<PHS&pPN(jJz2tL>lxb<mAL<eRRpZ}=c;XFakT4Y|Wr(g0pR{i?9YZE~5JP|m@^)+B=FuOW*HZA=@#eDr%BJJg*5YH2krB!yL0!i|{Cfx4%-pY<e<hJ%XFDHjsN;hj2IX9FQ<Qy&SdR3q1wM2c5tl^m=@#Cr?AXu8*h3!n<ds3GQJ4<H*J>3(LUuV{^_p>smm0BSfI3aC&rSlGhc;^SfM`Sn76p=BjEjV6K+J#F$pFrmq5sdDdN|E=Wv-fWgIT-&6B`3}%A%3di*q9KUgCw>cl-WYKJsFvEY0;E4Vp8*t)~!WgeDKEW3qD$RctYqrk$5FnCwLVB{rRa|x92}vcP;@rp;p!DxiFnpoet**HC=jz!*!FAuBW-LusX3y)~asfwq^4p!ucB&&y<k2dX?J;36M8>>iN2ZGbF+*^eYZ(<^j7^5{Y%ez#v_4!HL7uik+L4HDXN|(ne%ZQW~{9<Mgjkk8P$*U}lDg=7Pgs(DE+azd}8>c`^a>UOQ;*sCNd@K0hBX=f;TrE7W6~Cn5t8tSbIktR=IpHuOdA@WrGKA5*e!rnRxFW^a5}!SqhDF1%UgU!gkNJP~=Zu8PD>dQArl`onno!D!jPLV31%B7)0W)yp)X>00)BO&*eNeRv$%zeZCHDduJA+jTy%w<J3~C&K|{>`v*!rd2JTCln9vFhFGI6lR^K7I`_->6dA>i*=Z#H-2qjjJKYGyQD1QBZ{#3FfXUV$srOLgwVoXe5`azIC-XoxXH#)d{#)=Ep)wgmgTF9CeM=)fkO;IFRP?>oxB|ToR056gWItBf}+XuBxGQQ87^CHWg0pMT4}2zSQjsE9mu<&Sh6xR_x8RpGnbQ8ad_l!rVKo&)Q~kGtd*vd2I&u~Ja%Y%xmO7v&lC~R%t}NO)T&p!&L6arE<1i4^sJQx6ujF1<O4BeFFj3iQUH0Th@=_Jv64o6-7CFyK&!&njgI#ECeJj$;xYTgYOOD?Q0AmU6q^o()2O9isev&{i5`oZ*F|{2kns^4<1=NVSDRB|D6Y^eZurV!bUMFG$gGn6oKTz{+CjjJ_E%moB5^hm@q?}YDB{++c4`ZcgDVyL^J8Es=0>vgs<JA;uvK4A$oL3sGfzU^xOK`2k<z^)ZHMjro<C%KHW4}D{E#82A&1`1uYZP*g?Z%)9WxQ~v~?!ebX*H*{j`Yj`GTV}0rIr)u^GBmz*chtLC48I?{@FzRxtLjfS0|RSA;^W9$r`<LXejfK0c;W+b9GxE!8%x()hI|q1DA@@lOKCGi4&2UN0VNbuS6<uz>N|58<6nLRQdY^*R%D$3@wLk^o<!tH;?y1i7ppOIyKKrgIGMpvF_%=NT_3WE{e*b>>%RUA5y%Eg?(_SX|V`j9FMh&MQ0okxr^knxy|?1$~9#<aq+Z+FD^{m~7WOOyi#CYwxP2zJ;hSD4ML)Ja1;zy564)Qhi1J?~X{dohKpQlv$-QkrFECsmJy%IvaVW5(OpJX$D$_pfBm*-Vs>Y>v>pteRAGG0-<+Y=IbwCF;hZH4bLv&xyki1xehw{aIUsFbanv|g;m`{a77MXbjnvebLjpnEMGBCLdME<LYsBQdOtbLd@-k}U#x08X_dKEg%8I&=tDB-1kU~{xOqwm-)Xq{(SRtJBu!I+^96Uvn<*iy{fb$Df4Shd<34U{o904VM;|O9MRp!;mP5mODU?y(tBX5;HKD%6T#*R90?Onh2Gt2FA5=Bw6@c;)1unu&oV;2QP6aZ`e3b<*h~{BHyS5u9nBe`Tr`t|Cv^P&g9v*xZbeCSLULCx{*3sDm%x9AjjrkTrTc^~?kMM<8IKnqiM8@b93e?g`Ayo$_A0i?;Q*3b32|hE=T{*d$e2^_Z%y&sC$w!>7nkNM3#A<3mJ$q&5{Xs=g&gQc1`6XnP8$>|Pk?L(j90rA7AtU*iBYK;L4Q5)x#cKX-u-w0N(kY|!fZ?OgpUo1AhnE_Xy`;6hb_EBui8&j`oOD7@Dlu<|Z|z!06Q{&oa7ywK2lk|&S2z*aW_W5xA_(a&j#y4Y#B+tB&Faj97o;UkKE`;-ka(tuOt7n-^uc%`I$=M09`?JOQ+nr<k$&8Q5e#-*=U~Xi9@INVNSn>PiS>_Hn-D<8-Wh+vW#5iKI5UOftb2rSQj1<Ki-Vde`mMy%O9IL>Wn`^crMGKiV5>Vp<AXLHULo7!7^J*8CNa&s+tt)Nt`IHN1(!uW1}V=J3SiEvp0+SbsSXZ2XmOowV|W@?*7K^;g9!{qnY^;v*-Hu?9|Ml%%!cgvE-9_{lE`R(!EN!5ao973qK$Jy5KBrSd&eCPXj6ZlCSK<giZzm(cxlTKEZIqpbO*KZa?k(xGxTISpNtrR3=0LUD)hP-&=-$?F%9vKkddFawp<vNmb2cF=v0XgUo@q<z_n!-mWj7scw>ozla6|YHV^8=dHx1@XOob#iiUPxlJ^)od0fv_W@tru86EPD0m9bKTUgx26}}v51otH`xJlkIKzN=|K&Dp>@EpS%;ivYVd?vXmKzKRD>Bz{)d7biB%@y&}b03w9v&e_x;y-`)_O7;iS3lr)ztp?c?;x4GkMH>Ae|;<Y#{&fS_Q!vJ3!w?)J#Nic<n?%EAFsmWYc{y`l~a$u1t)*Ja^q{`XM+fjS5iG*smD)1g&wbr7_T<3J&r2a@wZlvSL6LGjaTC*-1r^tam-<Sw&2&ll|roV%w3z;SLX4FB#p0;Uw<#}c|Tsc^$4Wb`tfRYXO340^?0@V1YbECufpS1c>FC0=;M`=k5{WZ^OYH|i0{nj-~c}#uLk+8uJq#-jjz%8njJr3?c-G#-xnT#3qSmLB_H4C&ExlalH=9pweWalAMfV}*$-EK{XVBLW~k_}8XxtK<fwmU)ISpA)#Ln<9d&Y?RdQj}*ztYgQ8xe-9<S8n{Vdt>>hUhtk6Nt#sL!M3h*8(%sEKmaFgd<&e2y@FTTr9Ms?7=*HE~==L5+7&<6ZRlKC`(RR}_sS7@sK6_*=VK0ps_&%?cRDH?I8<#*v2cvte9Y<Ju45aaCYlJYGFM5ig6!6(#)Rm3n-idK@#Z?BmtAw)D6fS317Bdb|s1F<!}Wh1zk2j=z1JeOx_$){UQVk9I>kKdxUfu3tgpl^s|2cxA><(B|q<8s3g~apP-Y{On48gJl@6q#Um{)<Tb0{_$$G2U3mpMUA#ZjqlUrZ}s@w)#&-kjK8Jv6L$PwJHF43w#kjJ`O$`jaV+8SJB%>nl^w4}Yc@Wm8OLnY_&)7N3pZLqGrrG^ccJmOZoC>tWyVpN&8WhoMY3YFm}0bqVzht4jrLTIR~s8UeqywQRz6xstHw{L(Xy)Xd-eERJ>Er+-!|G)J3Q~|YP|Et%F}pf8sA6bSVn7W?f411vG?Ox-1t5>j>?VS=EnE=@qK=LpC9k%$FcbFvwr++7)KB`-er8=Fn(g387D?xG0uXQ<7?wAcs0JJMt`KnPmFT*qny1Sec32+Kg!vg@h+p6^fbP2l%ya1rMKf}N6+a;NqRSa!i^(v<0t&)YW%F<_{Pz5hVg!*)chbT;B6~}9Iy0v<=C4(LA8&NPL6JI1YR_{EE-)AjV^)Qqp7zeq_ZOgv!gq)qf4-11bia|bAAKvHdmvIF&me)fn}rH@uQ>K0LU;psxZ2k$I-((jIL;ebV};c?TlBWQ!*obGmoxU8auxB_-vBI2m(h(KpSBAIC|K{(Gfhld^m!QsUHpPXbz<re><8qNu#+QKWoIs2#&^bG~DYk59V-OR$^nm#zi+S96K%utH;G@#!uK$^~TryxWxUquzeU+8O!<4f5RBI*u+)!uBvx>)%$`&JmIiCHnE2}=xq-1g#W5-CcNPl8xHX@JAT3|>=wg#%9zzl+<C(~4rUmp!!`Vi3|zm&#Si8mFLQSDB75&JmM)_gySe={W)rsf{=wX3!&t^>K$o$MEA$Ct*|3u*kp!_7Q+UEtHqnI*V{tF?luhj6WuCI(B%{50%1JuWiYM$uFTpyVaE;K3h}iAe$P?D_GXDrK#ZWe^<4H6{Y{yl)tV12aIu2nNo!HGXyy8g&NWB;fQrl6X4a4ZNiB8PuWnOV8hj<csQd=>oSsda?{7P*{vKC?!>Ofv`V6<!k>(IL+ZGG0UlVLoG&26)ZUNEj3P}>;aCxNnFc+72wxDE?HJqsq;t#DB{NHhk7`oSOjQYa_bPS{2r7NU6)X0b1YN}dErI$@Db;G-ANcoMScg&2B)g<cRrzZeqOrut7v`i3??A;GkR=DtW|!6x*VY~reVSJgX%>V3&3Mh^RwS9I9yhHGqiZI^XybKQlQ$kB{>4^P?f=_mVn=2)Kcgp-&K>*(wNK4I!TCSs1}ByPs;p?Z;Z^r8km{$V>zWILwtgp+Kd3mZ<di8GAs<VnO~!&7>(haPu%IUdnrF>_)R%QK)CxzHvK@-i#3?pRjTi>6FqO7_S|OrI%*4lAPV*v$l1q_^WfJucLZ1-%><>hYdVq^QewdeI}X9Y=b3=lcoAkuNcu4WH@ki*NYHQ`Ye^*Lay>^mv7QiD69O6?8Onu$?%Z+!K*Im`(J8XWec0Zm{dcP4qn*;hpX8&SrKmyyHjZ?}j^iL5>$UPrI9)vjPh*1`)ae1GOCz=+gf%gW$isAsDua`-Ylt$oGa+cPX;nCcI(ACd`*?;;MRA)jNagO=S}s4$;eg>T!sd^Yu17xyKSV+<C(n{5hCI=rDElB4;-*vG;@7#ETqa7GGF|B|PB<@=KPmCo<9H5QpwicA^?n_<}l`FLdH1T@DdCd_isVg-wLT^<piZs7sG8^dd1EzVL)4*bYl@2l9mjqc|_Kgieg-33GTk*Yrs&h+c{cb(w?RW)4rXxH=qS6Gz&^A$%v^BoB)`z050m9O6l=>P0rujb!y0MlZT0J2_cB)^S+uYhSLe=w$861M_#?i<!Kg_*$1axNYX}B){ne<}mPu37Jk)w)?jeg`b48o`kOaVd=M<aM7cCKX_BQyIK4sm32FTwZ946335D1LUq#v6`KG=Z@X1>woEq!dPDkqw0=X#pHS`&y?&Aecs!Nv(B_xvaCfUL3~Yk7_9m{XcU8U9tKLpFu?&ako{@N&FKlw24rC5bIQA2k;I=dOCY-N0@Ki;YFZ8kl?KUGgl+hoYPk1E0-*M(*5v0Gd5xuOY9_BwC(%-XN`XYjV`9#JB!S{AmyJ-DDjQ(;==3oS`Uc~Y*#&ZtE@&})}=;8Jk(fYyXFyxFA8NG8Dt`m6@hsB`wFamk>DUFxUX2=6iX}s3ijPTMqjBaF1c5<HFVbQYgZavN55bhb9IR3Q6^#JVk0PHyr!2a!T>+{$*Kgau@-~RYkY8k!C5zxStoMlNexh6zQvZYKUizYzhD6G>J@~JIYEmAVV8COkxJ01t;8?MfI-_>7k>#z0hrb6Rya?C&1??3&<Uj|+DT2!aVH!V}OrItpvD&r`Nq?>BWQA+|iUt#W(vc)D!0sl8HzWr`<@A0hp_y2J}973;<n9qFU9GrlpV$`+*Ri{!)gMLU$QQ;{B7qD$r6kS6}O1TJc)ZEjX-}}{o8#$G9<_DEVl;(W%{9*WYWo=C$Fs&#D#i$}xQ;LV<(ABww;Y%?{=Pv(nb94LQ_TlDcb<?Vo$majA?pk(R$6@HdbUQ#G>tRXrA+rrgN@_i|oglXRSoGiTk>jSBpg`};qL}V%%Av_a@`&<+u{wq#ji800!o><&?zS*$6b5D6WZT-v=oy8ur6D}*5pxbJ-B+cw+z)x2S3a4}nyZD_fnyHB)Nm3mQW8|;lAKFf=~icMgLs!vI-YGSPLM!~ydepjW}#(5;I>f#ulv+Ze;>MW-p_eB9!@o;PwU))VT&u1I1@PfHm1~iPi?UVCbV1{;YI?0Q=TJ&*=QEg#WMoT)^giQw%dEbjdWJ%naGs_QdCA8Zef3^;}Mz?Qfiz=HsVAPbYkTJVK%_0q-fbjTwWYOdK?nMN!+h6ed1E}WEsc$P~UG84eC*QL)4|@qEL>=li;MFt47QniHcb?V8)g#swp<xvtt}mVCOk`*J@ohL;Ax6-COttMNUz1jNBqenNcA=iItYEn1V&moFEG}J8l)yPmvZMokkNWo64b1m0+53-;Mc;SpC)R%hLCk=@8Yy^F)g3^_J=aBsp31!WtzRaaH@t;J}GBEm5kde(cTKBwa@bq0;KV3V9TO)z)2`CBU#7moIZ@>Rz7d^&>o|j96?ap%X%bX(&Z;Wu54x#Q|w$q<*ESgkVZE3WbaUH!&+qz|U))aO9$Qa}fW{L7%XBRum(9lx!V2mkUm<+8AeR2+>^Q$H7Eb2u$L^cu6ajvZ)@wI|vK+0{Cui|DswxJR{IrB9w~qQYXgXR14k>1^|01ltV~x3{{cYfC|A{a299&6p#!MY<5gE91+Ydsc_b}AXcQSj*+a=ksK%E6Pj<=267e&)npAqROEy}wW@$B@$Tqz@|)6S?)pt5kOb?*kUV)|oSt(8c(KOZpd)n^YJo*yB*_6BSqy2-8l(y$$mQ;>Haw?}#(CWoN{8)XtH+v*RrY@W_)Mq!^HZ7T<&^h*e#&^{ZmOlcOnJ|!QF*-kb3QHkEV<9aKW_U2SFCIKzRcGv58eI42|Hd{&Lc@aR)+3nnqT|#BcCqd{i_(xTx8TAA7~xEdnG)s)5RdD3AZ0<sH0zC%+m;K_R~=7tT6TgtsnPg#zpf8*N&&Weq*V_RkrsWPTf5!_4s=Lm2RZ|2BSh?vMZ3T?{84LTDpblYUu{2&sHi>tNh!M$^#t#?_m9QLj7o{rmz|NukiZT>iZu-^*tE<^n|)-{ef_OE2r0;@H`J|g=AcYb%)hEyQ@dM!x6AO)n;?2cJ%~z?E3!jT+d6*u305>Hw^V253HYI=fkNE9)k+EYyObs{DE+lK6TqrF16F@viSD)3zJcPSp')).decode())
# Derive only two new architecture specifications; never alter archived variants.
# Original extractor returns strides (4,8,16), so final is S16, not S32.
for _v in ADDED_VARIANTS:
    _meta = copy.deepcopy(REFERENCE['variants']['s8_gem_bn'])
    _meta['encoder_kwargs'].update(use_gem=False, use_bnneck=(_v == 's8_gap_bn'))
    REFERENCE['variants'][_v] = _meta
    for _s in SOURCES:
        _prefix = f'train_{_s}_val_{_s}/'
        REFERENCE['configs'][_prefix + _v] = copy.deepcopy(REFERENCE['configs'][_prefix + 's8_gem_bn'])
ROLES = REFERENCE['roles']
IDS = sorted(ROLES['1']['train'] + ROLES['1']['validation'] + ROLES['1']['test'])


def need(ok, msg):
    if not ok: raise RuntimeError(msg)


def sha(path, normalized=False):
    p = Path(path);
    need(p.is_file(), f'Missing required file: {p}')
    if normalized: return hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def oh(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'), default=str, allow_nan=False).encode()).hexdigest()


def readj(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def writej(p, value):
    p = Path(p);
    p.parent.mkdir(parents=True, exist_ok=True);
    q = p.with_name(p.name + '.tmp')
    q.write_text(json.dumps(value, sort_keys=True, indent=2, default=str, allow_nan=False) + '\n', encoding='utf-8');
    q.replace(p)


def readc(p):
    p = Path(p);
    op = gzip.open if p.suffix == '.gz' else open
    with op(p, 'rt', encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def writec(p, rows):
    p = Path(p);
    p.parent.mkdir(parents=True, exist_ok=True);
    rows = list(rows);
    need(bool(rows), f'Empty report: {p}')
    q = p.with_name(p.name + '.tmp');
    op = gzip.open if p.suffix == '.gz' else open
    with op(q, 'wt', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)));
        w.writeheader();
        w.writerows(rows)
    q.replace(p)


def atomic_text(p, text):
    p = Path(p);
    p.parent.mkdir(parents=True, exist_ok=True);
    q = p.with_name(p.name + '.tmp');
    q.write_text(text, encoding='utf-8');
    q.replace(p)


def path_for(seed, v, s, f): return f'seed_{seed:04d}/pst/train_{s}_val_{s}/{v}/fold_{f:02d}'


def params(a):
    root = Path(a.root).expanduser().resolve()
    same_root = root == ROOT.resolve()
    return dict(root=str(root), data=str(Path(a.data_root or root / 'data').expanduser().resolve()),
                prior=str(Path(a.prior_root or (
                    PRIOR if same_root else root / 'outputs/reviewer_three_seeds_parallel')).expanduser().resolve()),
                legacy=str(Path(a.legacy_root or (
                    LEGACY if same_root else root.parent / 'V5CT_V02FAUG/outputs/encoder_ablation_causal_saturation_aware_v2')).expanduser().resolve()),
                out=str(Path(a.out or (
                    OUTPUT if same_root else root / 'outputs/encoder_selection_three_seeds_v2')).expanduser().resolve()),
                device=a.device, jobs=a.jobs if a.jobs is not None else JOBS, gpu_index=a.gpu_index,
                bench_jobs=a.bench_jobs, bench_timeout=a.bench_timeout, cache_gib=CACHE_GIB, threads=THREADS,
                train_workers=TRAIN_WORKERS, eval_workers=EVAL_WORKERS,
                reuse=not a.fresh_all, allow_missing_reuse=a.retrain_missing_s8)


def plan(p):
    out = Path(p['out']);
    prior = Path(p['prior']);
    jobs = []
    for seed, v, s, f in itertools.product(SEEDS, VARIANTS, SOURCES, FOLDS):
        rel = path_for(seed, v, s, f);
        origin = 'new_training';
        folder = out / 'models' / rel
        if p['reuse'] and v == REUSED:
            archived = prior / rel;
            ref = REFERENCE['prior_checkpoints'][rel]
            if (archived / 'best_checkpoint.pt').is_file() or not p['allow_missing_reuse']:
                origin = 'verified_recent_reuse';
                folder = archived
        jobs.append(
            dict(seed=seed, variant=v, source_session=s, fold=f, relative_dir=rel, origin=origin, folder=str(folder)))
    need(len(jobs) == len(VARIANTS) * len(SEEDS) * len(SOURCES) * len(FOLDS), 'Wrong plan size');
    return jobs


def legacy_inventory(p, write=False):
    root = Path(p['legacy']);
    rows = []
    for r in REFERENCE['legacy_training']:
        v, s, f = r['variant'], r['source_session'], r['fold'];
        d = root / f'train_{s}_val_{s}' / v
        cp = d / f'fold_{f:02d}/best_checkpoint.pt';
        role = d / f'fold_{f:02d}/identity_roles.csv';
        config = d / 'run_config.json'
        cfg_match = roles_match = False;
        error = ''
        try:
            if config.is_file():
                c = readj(config);
                archived = REFERENCE['configs'][f'train_{s}_val_{s}/{v}']
                cfg_match = all(
                    oh(c.get(k)) == oh(x) for k, x in archived.items() if k not in ('data_root', 'output_root'))
            if role.is_file():
                rr = readc(role);
                roles_match = {k: sorted(x['identity'] for x in rr if x['role'] == k) for k in
                               ('train', 'validation', 'test')} == ROLES[str(f)]
        except Exception as e:
            error = str(e)
        rows.append(dict(**r, checkpoint=str(cp), checkpoint_present=cp.is_file() and cp.stat().st_size > 0,
                         local_config_matches_archived=cfg_match, local_roles_match=roles_match, error=error,
                         primary_reuse=False,
                         reason='Legacy seed 42: original data/source/weights provenance not established; 16 vs 2 training workers. Retained separately.'))
    if write: writec(Path(p['out']) / 'audit/legacy_seed42_inventory.csv', rows)
    return rows


def show_plan(p, jobs):
    print('[PLAN] Four source sessions, ten forward pairs, eight encoder variants, three seeds, five fixed folds.')
    print('[PATHS]', json.dumps({k: p[k] for k in ('root', 'data', 'prior', 'legacy', 'out')}))
    for v in VARIANTS:
        rr = [r for r in jobs if r['variant'] == v];
        reuse = sum(r['origin'] == 'verified_recent_reuse' for r in rr)
        present = sum(
            (Path(r['folder']) / 'best_checkpoint.pt').is_file() for r in rr if r['origin'] == 'verified_recent_reuse')
        print(f'  {v:24s} reuse {reuse:2d} (present {present:2d}); new {60 - reuse:2d}')
    legacy = legacy_inventory(p)
    print(
        f'[LEGACY] archived 120 complete seed-42 trainings; {sum(r["checkpoint_present"] for r in legacy)}/120 local weights found. Separate inventory only.')
    print('[TOTAL]', collections.Counter(r['origin'] for r in jobs))
    print(
        '[EVAL] 1200 forward validation per gallery scope (2400 total), 960 same-session validation; 1200 forward and 480 same-session full-gallery tests.')
    print(
        '[SELECTION] strict validation mAP@5, equally averaged ten pairs / three seeds / five folds. Global common encoder, exact ties by predeclared candidate order.')


def verify_sources(p):
    root = Path(p['root'])
    for rel, expect in REFERENCE['source_hashes'].items():
        need(sha(root / rel, True) == expect,
             f'Archived source differs: {root / rel}. Restore original file; do not bypass.')
    need(oh(ROLES) == REFERENCE['roles_hash'] and len(IDS) == len(set(IDS)) == 311, 'Role metadata invalid')
    need(sorted(i for f in FOLDS for i in ROLES[str(f)]['test']) == IDS, 'Test folds do not partition population')
    for f in FOLDS: need(sorted(sum((ROLES[str(f)][k] for k in ('train', 'validation', 'test')), [])) == IDS,
                         f'Fold {f} is not disjoint')


def verify_data(p):
    root = Path(p['data']);
    rows = []
    for s, sp in itertools.product(SESSIONS, ('pool', 'support')):
        d = root / s / sp;
        need(d.is_dir(), f'Missing dataset directory {d}')
        need(sorted(x.name for x in d.iterdir() if x.is_dir()) == IDS, f'Identity set differs in {d}')
        for identity in IDS:
            fs = sorted(x for x in (d / identity).iterdir() if x.is_file() and x.suffix.lower() in SUFFIXES)
            need(len(fs) == 5, f'Expected five files in {d / identity}; do not silently change dataset.')
            for x in fs: rows.append(dict(path=x.relative_to(root).as_posix(), size=x.stat().st_size, sha256=sha(x)))
        print(f'[DATA AUDIT] {len(rows)}/{REFERENCE["dataset_images"]}', flush=True)
    need(len(rows) == REFERENCE['dataset_images'] and oh(rows) == REFERENCE['dataset_digest'],
         'Dataset fingerprint differs from the verified recent three-seed run.')
    writec(Path(p['out']) / 'audit/dataset_manifest.csv', rows)
    # Audit without modifying data: duplicate bytes across roles/sessions and pool/support.
    by = collections.defaultdict(list)
    for r in rows: by[r['sha256']].append(r['path'])
    dup = [dict(sha256=k, paths='|'.join(xs), n_files=len(xs),
                same_identity_session=len({(x.split('/')[0], x.split('/')[2]) for x in xs}) == 1) for k, xs in
           by.items() if len(xs) > 1]
    writej(Path(p['out']) / 'audit/data_duplicates.json', dict(groups=dup, n_duplicate_hash_groups=len(dup),
                                                               handling='Dataset unchanged for matched comparisons; same-session overlap may affect checkpoint and diagnostic scores.'))
    print('[PASS] Exact archived dataset bytes and fixed identity folds.', flush=True)


def verify_recent(p, jobs):
    reuse = [r for r in jobs if r['origin'] == 'verified_recent_reuse'];
    rows = []
    if reuse:
        old = Path(p['prior']);
        d = readj(old / 'experiment_design.json');
        expect = REFERENCE['prior_design']
        for k in ('dataset_digest', 'roles_hash', 'data_bytes_hashed', 'source_hashes', 'fast_s8', 'train_workers',
                  'eval_workers', 'versions', 'device_name'):
            need(d[k] == expect[k], f'Prior experiment differs: {k}')
        need(readj(old / 'identity_roles.json') == ROLES, 'Prior fold roles differ')
    for r in reuse:
        cp = Path(r['folder']) / 'best_checkpoint.pt';
        ref = REFERENCE['prior_checkpoints'][r['relative_dir']]
        need(readj(cp.parent / 'reviewer_complete.json') == ref['marker'], f'Prior completion marker differs: {cp}')
        need(sha(cp.parent / 'training_summary.json') == ref['summary_sha256'], f'Prior training summary differs: {cp}')
        need(sha(cp) == ref['checkpoint_sha256'], f'Prior weight bytes differ: {cp}')
        rows.append(dict(**r, checkpoint_sha256=ref['checkpoint_sha256'], selected_epoch=ref['selected_epoch']))
        print(f'[REUSE AUDIT] {len(rows)}/{len(reuse)}', flush=True)
    if rows: writec(Path(p['out']) / 'audit/verified_recent_checkpoints.csv', rows)


def runtime(p):
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[k] = str(
        p['threads'])
    os.environ['MPLBACKEND'] = 'Agg'
    root = Path(p['root']);
    sys.path.insert(0, str(root));
    sys.path.insert(0, str(root / 'src'))
    import torch, cv2, timm, numpy, torchvision, PIL
    import causal_identity_disjoint_temporal_cv_rankme as pst
    import encoder_ablation_identity_disjoint_cv_runner_allsessiontests as ab
    import reviewer_s8 as s8
    import reviewer_eval_cache as ec
    need(Path(pst.__file__).resolve() == root / 'src/causal_identity_disjoint_temporal_cv_rankme.py',
         'Wrong native PST module')
    need(Path(ab.__file__).resolve() == root / 'src/encoder_ablation_identity_disjoint_cv_runner_allsessiontests.py',
         'Wrong ablation module')
    need(ab.MixStyle.__module__ == 'src.augmentations', 'MixStyle fallback is not allowed')
    for v in VARIANTS:
        if v not in ADDED_VARIANTS: need(
            dict(ab.variant_map()[v].encoder_kwargs) == REFERENCE['variants'][v]['encoder_kwargs'],
            f'Encoder switches differ: {v}')
    for v in ADDED_VARIANTS:
        expected = dict(ab.variant_map()['s8_gem_bn'].encoder_kwargs, use_gem=False, use_bnneck=(v == 's8_gap_bn'))
        need(REFERENCE['variants'][v]['encoder_kwargs'] == expected, f'New encoder switches differ: {v}')
    torch.set_num_threads(p['threads']);
    torch.set_num_interop_threads(1);
    cv2.setNumThreads(1)
    dev = torch.device(p['device']);
    need(dev.type == 'cuda' and torch.cuda.is_available(), 'Use the existing CUDA training environment')
    torch.cuda.set_device(dev);
    gpu = torch.cuda.get_device_name(dev)
    versions = dict(torch=torch.__version__, timm=timm.__version__, torchvision=torchvision.__version__,
                    numpy=numpy.__version__, pillow=PIL.__version__, opencv=cv2.__version__)
    need(versions == REFERENCE['versions'], f'Runtime versions differ: {versions}. Restore original environment.')
    need(gpu == REFERENCE['device_name'], f'GPU differs: {gpu}; expected {REFERENCE["device_name"]}')
    ec.install((pst,), p['cache_gib'])
    return torch, pst, ab, s8, dev, dict(versions=versions, gpu=gpu, cuda=torch.version.cuda,
                                         cudnn=torch.backends.cudnn.version())


def config(p, r, pst, training=True):
    d = dict(REFERENCE['configs'][f'train_{r["source_session"]}_val_{r["source_session"]}/{r["variant"]}'])
    need(set(d) == {x.name for x in fields(pst.Config)}, 'Native Config schema differs')
    d.update(data_root=p['data'], output_root=str(Path(r['folder']).parent), seed=r['seed'], folds_to_run=[r['fold']],
             test_sessions=[], test_every=0,
             num_workers_train=p['train_workers'], num_workers_eval=p['eval_workers'], plot_every=0,
             save_plot_pdf=False, plots_only=False, overwrite=False)
    return pst.Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def model_for(rt, r, cfg, pretrained=False, fast=True):
    torch, pst, ab, s8, dev, _ = rt;
    meta = REFERENCE['variants'][r['variant']]
    m = ab.AblationFishEncoder(num_classes=len(ROLES[str(r['fold'])]['train']), out_dim=cfg.emb_dim,
                               model_name=meta['model_name'], pretrained=pretrained, mixstyle_p=meta['mixstyle_p'],
                               mixstyle_alpha=meta['mixstyle_alpha'], **meta['encoder_kwargs'])
    need(list(m.backbone.feature_info.reduction()) == [4, 8, 16], 'Unexpected native backbone strides')
    need(m.target_index == (1 if meta['encoder_kwargs']['feature_level'] == 's8' else 2),
         'Unexpected target feature index')
    if fast and m.feature_level == 's8': m = s8.shorten(m)
    return m


def tensor_hash(model):
    h = hashlib.sha256()
    for k, x in sorted(model.state_dict().items()):
        t = x.detach().cpu().contiguous();
        h.update(k.encode());
        h.update(str(t.dtype).encode());
        h.update(str(tuple(t.shape)).encode());
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def prime_and_audit(p, rt, jobs):
    out = Path(p['out']);
    torch, pst, ab, s8, dev, _ = rt;
    new = [r for r in jobs if
           r['origin'] == 'new_training' and not (Path(r['folder']) / 'encoder_complete.json').is_file()]
    if new:
        r = new[0];
        cfg = config(p, r, pst);
        pst.set_seed(42)
        m = model_for(rt, r, cfg, True, False);
        backbone_sha = tensor_hash(m.backbone);
        del m
        rec = dict(model=REFERENCE['variants'][r['variant']]['model_name'], backbone_sha256=backbone_sha,
                   note='New models use this exact cached pretrained backbone; historic S8 pretrained bytes not separately recorded.')
        path = out / 'audit/pretrained_backbone.json'
        if path.exists():
            need(readj(path) == rec, 'Pretrained backbone changed since start')
        else:
            writej(path, rec)
    path = out / 'audit/stride8_equivalence.json'
    if path.exists(): need(readj(path)['status'] == 'PASS', 'S8 equivalence audit failed');return
    reports = [];
    r = dict(seed=42, fold=1, variant=REUSED, source_session='S03', folder=str(out / 'audit/sample'))
    cfg = config(p, r, pst);
    loader = pst.make_eval_loader(cfg, 'S03', 'pool', ROLES['1']['train'][:4], max_images_per_identity=2)
    x, y, _, _ = next(iter(loader));
    x = x.to(dev);
    y = y.to(dev)
    for v in VARIANTS:
        if REFERENCE['variants'][v]['encoder_kwargs']['feature_level'] != 's8': continue
        rr = dict(r, variant=v);
        cc = config(p, rr, pst)
        reports.append(s8.audit(lambda: model_for(rt, rr, cc, False, False), pst, cc, x, y, dev, label='PST/' + v))
    writej(path, dict(status='PASS', reports=reports,
                      note='Finite sampled-step equivalence, not proof of identical complete training trajectory.'))
    del x, y, loader;
    torch.cuda.empty_cache()


def checkpoint_info(p, r, rt, load=False):
    folder = Path(r['folder']);
    cp = folder / 'best_checkpoint.pt';
    torch, pst, ab, s8, dev, _ = rt
    if r['origin'] == 'verified_recent_reuse':
        ref = REFERENCE['prior_checkpoints'][r['relative_dir']];
        expect = ref['checkpoint_sha256'];
        expected_cfg = ref['config_hash'];
        epoch = ref['selected_epoch']
        need(readj(folder / 'reviewer_complete.json') == ref['marker'], 'Archived marker changed')
    else:
        marker = readj(folder / 'encoder_complete.json');
        need(marker['job'] == r and marker['design_hash'] == sha(Path(p['out']) / 'experiment_design.json'),
             'Training completion contract changed')
        expect = marker['checkpoint_sha256'];
        expected_cfg = marker['config_hash'];
        epoch = marker['selected_epoch']
        need(sha(folder / 'training_summary.json') == marker['summary_sha256'], 'Training summary changed')
    need(sha(cp) == expect, f'Checkpoint hash mismatch: {cp}')
    if not load: return dict(checkpoint_sha256=expect, config_hash=expected_cfg, selected_epoch=epoch)
    ck = torch.load(cp, map_location='cpu', weights_only=False)  # own trusted checkpoints only
    need(oh(ck['config']) == expected_cfg, f'Checkpoint config hash mismatch: {cp}')
    got = ck['config'];
    desired = asdict(config(p, r, pst));
    excluded = {'data_root', 'output_root'}
    need(set(got) == set(desired) and all(oh(got[k]) == oh(desired[k]) for k in desired if k not in excluded),
         f'Checkpoint training settings differ: {cp}')
    need(int(ck['epoch']) == epoch and epoch >= desired['min_epochs'], f'Selected epoch differs: {cp}')
    roles = ROLES[str(r['fold'])]
    need({k: sorted(map(str, ck[k + '_identities'])) for k in ('train', 'validation', 'test')} == roles,
         f'Checkpoint role mismatch: {cp}')
    need(ck['train_identity_to_label'] == {i: n for n, i in enumerate(roles['train'])},
         f'Classifier mapping differs: {cp}')
    cfg = config(p, r, pst)
    m = model_for(rt, r, cfg, False, True);
    m.load_state_dict(ck['model'], strict=True)
    need(all(bool(torch.isfinite(x).all()) for x in m.state_dict().values() if x.is_floating_point()),
         'Nonfinite checkpoint tensors')
    return m.to(dev).eval(), ck, cfg


def train(p, r, rt):
    folder = Path(r['folder']);
    out = Path(p['out']);
    torch, pst, ab, s8, dev, _ = rt
    if r['origin'] == 'verified_recent_reuse': checkpoint_info(p, r, rt);return
    if (folder / 'encoder_complete.json').is_file(): checkpoint_info(p, r, rt);return
    if folder.exists(): folder.rename(folder.with_name(folder.name + f'.incomplete_{time.time_ns()}'))
    folder.mkdir(parents=True);
    cfg = config(p, r, pst);
    roles = ROLES[str(r['fold'])]
    writej(folder / 'run_config.json', asdict(cfg));
    writej(folder / 'encoder_variant.json', REFERENCE['variants'][r['variant']])
    writec(folder / 'identity_roles.csv',
           [dict(identity=i, role=k) for k in ('train', 'validation', 'test') for i in roles[k]])
    records = pst.collect_records(Path(p['data']), [r['source_session']], cfg.train_splits, roles['train'])
    need(len(records) == 10 * len(roles['train']) and set(x.identity for x in records) == set(roles['train']) and {
        x.session for x in records} == {r['source_session']}, 'Training data access mismatch')
    writej(folder / 'training_access.json',
           dict(n_images=len(records), n_identities=len(roles['train']), session=r['source_session'],
                splits=list(cfg.train_splits), test_every=0, test_sessions=[], scheduled_parallel_jobs=p['jobs']))
    expect = readj(out / 'audit/pretrained_backbone.json')['backbone_sha256']

    def factory(n, c, device):
        need(n == len(roles['train']), 'Wrong classifier size');
        m = model_for(rt, r, c, True, False)
        need(tensor_hash(m.backbone) == expect, 'Pretrained backbone differs from primed cache')
        if m.feature_level == 's8': m = s8.shorten(m)
        return m.to(device)

    pst.build_model = factory
    cp, summary = pst.train_one_fold(cfg, r['fold'], roles['train'], roles['validation'], roles['test'], IDS, folder,
                                     dev)
    need(Path(cp) == folder / 'best_checkpoint.pt', 'Unexpected trainer checkpoint location')
    writej(folder / 'encoder_complete.json',
           dict(job=r, design_hash=sha(out / 'experiment_design.json'), checkpoint_sha256=sha(cp),
                config_hash=oh(asdict(cfg)), selected_epoch=int(summary['best_epoch']),
                summary_sha256=sha(folder / 'training_summary.json')))
    checkpoint_info(p, r, rt)


def embed(rt, cfg, m, session, split, ids):
    torch, pst, ab, s8, dev, _ = rt
    e = pst.collect_embeddings(m, pst.make_eval_loader(cfg, session, split, list(ids), max_images_per_identity=5), dev,
                               cfg)
    need(collections.Counter(e.identities) == collections.Counter({i: 5 for i in ids}),
         f'Unexpected image counts in {session}/{split}')
    need(bool(torch.isfinite(e.embeddings).all()), 'Nonfinite retrieval embedding');
    return e


def subset(rt, e, ids):
    torch, pst, *_ = rt;
    wanted = set(ids);
    ix = [i for i, x in enumerate(e.identities) if x in wanted]
    # Preserve ordering and recompute labels for subset. Retrieval uses identity strings.
    mp = {i: n for n, i in enumerate(sorted(ids))}
    return pst.EmbeddingSet(embeddings=e.embeddings[ix], labels=torch.tensor([mp[e.identities[i]] for i in ix]),
                            paths=[e.paths[i] for i in ix], identities=[e.identities[i] for i in ix])


def eval_folder(p, r, phase): return Path(p['out']) / 'evaluations' / phase / r['relative_dir']


def expected_scopes(phase): return VAL_SCOPES if phase == 'validation' else ('full_test',)


def check_rows(rows, r, phase):
    s = r['source_session'];
    targets = SESSIONS[SESSIONS.index(s):];
    scopes = expected_scopes(phase)
    need(len(rows) == len(scopes) * len(targets) and {(x['gallery_scope'], x['query_session']) for x in rows} == set(
        itertools.product(scopes, targets)), 'Incomplete/duplicate checkpoint evaluations')
    roles = ROLES[str(r['fold'])];
    ni = len(roles['validation' if phase == 'validation' else 'test'])
    for x in rows:
        need(x['variant'] == r['variant'] and int(x['seed']) == r['seed'] and int(x['fold']) == r['fold'] and x[
            'source_session'] == s, 'Evaluation key differs')
        ng = ni if x['gallery_scope'] == 'validation' else len(roles['train']) + len(roles['validation']) if x[
                                                                                                                 'gallery_scope'] == 'train_validation' else 311
        need(int(x['num_queries']) == 5 * ni and int(x['n_query_identities']) == ni and int(
            x['n_gallery_identities']) == ng, 'Retrieval cardinalities differ')
        need(all(math.isfinite(float(x[k])) and 0 <= float(x[k]) <= 1 for k in METRICS), 'Invalid retrieval metric')
        need(abs(float(x['image_map5']) - float(x['image_mapr'])) < 1e-6, 'Five-shot mAP@5 and mAP@R differ')


def evaluation_key(p, r, phase, info):
    return dict(job=r, phase=phase, checkpoint=info, design_sha256=sha(Path(p['out']) / 'experiment_design.json'),
                selection_lock_sha256=sha(Path(p['out']) / 'selection_lock.json') if phase == 'test' else None)


def cache_rows(p, r, phase, key):
    d = eval_folder(p, r, phase);
    mark = d / 'complete.json'
    if not mark.is_file(): return None
    m = readj(mark);
    need(m['key'] == key, f'Evaluation cache differs: {d}')
    for name, h in m['files'].items(): need(sha(d / name) == h, f'Cached output changed: {d / name}')
    rows = readc(d / 'raw.csv');
    check_rows(rows, r, phase);
    return rows


def evaluation(p, r, phase, rt, save=True):
    info = checkpoint_info(p, r, rt);
    key = evaluation_key(p, r, phase, info);
    d = eval_folder(p, r, phase)
    if save:
        old = cache_rows(p, r, phase, key)
        if old is not None: return old, None
    torch, pst, ab, s8, dev, _ = rt;
    roles = ROLES[str(r['fold'])];
    s = r['source_session'];
    f = r['fold']
    # Original trainer seeds with seed+fold. Common inference runtime fixes benchmark off.
    pst.set_seed(r['seed'] + f);
    torch.backends.cudnn.benchmark = False
    m, ck, cfg = checkpoint_info(p, r, rt, load=True);
    scopes = expected_scopes(phase)
    qids = roles['validation'] if phase == 'validation' else roles['test']
    gids = sorted(roles['train'] + roles['validation']) if phase == 'validation' else IDS
    rows = [];
    qr = [];
    ir = []
    with torch.inference_mode():
        g = embed(rt, cfg, m, s, 'pool', gids)
        gg = {'train_validation': g, 'validation': subset(rt, g, qids)} if phase == 'validation' else {'full_test': g}
        for t in SESSIONS[SESSIONS.index(s):]:
            q = embed(rt, cfg, m, t, 'support', qids)
            for scope in scopes:
                result, queries, identities = pst.evaluate_reid(gg[scope], q, f, phase, s, t, cfg.top_k,
                                                                trajectory_remove_outliers=cfg.trajectory_remove_outliers,
                                                                trajectory_min_frames_for_removal=cfg.trajectory_min_frames_for_removal)
                meta = dict(variant=r['variant'], seed=r['seed'], fold=f, source_session=s, query_session=t,
                            gallery_scope=scope, phase=phase, origin=r['origin'], selected_epoch=int(ck['epoch']),
                            elapsed_days=DAYS[t] - DAYS[s], horizon=SESSIONS.index(t) - SESSIONS.index(s))
                row = dict(**meta, n_gallery_identities=len(set(gg[scope].identities)), n_query_identities=len(qids),
                           **asdict(result))
                rows.append(row)
                qr.extend({**x, **meta} for x in queries);
                ir.extend({**x, **meta} for x in identities)
                print(
                    f'[{phase.upper()}] {r["variant"]} seed={r["seed"]} F{f} {s}->{t} {scope} mAP5={100 * row["image_mapr"]:.4f}%',
                    flush=True)
    check_rows(rows, r, phase)
    sig = oh(dict(queries=[
        (x['gallery_scope'], x['query_session'], x['query_path'], x['image_top1_identity'], x['image_true_rank'],
         x['image_apr'], x['prototype_top1_identity']) for x in qr],
                  identities=[(x['gallery_scope'], x['query_session'], x['true_identity'], x['mean_score_prediction'],
                               x['mean_score_true_rank']) for x in ir]))
    if save:
        d.mkdir(parents=True, exist_ok=True);
        writec(d / 'raw.csv', rows);
        writec(d / 'query_results.csv.gz', qr);
        writec(d / 'identity_results.csv.gz', ir)
        # Record rather than hide differences from native same-session checkpoint metrics.
        if phase == 'validation':
            ref = ck['validation_metrics'];
            same = next(x for x in rows if x['query_session'] == s and x['gallery_scope'] == 'train_validation')
            writej(d / 'same_session_reproduction.json',
                   dict(archived={k: float(ref[k]) for k in METRICS}, recomputed={k: same[k] for k in METRICS},
                        delta_pp={k: 100 * (same[k] - float(ref[k])) for k in METRICS},
                        note='Common benchmark-off native AMP may differ numerically from original training-time evaluation. No test-based reselection.'))
        writej(d / 'complexity.json', dict(registered_parameters=sum(x.numel() for x in m.parameters()),
                                           requires_grad_parameters=sum(
                                               x.numel() for x in m.parameters() if x.requires_grad),
                                           note='Registered parameters include inactive deeper backbone stages/classifier; not executed FLOPs.'))
        names = ['raw.csv', 'query_results.csv.gz', 'identity_results.csv.gz', 'complexity.json'] + (
            ['same_session_reproduction.json'] if phase == 'validation' else [])
        writej(d / 'complete.json', dict(key=key, files={n: sha(d / n) for n in names}, prediction_signature=sig))
    del m, ck, g, gg, q;
    torch.cuda.empty_cache();
    return rows, sig


def repeatability(p, jobs, rt):
    out = Path(p['out']);
    path = out / 'audit/common_runtime_repeatability.json';
    r = next(x for x in jobs if
             x['variant'] == REUSED and x['seed'] == 42 and x['fold'] == 1 and x['source_session'] == 'S06')
    if path.is_file(): need(
        readj(path)['status'] == 'PASS' and readj(path)['design_sha256'] == sha(out / 'experiment_design.json'),
        'Repeatability audit invalid');return
    a, aa = evaluation(p, r, 'validation', rt, False);
    b, bb = evaluation(p, r, 'validation', rt, False)
    rec = dict(status='PASS' if aa == bb and a == b else 'FAIL', job=r,
               design_sha256=sha(out / 'experiment_design.json'), prediction_signatures=[aa, bb],
               note='Two repeated native-AMP benchmark-off evaluations on validation identities only; finite diagnostic, not proof of all inference reproducibility.')
    writej(path, rec);
    need(rec['status'] == 'PASS', 'Common-runtime validation repeatability failed; no test inference authorized')


def report_index(rows, phase):
    scopes = expected_scopes(phase);
    index = {}
    exp = {(v, seed, f, s, t, sc) for v, seed, f in itertools.product(VARIANTS, SEEDS, FOLDS) for s in SOURCES for t in
           SESSIONS[SESSIONS.index(s):] for sc in scopes}
    for r in rows:
        k = (r['variant'], int(r['seed']), int(r['fold']), r['source_session'], r['query_session'], r['gallery_scope'])
        need(k not in index, 'Duplicate report key: ' + str(k));
        index[k] = r
        need(all(math.isfinite(float(r[m])) and 0 <= float(r[m]) <= 1 for m in METRICS), 'Invalid metric in report')
    need(set(index) == exp, f'Incomplete report: {len(exp - set(index))} missing; {len(set(index) - exp)} extra');
    return index


def ci(xs):
    need(len(xs) == 5, 'Uncertainty unit must be five fold means');
    m = st.mean(xs);
    sd = st.stdev(xs);
    h = 2.776445105 * sd / math.sqrt(5)
    return dict(mean_delta_pp=m, sd_pp=sd, nominal_95ci_low_pp=m - h, nominal_95ci_high_pp=m + h,
                positive_folds=sum(x > 1e-12 for x in xs), negative_folds=sum(x < -1e-12 for x in xs), n_folds=5)


def report_groups():
    g = [('overall_forward', PAIRS), ('matched_cst_six', tuple(x for x in PAIRS if x[0] != 'S03')),
         ('overall_same_session', tuple((s, s) for s in SOURCES))]
    g.extend((f'pair_{s}_to_{t}', ((s, t),)) for s, t in PAIRS)
    g.extend((f'same_{s}', ((s, s),)) for s in SOURCES)
    g.extend((f'horizon_{h}', tuple((s, t) for s, t in PAIRS if SESSIONS.index(t) - SESSIONS.index(s) == h)) for h in
             range(1, 5))
    g.extend([('long_gaps_ge63d', tuple((s, t) for s, t in PAIRS if DAYS[t] - DAYS[s] >= 63))]);
    return g


def reports(p, rows, phase):
    ix = report_index(rows, phase);
    out = Path(p['out']) / 'reports' / phase;
    summary = [];
    byfold = [];
    byseedfold = [];
    byseed = [];
    contrasts = [];
    diffs = [];
    seed_diffs = []
    for sc in expected_scopes(phase):
        for group, pairs in report_groups():
            n = len(pairs);
            vals = {}
            for v, seed, f in itertools.product(VARIANTS, SEEDS, FOLDS):
                q = [ix[v, seed, f, s, t, sc] for s, t in pairs]
                vals[v, seed, f] = {m: 100 * st.mean(float(x[m]) for x in q) for m in METRICS}
                byseedfold.append(
                    dict(scope=sc, group=group, variant=v, seed=seed, fold=f, n_pairs=n, **vals[v, seed, f]))
            folds = {(v, f): {m: st.mean(vals[v, seed, f][m] for seed in SEEDS) for m in METRICS} for v, f in
                     itertools.product(VARIANTS, FOLDS)}
            seeds = {(v, seed): {m: st.mean(vals[v, seed, f][m] for f in FOLDS) for m in METRICS} for v, seed in
                     itertools.product(VARIANTS, SEEDS)}
            for v, f in folds: byfold.append(
                dict(scope=sc, group=group, variant=v, fold=f, n_pairs=n, n_seeds=3, **folds[v, f]))
            for v, seed in seeds: byseed.append(
                dict(scope=sc, group=group, variant=v, seed=seed, n_pairs=n, n_folds=5, **seeds[v, seed]))
            for v in VARIANTS:
                z = dict(scope=sc, group=group, variant=v, label=LABELS[v], n_pairs=n, n_evaluations=n * 15, n_folds=5,
                         n_seeds=3)
                if n == 1: z.update(source_session=pairs[0][0], query_session=pairs[0][1],
                                    elapsed_days=DAYS[pairs[0][1]] - DAYS[pairs[0][0]])
                for m in METRICS:
                    xs = [folds[v, f][m] for f in FOLDS];
                    z[m + '_mean_percent'] = st.mean(xs);
                    z[m + '_sd_pp'] = st.stdev(xs)
                summary.append(z)
            # All unordered pairs, signed left - right. Also easy to filter reference comparisons.
            for a, b in itertools.combinations(VARIANTS, 2):
                for m in METRICS:
                    d = [folds[b, f][m] - folds[a, f][m] for f in FOLDS]
                    common = dict(scope=sc, group=group, left=b, right=a, metric=m, n_pairs=n)
                    contrasts.append(dict(**common, **ci(d)))
                    diffs.extend(dict(**common, fold=f, delta_pp=x) for f, x in zip(FOLDS, d))
                    seed_diffs.extend(
                        dict(**common, seed=seed, delta_pp=seeds[b, seed][m] - seeds[a, seed][m]) for seed in SEEDS)
    writec(out / 'raw.csv', rows);
    writec(out / 'summary_all_groups.csv', summary);
    writec(out / 'by_fold_percent.csv', byfold);
    writec(out / 'by_seed_percent.csv', byseed);
    writec(out / 'by_seed_fold_percent.csv', byseedfold)
    writec(out / 'by_pair_percent.csv', [x for x in summary if x['group'].startswith('pair_')]);
    writec(out / 'by_horizon_percent.csv', [x for x in summary if x['group'].startswith('horizon_')]);
    writec(out / 'same_session_percent.csv',
           [x for x in summary if x['group'].startswith('same_') or x['group'] == 'overall_same_session'])
    writec(out / 'paired_contrasts.csv', contrasts);
    writec(out / 'paired_differences_by_fold.csv', diffs);
    writec(out / 'paired_contrasts_by_seed.csv', seed_diffs)
    gap_rows = []
    for sc in expected_scopes(phase):
        for group, pairs in report_groups():
            for left, right, question in GAP_CONTRASTS:
                for m in METRICS:
                    ds = [100 * st.mean(
                        float(ix[left, seed, f, a, b, sc][m]) - float(ix[right, seed, f, a, b, sc][m]) for seed in SEEDS
                        for a, b in pairs) for f in FOLDS]
                    gap_rows.append(dict(scope=sc, group=group, left=left, right=right, contrast=question, metric=m,
                                         n_pairs=len(pairs), **ci(ds)))
    writec(out / 'gap_controlled_contrasts.csv', gap_rows)
    primary_sc = 'validation' if phase == 'validation' else 'full_test';
    overall = [x for x in summary if x['scope'] == primary_sc and x['group'] == 'overall_forward'];
    overall.sort(key=lambda x: -x['image_mapr_mean_percent'])
    writec(out / 'summary.csv', overall)
    md = [CAUTION, '', 'Primary gallery scope: ' + primary_sc, '',
          '| Encoder | mAP@5 (%) | Image Rank-1 (%) | Score-fused Rank-1 (%) |', '|---|---:|---:|---:|']
    tex = [r'\begin{tabular}{lrrr}', r'\toprule',
           r'Encoder & mAP@5 (\%) & Image Rank-1 (\%) & Score-fused Rank-1 (\%) \\', r'\midrule']
    for r in overall:
        md.append('| ' + r['label'] + ' | ' + ' | '.join(
            f'{r[m + "_mean_percent"]:.3f} +/- {r[m + "_sd_pp"]:.3f}' for m in METRICS) + ' |')
        tex.append(r['label'] + ' & ' + ' & '.join(
            f'${r[m + "_mean_percent"]:.3f} \\pm {r[m + "_sd_pp"]:.3f}$' for m in METRICS) + r' \\')
    tex.extend([r'\bottomrule', r'\end{tabular}']);
    atomic_text(out / 'SUMMARY.md', '\n'.join(md) + '\n');
    atomic_text(out / 'paper_table.tex', '\n'.join(tex) + '\n');
    print('\n'.join(md), flush=True)
    return overall, summary, byfold


def make_lock(p, jobs, rows):
    ix = report_index(rows, 'validation');
    scores = {};
    fold_scores = {}
    for v in VARIANTS:
        fold_scores[v] = {str(f): 100 * st.mean(
            st.mean(float(ix[v, seed, f, s, t, 'validation']['image_mapr']) for s, t in PAIRS) for seed in SEEDS) for f
                          in FOLDS}
        scores[v] = st.mean(fold_scores[v].values())
    best = max(scores.values());
    winner = next(v for v in VARIANTS if abs(scores[v] - best) <= 1e-12)
    fold_winners = {str(f): next(
        v for v in VARIANTS if abs(fold_scores[v][str(f)] - max(fold_scores[w][str(f)] for w in VARIANTS)) <= 1e-12) for
                    f in FOLDS}
    out = Path(p['out']);
    lock = dict(primary=winner, validation_map5_percent=scores, fold_validation_map5_percent=fold_scores,
                fold_specific_validation_winners=fold_winners,
                fold_specific_analysis='secondary; select within each fold using only its validation identities; not independent nested CV',
                criterion='strict temporal validation mAP@5; ten forward pairs within seed/fold; three seeds within fold; equal mean across five folds; exact ties by variant order',
                candidate_order=list(VARIANTS), design_sha256=sha(out / 'experiment_design.json'),
                validation_raw_sha256=sha(out / 'reports/validation/raw.csv'), checkpoints={},
                all_candidates_test_reporting='exploratory; no test-based reselection', caution=CAUTION)
    # Check every checkpoint before locking. No PyTorch is needed for byte provenance.
    lock['checkpoints'] = {r['relative_dir']: checkpoint_contract_no_runtime(p, r) for r in jobs}
    path = out / 'selection_lock.json'
    if path.exists():
        need(readj(path) == lock, 'Selection lock changed; do not overwrite')
    else:
        writej(path, lock)
    writec(out / 'reports/fold_specific_validation_selection.csv', [
        dict(fold=f, variant=v, validation_map5_percent=fold_scores[v][str(f)], fold_selected=v == fold_winners[str(f)])
        for f in FOLDS for v in VARIANTS])
    print(f'[LOCKED] {winner}: {best:.9f}% strict temporal validation mAP@5; fold winners={fold_winners}', flush=True);
    return lock


def checkpoint_contract_no_runtime(p, r):
    folder = Path(r['folder']);
    cp = folder / 'best_checkpoint.pt'
    if r['origin'] == 'verified_recent_reuse':
        ref = REFERENCE['prior_checkpoints'][r['relative_dir']];
        need(readj(folder / 'reviewer_complete.json') == ref['marker'], 'Prior marker changed');
        expect = ref['checkpoint_sha256'];
        cfg = ref['config_hash'];
        epoch = ref['selected_epoch'];
        need(sha(folder / 'training_summary.json') == ref['summary_sha256'], 'Prior summary changed')
    else:
        ref = readj(folder / 'encoder_complete.json');
        need(ref['job'] == r and ref['design_hash'] == sha(Path(p['out']) / 'experiment_design.json'),
             'Training completion contract changed');
        expect = ref['checkpoint_sha256'];
        cfg = ref['config_hash'];
        epoch = ref['selected_epoch'];
        need(sha(folder / 'training_summary.json') == ref['summary_sha256'], 'Summary changed')
    need(sha(cp) == expect, f'Checkpoint hash mismatch: {cp}');
    return dict(checkpoint_sha256=expect, config_hash=cfg, selected_epoch=epoch)


def verify_lock(p, jobs):
    out = Path(p['out']);
    lock = readj(out / 'selection_lock.json');
    need(lock['design_sha256'] == sha(out / 'experiment_design.json') and lock['validation_raw_sha256'] == sha(
        out / 'reports/validation/raw.csv'), 'Frozen selection evidence changed')
    # Recalculate strictly from validation, not from any test output.
    return make_lock(p, jobs, readc(out / 'reports/validation/raw.csv'))


def collect_phase(p, jobs, phase):
    rows = []
    for r in jobs:
        info = checkpoint_contract_no_runtime(p, r);
        key = evaluation_key(p, r, phase, info);
        rr = cache_rows(p, r, phase, key);
        need(rr is not None, f'Missing {phase} stage {r["relative_dir"]}');
        rows.extend(rr)
    report_index(rows, phase);
    return rows


def training_audit(p, jobs):
    rows = []
    for r in jobs:
        d = Path(r['folder']);
        sm = readj(d / 'training_summary.json');
        hist = readc(d / 'training_history.csv');
        reason = sm['selection_reason']
        eligible = [x for x in hist if int(x['epoch']) >= 30];
        plateau = [x for x in eligible if float(x['val_image_mapr']) >= .99]
        rows.append(dict(variant=r['variant'], seed=r['seed'], fold=r['fold'], source_session=r['source_session'],
                         origin=r['origin'], best_epoch=sm['best_epoch'], stop_epoch=max(int(x['epoch']) for x in hist),
                         selected_reason=reason, selected_by_tiebreak=int('tie' in reason),
                         n_eligible_epochs=len(eligible), n_plateau_epochs=len(plateau),
                         native_best_val_map5_percent=100 * sm['best_val_image_mapr'],
                         native_best_val_image_rank1_percent=100 * sm['best_val_image_rank1'],
                         native_best_val_fused_rank1_percent=100 * sm['best_val_mean_score_rank1'],
                         n_train_identities=sm['num_train_identities'],
                         n_validation_identities=sm['num_validation_identities'],
                         n_test_identities=sm['num_test_identities']))
    writec(Path(p['out']) / 'reports/checkpoint_selection_audit.csv', rows)
    writec(Path(p['out']) / 'reports/checkpoint_selection_by_variant.csv', [dict(variant=v, n_checkpoints=60,
                                                                                 selected_by_tiebreak=sum(
                                                                                     x['selected_by_tiebreak'] for x in
                                                                                     rows if x['variant'] == v),
                                                                                 n_with_plateau=sum(
                                                                                     x['n_plateau_epochs'] > 0 for x in
                                                                                     rows if x['variant'] == v),
                                                                                 mean_selected_epoch=st.mean(
                                                                                     x['best_epoch'] for x in rows if
                                                                                     x['variant'] == v)) for v in
                                                                            VARIANTS])
    # Preserve selected and terminal training geometry; low effective rank is diagnostic, not proof of collapse.
    diag = []
    for r in jobs:
        hist = readc(Path(r['folder']) / 'training_history.csv');
        sm = readj(Path(r['folder']) / 'training_summary.json');
        sel = next(x for x in hist if int(x['epoch']) == int(sm['best_epoch']))
        for name, h in [('selected', sel), ('terminal', hist[-1])]:
            cols = ('loss', 'proto_triplet_loss', 'positive_distance', 'negative_distance', 'distance_gap',
                    'triplet_violation_fraction', 'val_image_mapr', 'val_image_rank1', 'val_mean_score_rank1',
                    'val_alignment', 'val_uniformity', 'val_rankme', 'val_rankme_ratio', 'gradient_norm',
                    'epoch_time_sec', 'peak_memory_mb')
            diag.append(dict(variant=r['variant'], seed=r['seed'], fold=r['fold'], source_session=r['source_session'],
                             origin=r['origin'], epoch_kind=name, epoch=h['epoch'], **{k: h.get(k, '') for k in cols}))
    writec(Path(p['out']) / 'reports/gap_training_geometry_diagnostics.csv', diag)
    complexity = [];
    same = []
    for r in jobs:
        d = eval_folder(p, r, 'validation');
        c = readj(d / 'complexity.json');
        q = readj(d / 'same_session_reproduction.json')
        complexity.append(
            dict(variant=r['variant'], seed=r['seed'], fold=r['fold'], source_session=r['source_session'], **c))
        same.append(dict(variant=r['variant'], seed=r['seed'], fold=r['fold'], source_session=r['source_session'],
                         **{m + '_delta_pp': q['delta_pp'][m] for m in METRICS}))
    writec(Path(p['out']) / 'reports/registered_parameter_counts.csv', complexity);
    writec(Path(p['out']) / 'reports/same_session_reproduction_differences.csv', same)
    old = {(r['seed'], r['fold'], r['source_session'], r['query_session'], r['gallery_scope']): r for r in
           REFERENCE['prior_validation']};
    repro = []
    for r in jobs:
        if r['origin'] != 'verified_recent_reuse': continue
        for x in readc(eval_folder(p, r, 'validation') / 'raw.csv'):
            k = (int(x['seed']), int(x['fold']), x['source_session'], x['query_session'], x['gallery_scope'])
            if k not in old: continue
            y = old[k];
            repro.append(dict(seed=k[0], fold=k[1], source_session=k[2], query_session=k[3], scope=k[4],
                              **{m + '_delta_pp': 100 * (float(x[m]) - y[m]) for m in METRICS}))
    if repro: writec(Path(p['out']) / 'reports/reused_s8_validation_reproduction.csv', repro)


def final_report(p, jobs, lock):
    out = Path(p['out']);
    v = readc(out / 'reports/validation/summary_all_groups.csv');
    t = readc(out / 'reports/test/summary_all_groups.csv');
    vs = {(r['group'], r['variant']): r for r in v if r['scope'] == 'validation'};
    ts = {(r['group'], r['variant']): r for r in t if r['scope'] == 'full_test'};
    rr = []
    for group, _ in report_groups():
        for enc in VARIANTS:
            a, b = vs[group, enc], ts[group, enc];
            z = dict(group=group, variant=enc, selected_before_test=enc == lock['primary'], n_pairs=a['n_pairs'])
            for phase, r in [('validation', a), ('test', b)]:
                for m in METRICS: z[f'{phase}_{m}_mean_percent'] = float(r[m + '_mean_percent']);z[
                    f'{phase}_{m}_sd_pp'] = float(r[m + '_sd_pp'])
            rr.append(z)
    writec(out / 'reports/validation_test_comparison.csv', rr)
    # Fold-specific validation selection is fixed in the same lock, before any test.
    ft = readc(out / 'reports/test/by_fold_percent.csv');
    fw = lock['fold_specific_validation_winners'];
    chosen = []
    for group, _ in report_groups():
        for f in FOLDS:
            enc = fw[str(f)];
            row = next(x for x in ft if
                       x['scope'] == 'full_test' and x['group'] == group and x['variant'] == enc and int(
                           x['fold']) == f);
            chosen.append(row)
    writec(out / 'reports/fold_specific_selected_test_by_fold.csv', chosen)
    fold_selected = []
    for group, _ in report_groups():
        subset_rows = [x for x in chosen if x['group'] == group];
        z = dict(group=group, n_folds=5, selection='within each fold validation only; secondary estimate')
        for m in METRICS:
            xs = [float(x[m]) for x in subset_rows];
            z[m + '_mean_percent'] = st.mean(xs);
            z[m + '_sd_pp'] = st.stdev(xs)
        fold_selected.append(z)
    writec(out / 'reports/fold_specific_selected_test_summary.csv', fold_selected)
    overall = [r for r in rr if r['group'] == 'overall_forward'];
    overall.sort(key=lambda r: -r['validation_image_mapr_mean_percent'])
    lines = [CAUTION, '', f'Locked validation-selected encoder: **{lock["primary"]}**.', '',
             f'Locked per-fold validation winners (secondary selection analysis): {fw}.', '',
             '| Encoder | Validation mAP@5 | Validation Image R1 | Validation fused R1 | Test mAP@5 | Test Image R1 | Test fused R1 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in overall:
        lines.append('| ' + LABELS[r['variant']] + ' | ' + ' | '.join(
            f'{r[f"{phase}_{m}_mean_percent"]:.3f} +/- {r[f"{phase}_{m}_sd_pp"]:.3f}' for phase in
            ('validation', 'test') for m in METRICS) + ' |')
    lines.extend(['',
                  'All validation and test scores were freshly evaluated in a common benchmark-off native AMP inference runtime. Previous S8 weights were reused only when their original provenance passed. Same-session scores are diagnostic, not the architecture-selection criterion.',
                  '',
                  'If the selected encoder differs from the encoder used in the existing CST experiments, report CST as conditional on its original encoder; do not relabel old CST results as the new encoder. A genuinely changed full pipeline requires CST training/evaluation under the newly selected encoder.'])
    atomic_text(out / 'reports/SUMMARY.md', '\n'.join(lines) + '\n');
    print('\n'.join(lines), flush=True)
    # Compact paired differences against two predefined architecture references.
    ds = []
    for row in rr:
        for ref in ('orig_gap', 's8_gap', 's8_gap_bn', 's8_gem_bn', REUSED):
            if row['variant'] == ref: continue
            other = next(x for x in rr if x['group'] == row['group'] and x['variant'] == ref)
            ds.append(dict(group=row['group'], variant=row['variant'], reference=ref, **{
                f'{phase}_{m}_delta_pp': row[f'{phase}_{m}_mean_percent'] - other[f'{phase}_{m}_mean_percent'] for phase
                in ('validation', 'test') for m in METRICS}))
    writec(out / 'reports/validation_test_deltas.csv', ds)
    # Publication plots, with temporal pairs ordered by elapsed days and all variants visible.
    import matplotlib;
    matplotlib.use('Agg');
    import matplotlib.pyplot as plt
    ordered = sorted(PAIRS, key=lambda x: DAYS[x[1]] - DAYS[x[0]])
    for m in METRICS:
        fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.4), sharey=True)
        for axis, phase in zip(ax, ('validation', 'test')):
            for enc in VARIANTS:
                vv = [next(r for r in rr if r['group'] == f'pair_{s}_to_{t}' and r['variant'] == enc)[
                          f'{phase}_{m}_mean_percent'] for s, t in ordered]
                axis.plot([DAYS[t] - DAYS[s] for s, t in ordered], vv, marker='o', label=LABELS[enc],
                          linewidth=2 if enc == lock['primary'] else 1.15, markersize=3)
            axis.set(title='Strict temporal validation' if phase == 'validation' else 'Full-gallery temporal test',
                     xlabel='Elapsed days');
            axis.grid(alpha=.22);
            axis.set_ylim(0, 101)
        ax[0].set_ylabel(DISPLAY[m] + ' (%)');
        handles, labels = ax[1].get_legend_handles_labels();
        fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=8, frameon=False);
        fig.tight_layout(rect=(0, .13, 1, 1))
        d = out / 'reports/figures';
        d.mkdir(parents=True, exist_ok=True);
        fig.savefig(d / f'{m}_temporal_validation_and_test.png', dpi=300);
        fig.savefig(d / f'{m}_temporal_validation_and_test.pdf');
        plt.close(fig)


def export(p, jobs, phase):
    out = Path(p['out']);
    name = 'encoder_three_seed_validation_results.zip' if phase == 'validation' else 'encoder_three_seed_complete_results.zip';
    dest = out / name;
    tmp = out / (name + '.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for sub in ('audit', 'reports', 'evaluations/validation') + (
        () if phase == 'validation' else ('evaluations/test',)):
            for f in sorted((out / sub).rglob('*')):
                if f.is_file() and not f.name.endswith('.tmp') and not (phase == 'validation' and (
                'test' in f.relative_to(out / 'reports').parts if sub == 'reports' else False)):
                    # No test reports in a validation-only export, even if a later test exists.
                    rel = f.relative_to(out).as_posix()
                    if phase == 'validation' and (rel.startswith('reports/test/') or rel.startswith(
                        'reports/validation_test') or rel.startswith(
                        'reports/fold_specific_selected_test') or rel.startswith(
                        'reports/figures/') or rel == 'reports/SUMMARY.md'): continue
                    z.write(f, rel)
        for fn in ('experiment_design.json', 'run_plan.csv', 'selection_lock.json', 'VALIDATION_COMPLETE.json',
                   'TEST_COMPLETE.json'):
            if phase == 'validation' and fn == 'TEST_COMPLETE.json': continue
            if (out / fn).is_file(): z.write(out / fn, fn)
        for r in jobs:
            folder = Path(r['folder'])
            for fn in ('training_summary.json', 'training_history.csv', 'training_access.json', 'identity_roles.csv',
                       'reviewer_complete.json', 'encoder_complete.json', 'run_config.json', 'encoder_variant.json'):
                if (folder / fn).is_file(): z.write(folder / fn, 'checkpoint_metadata/' + r['relative_dir'] + '/' + fn)
        for fn in ('best_settings.json', 'rankings.csv', 'trial_summary.csv'):
            f = out / 'speed_benchmark' / fn
            if f.is_file(): z.write(f, 'speed_benchmark/' + fn)
        z.write(Path(__file__), 'code/' + Path(__file__).name)
    tmp.replace(dest);
    print('[EXPORTED]', dest, flush=True)


def worker(spec):
    p = spec['params'];
    r = spec['job'];
    phase = spec['phase'];
    need(sha(Path(__file__)) == spec['script_sha256'], 'Worker script changed');
    verify_sources(p)
    out = Path(p['out']);
    need(sha(out / 'experiment_design.json') == spec['design_sha256'], 'Worker design changed')
    if phase == 'test':
        lock = readj(out / 'selection_lock.json');
        need(sha(out / 'selection_lock.json') == spec['selection_lock_sha256'] and lock['validation_raw_sha256'] == sha(
            out / 'reports/validation/raw.csv'), 'Test lock changed')
        need(checkpoint_contract_no_runtime(p, r) == lock['checkpoints'][r['relative_dir']],
             'Checkpoint differs from frozen validation')
    rt = runtime(p)
    if phase == 'training':
        train(p, r, rt)
        return
    evaluation(p, r, phase, rt)


def telemetry(p):
    """Current free host/GPU resources. Fail closed if GPU telemetry is unavailable."""
    try:
        raw = subprocess.check_output(
            ['nvidia-smi', '-i', str(p['gpu_index']), '--query-gpu=uuid,memory.total,memory.free,utilization.gpu',
             '--format=csv,noheader,nounits'], text=True, timeout=10).strip().splitlines()
        need(len(raw) == 1, 'GPU selector must identify exactly one physical GPU')
        uuid, total, free, util = [x.strip() for x in raw[0].split(',')]
        ram = next(int(x.split()[1]) / 1048576 for x in Path('/proc/meminfo').read_text().splitlines() if
                   x.startswith('MemAvailable:'))
        shm = shutil.disk_usage('/dev/shm').free / 2 ** 30
        return dict(uuid=uuid, gpu_total_gib=float(total) / 1024, gpu_free_gib=float(free) / 1024,
                    gpu_util_percent=float(util), ram_free_gib=ram, shm_free_gib=shm)
    except (OSError, ValueError, subprocess.SubprocessError, StopIteration) as e:
        raise RuntimeError('Cannot monitor host/GPU resources; check nvidia-smi and --gpu-index') from e


def check_gpu_mapping(p, rt):
    torch, _, _, _, dev, _ = rt;
    info = telemetry(p);
    prop = torch.cuda.get_device_properties(dev)
    need(abs(prop.total_memory / 2 ** 30 - info['gpu_total_gib']) < 2,
         'GPU telemetry points at a different-size device')
    uuid = getattr(prop, 'uuid', None)
    if uuid is not None:
        need(str(uuid).lower().removeprefix('gpu-') == info['uuid'].lower().removeprefix('gpu-'),
             'GPU telemetry UUID does not match CUDA device')
    else:
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible:
            selector = visible.split(',')[dev.index or 0].strip()
            need(selector == str(p['gpu_index']) or selector == info['uuid'],
                 'Specify --gpu-index matching CUDA_VISIBLE_DEVICES')
        else:
            need(str(p['gpu_index']) == str(dev.index or 0) or torch.cuda.device_count() == 1,
                 'Specify matching physical GPU index')
    print('[GPU RESOURCE AUDIT]', info, flush=True)


def cpu_budget():
    n = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    try:
        quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if quota != 'max': n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return n


def resource_cap(p):
    info = telemetry(p)
    return max(1, min(max(1, (cpu_budget() - 1) // (TRAIN_WORKERS + THREADS)),
                      max(1, int((info['ram_free_gib'] - RAM_RESERVE_GIB) / (CACHE_GIB + 2))),
                      max(1, int(info['shm_free_gib'] / .16))))


def admit(p):
    t = telemetry(p)
    return t['gpu_free_gib'] >= GPU_RESERVE_GIB + 3 and t['ram_free_gib'] >= RAM_RESERVE_GIB + 3 and t[
        'shm_free_gib'] >= .16, t


def spawn(p, flag, spec, folder, tag):
    folder.mkdir(parents=True, exist_ok=True);
    cfg = folder / (tag + '.json');
    writej(cfg, spec);
    log = folder / (tag + f'_{time.time_ns()}.log')
    env = os.environ.copy();
    env.update(PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', MPLBACKEND='Agg',
               **{k: '1' for k in
                  ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
    with log.open('w') as f: proc = subprocess.Popen(
        [sys.executable, '-u', str(Path(__file__).resolve()), flag, str(cfg)], cwd=p['root'], stdout=f,
        stderr=subprocess.STDOUT, env=env, start_new_session=True)
    return proc, log


def stop_workers(active):
    for proc, *_ in active:
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError): os.killpg(proc.pid, signal.SIGTERM)
    for proc, *_ in active:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def mixed_order(queue):
    # Interleave architecture and seed/fold/session; no experimental changes.
    groups = {v: collections.deque(r for r in queue if r['variant'] == v) for v in VARIANTS}
    order = []
    while any(groups.values()):
        for v in VARIANTS:
            if groups[v]: order.append(groups[v].popleft())
    return order


class BenchmarkComplete(Exception): pass


def benchmark_worker(spec):
    p = spec['params'];
    r = spec['job'];
    need(spec['script_sha256'] == sha(__file__), 'Benchmark script differs');
    verify_sources(p)
    rt = runtime(p);
    torch, pst, ab, s8, dev, _ = rt;
    roles = ROLES[str(r['fold'])];
    cfg = config(p, r, pst);
    folder = Path(r['folder']);
    folder.mkdir(parents=True, exist_ok=True)

    def factory(n, c, device):
        need(n == len(roles['train']), 'Wrong classifier size');
        return model_for(rt, r, c, True, True).to(device)

    pst.build_model = factory;
    original = pst.append_csv;
    start = None;
    records = []

    def hook(path, row, fieldnames):
        nonlocal start
        original(path, row, fieldnames)
        if Path(path).name != 'training_history.csv': return
        e = int(row['epoch']);
        now = time.time()
        if e == BENCH_WARMUP: start = now
        if e > BENCH_WARMUP: records.append(
            dict(epoch=e, epoch_time_sec=float(row['epoch_time_sec']), peak_memory_mb=float(row['peak_memory_mb'])))
        if e == BENCH_WARMUP + BENCH_MEASURE:
            need(start is not None and len(records) == BENCH_MEASURE, 'Missing benchmark epochs')
            writej(folder / 'speed_result.json',
                   dict(job=r, start=start, end=now, measured_epochs=BENCH_MEASURE, records=records));
            raise BenchmarkComplete

    pst.append_csv = hook
    try:
        pst.train_one_fold(cfg, r['fold'], roles['train'], roles['validation'], roles['test'], IDS, folder, dev)
    except BenchmarkComplete:
        return
    raise RuntimeError('Native benchmark ended before the measured epochs')


def benchmark(p, rt):
    check_gpu_mapping(p, rt);
    torch, pst, *_ = rt;
    out = Path(p['out']) / 'speed_benchmark';
    out.mkdir(parents=True, exist_ok=True)
    # Four fixed representative architectures repeated in every trial. This
    # compares equal architecture mixes, not S8-only versus deep workloads.
    mix = ('orig_gap', 'orig_gem_bn', 's8_gap_bn', 'fishencoder_full')
    counts = sorted(set(int(x) for x in p['bench_jobs'].split(',')))
    need(counts and all(x >= 4 and x % 4 == 0 for x in counts),
         'Benchmark job counts must be positive multiples of four (balanced architecture mix).')
    cap = resource_cap(p);
    counts = [x for x in counts if x <= cap];
    need(counts, f'No requested benchmark count fits current host cap {cap}; use --jobs for a smaller production run.')
    # Populate the exact pretrained cache before the offline workers start.
    r = dict(seed=42, variant=mix[0], source_session='S03', fold=1, folder=str(out / 'prime'))
    m = model_for(rt, r, config(p, r, pst), True, False);
    del m;
    gc.collect();
    torch.cuda.empty_cache()
    stamp = str(time.time_ns());
    results = [];
    details = []
    for n in counts:
        print(f'[BENCHMARK] {n} concurrent jobs; {BENCH_WARMUP} warmup + {BENCH_MEASURE} measured epochs', flush=True)
        trial = out / stamp / f'jobs_{n:02d}';
        active = [];
        started = time.monotonic();
        failure = '';
        peak = 0.0;
        last = 0
        try:
            for i in range(n):
                ok, t = admit(p);
                need(ok, f'Insufficient resources during benchmark launch: {t}')
                v = mix[i % 4];
                rep = i // 4;
                folder = trial / f'worker_{i:02d}'
                r = dict(seed=SEEDS[rep % 3], variant=v, source_session=SOURCES[rep % 4], fold=FOLDS[rep % 5],
                         folder=str(folder))
                proc, log = spawn(p, '--bench-worker', dict(params=p, job=r, script_sha256=sha(__file__)),
                                  trial / 'logs', f'w{i:02d}')
                active.append((proc, r, log));
                time.sleep(.4)
            while True:
                t = telemetry(p);
                peak = max(peak, t['gpu_total_gib'] - t['gpu_free_gib'])
                bad = [(pr, r, lg) for pr, r, lg in active if pr.poll() not in (None, 0)]
                if bad: raise RuntimeError(
                    'Benchmark worker failed: ' + str(bad[0][2]) + '\n' + bad[0][2].read_text(errors='replace')[-1500:])
                if all(pr.poll() == 0 for pr, _, _ in active): break
                need(time.monotonic() - started < p['bench_timeout'], 'Benchmark trial timed out')
                if time.monotonic() - last >= PROGRESS_SECONDS: print('[BENCHMARK RESOURCE]', n, t,
                                                                      flush=True);last = time.monotonic()
                time.sleep(2)
            rr = [readj(Path(r['folder']) / 'speed_result.json') for _, r, _ in active]
            wall = max(x['end'] for x in rr) - min(x['start'] for x in rr)
            rate = n * BENCH_MEASURE * 60 / wall
            for x in rr: details.append(dict(jobs=n, trial=stamp, **x['job'], measured_seconds=x['end'] - x['start'],
                                             peak_memory_mb=max(a['peak_memory_mb'] for a in x['records'])))
            results.append(
                dict(jobs=n, status='PASS', model_epochs_per_min=rate, full_trial_seconds=time.monotonic() - started,
                     peak_gpu_used_gib=peak, error=''))
        except Exception as e:
            failure = str(e);
            results.append(
                dict(jobs=n, status='FAIL', model_epochs_per_min=0, full_trial_seconds=time.monotonic() - started,
                     peak_gpu_used_gib=peak, error=failure));
            print('[BENCHMARK FAILED]', n, failure, flush=True)
        finally:
            stop_workers(active)
        writec(out / 'trial_summary.csv', results)
        if details: writec(out / 'worker_details.csv', details)
        time.sleep(3)
    passed = sorted((r for r in results if r['status'] == 'PASS'),
                    key=lambda r: (-r['model_epochs_per_min'], r['jobs']))
    need(passed, 'No benchmark candidate completed; inspect trial logs and choose a smaller --jobs manually.')
    writec(out / 'rankings.csv', passed);
    best = passed[0]
    writej(out / 'best_settings.json',
           dict(jobs=best['jobs'], model_epochs_per_min=best['model_epochs_per_min'], script_sha256=sha(__file__),
                device=p['device'], gpu_index=p['gpu_index'], data_digest=REFERENCE['dataset_digest'], runtime=rt[-1],
                mix=list(mix), trial=stamp,
                note='Highest measured throughput of successful short trials; not a guaranteed global optimum.'))
    print('[BENCHMARK WINNER]', best, flush=True)


def run_eval_sequential(p, jobs, phase, rt):
    for i, r in enumerate(jobs, 1):
        evaluation(p, r, phase, rt)
        print(f'[PROGRESS] {phase} {i}/{len(jobs)} ({100 * i / len(jobs):.1f}%)', flush=True)


def run_jobs(p, jobs, phase):
    need(phase == 'training', 'Use the common sequential inference runtime for validation/test')
    out = Path(p['out']);
    queue = [];
    done = 0
    for r in jobs:
        if r['origin'] == 'verified_recent_reuse' or (Path(r['folder']) / 'encoder_complete.json').is_file():
            checkpoint_contract_no_runtime(p, r);done += 1
        else:
            queue.append(r)
    queue = collections.deque(mixed_order(queue));
    total = len(jobs)
    maxjobs = min(p['jobs'], resource_cap(p));
    print(f'[SCHEDULER] requested {p["jobs"]}; host-capped {maxjobs}; {done}/{total} complete', flush=True)
    if not queue: return
    active = [];
    retry = collections.Counter();
    last = 0;
    blocked_since = None;
    next_launch = 0
    logroot = out / 'logs/training'
    try:
        while queue or active:
            # Poll exits before launching, especially after an OOM.
            for proc, r, log in active[:]:
                status = proc.poll()
                if status is None: continue
                active.remove((proc, r, log))
                if status != 0:
                    msg = log.read_text(errors='replace')[-8000:];
                    key = r['relative_dir'];
                    low = msg.lower()
                    if (
                            'cuda out of memory' in low or 'outofmemoryerror' in low or 'cudnn_status_alloc_failed' in low) and \
                            retry[key] < 2 and maxjobs > 1:
                        retry[key] += 1;
                        maxjobs = max(1, maxjobs - 1);
                        queue.appendleft(r);
                        next_launch = time.monotonic() + 10
                        print(
                            f'[OOM RETRY] {key}; concurrency reduced to {maxjobs}; preserved failed folder on restart',
                            flush=True);
                        continue
                    raise RuntimeError(f'Worker failed ({status}): {key}; log {log}\n' + msg)
                checkpoint_contract_no_runtime(p, r);
                done += 1;
                print(f'[COMPLETE] training {done}/{total} {r["relative_dir"]}', flush=True)
            if queue and len(active) < maxjobs and time.monotonic() >= next_launch:
                ok, t = admit(p)
                if ok:
                    blocked_since = None;
                    r = queue.popleft();
                    tag = f'{r["variant"]}_s{r["seed"]}_{r["source_session"]}_f{r["fold"]}'
                    spec = dict(params=dict(p, jobs=maxjobs), job=r, phase='training', script_sha256=sha(__file__),
                                design_sha256=sha(out / 'experiment_design.json'), selection_lock_sha256=None)
                    proc, log = spawn(p, '--worker', spec, logroot, tag);
                    active.append((proc, r, log));
                    next_launch = time.monotonic() + 2
                    print('[START]', tag, 'pid', proc.pid, flush=True)
                elif not active:
                    if blocked_since is None: blocked_since = time.monotonic()
                    need(time.monotonic() - blocked_since < 120,
                         f'No worker can be admitted; insufficient resources: {t}')
            if time.monotonic() - last >= PROGRESS_SECONDS:
                states = [];
                t = telemetry(p)
                for _, r, log in active:
                    history = Path(r['folder']) / 'training_history.csv';
                    epoch = 'starting'
                    if history.is_file():
                        try:
                            epoch = readc(history)[-1]['epoch']
                        except (IndexError, OSError, KeyError):
                            pass
                    states.append(
                        dict(variant=r['variant'], seed=r['seed'], fold=r['fold'], session=r['source_session'],
                             epoch=epoch, log=str(log)))
                writej(out / 'progress.json',
                       dict(phase=phase, completed=done, total=total, queued=len(queue), active=states,
                            concurrency_cap=maxjobs, resources=t, retries=dict(retry)))
                print(
                    f'[PROGRESS] training {done}/{total} ({100 * done / total:.1f}%) | active {len(active)}/{maxjobs} | queued {len(queue)} | GPU {t["gpu_util_percent"]:.0f}% | VRAM free {t["gpu_free_gib"]:.1f} GiB | RAM free {t["ram_free_gib"]:.1f} GiB',
                    flush=True);
                last = time.monotonic()
            if queue or active: time.sleep(1)
    finally:
        stop_workers(active)


@contextlib.contextmanager
def exclusive(out):
    import fcntl
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.coordinator.lock').open('w') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another encoder-selection coordinator is using this output directory')
        yield


def design_record(p, jobs, rt):
    return dict(version=VERSION, script_sha256=sha(Path(__file__)),
                reference_archive_sha256=REFERENCE['archive_sha256'], source_hashes=REFERENCE['source_hashes'],
                data_digest=REFERENCE['dataset_digest'], roles_hash=REFERENCE['roles_hash'], runtime=rt[-1],
                data=p['data'], prior=p['prior'], seed_list=list(SEEDS), fold_list=list(FOLDS), variants=list(VARIANTS),
                source_sessions=list(SOURCES), pairs=[list(x) for x in PAIRS],
                selection='strict validation-only gallery; common encoder, ten pairs, three seeds, five folds',
                inference_scheduling='all validation and test evaluations run sequentially after training; same native AMP benchmark-off runtime',
                training_parallelism='prior S8 12-job run; mixed encoder benchmark can select concurrency; admission control and bounded OOM retry may lower actual job count; concurrency affects scheduling only; scientific settings unchanged',
                added_architectures={v: REFERENCE['variants'][v] for v in ADDED_VARIANTS},
                gap_contrasts=[list(x) for x in GAP_CONTRASTS], backbone_feature_strides=[4, 8, 16],
                same_session_checkpoint='native train+validation gallery; validation queries; source session only',
                training_workers=p['train_workers'], eval_workers=p['eval_workers'], threads=p['threads'],
                cache_gib=p['cache_gib'], amp=True, fast_s8=True, eval_benchmark=False,
                execution_jobs=[dict(r) for r in jobs], caution=CAUTION)


def self_test():
    import tempfile
    need(len(PAIRS) == 10 and len(REFERENCE['prior_checkpoints']) == 60 and len(REFERENCE['legacy_training']) == 120,
         'Reference counts')
    with tempfile.TemporaryDirectory() as td:
        p = dict(out=td);
        allrows = {}
        for phase in ('validation', 'test'):
            rr = []
            for v, seed, f, s in itertools.product(VARIANTS, SEEDS, FOLDS, SOURCES):
                for t, sc in itertools.product(SESSIONS[SESSIONS.index(s):], expected_scopes(phase)):
                    x = .3 + .05 * VARIANTS.index(v) + .001 * f + .00001 * (seed % 100) + .002 * SESSIONS.index(t)
                    rr.append(dict(variant=v, seed=seed, fold=f, source_session=s, query_session=t, gallery_scope=sc,
                                   **{m: x for m in METRICS}))
            idx = report_index(rr, phase);
            need(len(idx) == (3360 if phase == 'validation' else 1680), 'Expected evaluation count differs')
            try:
                report_index(rr[:-1], phase)
            except RuntimeError:
                pass
            else:
                raise AssertionError('Incomplete grid not rejected')
            try:
                report_index(rr + [rr[0]], phase)
            except RuntimeError:
                pass
            else:
                raise AssertionError('Duplicate grid not rejected')
            ov, su, bf = reports(p, rr, phase);
            need(ov[0]['variant'] == 'fishencoder_full', 'Synthetic selection ordering wrong');
            allrows[phase] = rr
            # Verify paired means and five-fold uncertainty on synthetic equal differences.
            cs = readc(Path(td) / 'reports' / phase / 'paired_contrasts.csv');
            q = next(x for x in cs if
                     x['group'] == 'overall_forward' and x['left'] == 'orig_gem_bn' and x['right'] == 'orig_gap' and x[
                         'metric'] == 'image_mapr')
            need(abs(float(q['mean_delta_pp']) - 5) < 1e-9 and int(q['positive_folds']) == 5,
                 'Paired aggregation incorrect')
        # Exercise the actual on-disk frozen-selection contract with dummy files.
        out = Path(td);
        writej(out / 'experiment_design.json', {'synthetic': True});
        jobs = []
        for seed, v, src, f in itertools.product(SEEDS, VARIANTS, SOURCES, FOLDS):
            rel = path_for(seed, v, src, f);
            folder = out / 'models' / rel;
            folder.mkdir(parents=True)
            row = dict(seed=seed, variant=v, source_session=src, fold=f, relative_dir=rel, origin='new_training',
                       folder=str(folder));
            jobs.append(row)
            (folder / 'best_checkpoint.pt').write_bytes(rel.encode());
            writej(folder / 'training_summary.json', {'best_epoch': 42})
            writej(folder / 'encoder_complete.json', dict(job=row, design_hash=sha(out / 'experiment_design.json'),
                                                          checkpoint_sha256=sha(folder / 'best_checkpoint.pt'),
                                                          config_hash='synthetic', selected_epoch=42,
                                                          summary_sha256=sha(folder / 'training_summary.json')))
        lock = make_lock(p, jobs, allrows['validation']);
        need(lock['primary'] == 'fishencoder_full', 'Lock must select validation winner');
        need(verify_lock(p, jobs) == lock, 'Lock reconstruction failed')
        # Alter a test result only: selection must not change.
        allrows['test'][0]['image_mapr'] = 0.99;
        reports(p, allrows['test'], 'test');
        need(verify_lock(p, jobs) == lock, 'Test result affected selection')
        final_report(p, jobs, lock)
        need((out / 'reports/figures/image_mapr_temporal_validation_and_test.png').is_file(), 'Plot not generated')
        export(p, jobs, 'validation')
        with zipfile.ZipFile(out / 'encoder_three_seed_validation_results.zip') as z:
            need(not any(n.startswith('reports/test/') or n.startswith('evaluations/test/') or n.startswith(
                'reports/validation_test') for n in z.namelist()), 'Test report leaked into validation export')
        # A changed validation CSV must stop the test lock.
        with (out / 'reports/validation/raw.csv').open('a') as f:
            f.write('\n')
        try:
            verify_lock(p, jobs)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Changed validation evidence not rejected')
    print(
        '[SELF TEST PASS] Complete grids, duplicate/missing rejection, immutable validation lock, paired statistics, plots and validation-only ZIP export. No real GPU inference performed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode',
                        choices=('plan', 'audit', 'benchmark', 'train_validate', 'test', 'all', 'report', 'export',
                                 'self-test'), default=MODE)
    parser.add_argument('--root', default=str(ROOT));
    parser.add_argument('--data-root');
    parser.add_argument('--prior-root');
    parser.add_argument('--legacy-root');
    parser.add_argument('--out');
    parser.add_argument('--device', default=DEVICE);
    parser.add_argument('--jobs', type=int, default=None, help='Override measured concurrency or default 12')
    parser.add_argument('--fresh-all', action='store_true',
                        help='Retrain all 480 instead of reusing verified recent S8 checkpoints; use a different --out.')
    parser.add_argument('--retrain-missing-s8', action='store_true',
                        help='Explicitly train missing recent S8 weights; never accept a corrupted/mismatched prior checkpoint.')
    parser.add_argument('--gpu-index', default='0',
                        help='Physical nvidia-smi GPU index or UUID corresponding to --device')
    parser.add_argument('--bench-jobs', default=','.join(map(str, BENCH_JOBS)),
                        help='Comma-separated candidate parallel job counts')
    parser.add_argument('--bench-timeout', type=int, default=BENCH_TIMEOUT)
    parser.add_argument('--worker', help=argparse.SUPPRESS);
    parser.add_argument('--bench-worker', help=argparse.SUPPRESS);
    a = parser.parse_args()
    if a.worker: worker(readj(a.worker));return
    if a.bench_worker: benchmark_worker(readj(a.bench_worker));return
    if a.mode == 'self-test': self_test();return
    need(a.jobs is None or a.jobs >= 1, '--jobs must be positive');
    p = params(a)
    settings = Path(p['out']) / 'speed_benchmark/best_settings.json'
    if a.jobs is None and settings.is_file() and a.mode != 'benchmark':
        b = readj(settings);
        need(b['script_sha256'] == sha(__file__) and b['device'] == p['device'] and b['gpu_index'] == p['gpu_index'] and
             b['data_digest'] == REFERENCE['dataset_digest'],
             'Stale benchmark settings; rerun benchmark or explicitly set --jobs')
        p['jobs'] = int(b['jobs']);
        print('[MEASURED CONCURRENCY]', p['jobs'], flush=True)
    jobs = plan(p);
    show_plan(p, jobs)
    if a.mode == 'plan': return
    out = Path(p['out'])
    with exclusive(out):
        verify_sources(p)
        # Verify paths and data before any training or test inference.
        verify_data(p);
        verify_recent(p, jobs);
        legacy_inventory(p, True)
        if (out / 'experiment_design.json').is_file(): need(
            readj(out / 'experiment_design.json')['execution_jobs'] == jobs,
            'Existing run plan differs; use new output directory.')
        writec(out / 'run_plan.csv', jobs)
        if a.mode == 'audit': print('[AUDIT PASS] Source/data/reuse checks; no new model training or inference.');return
        rt = runtime(p)
        if a.mode == 'benchmark':
            benchmark(p, rt);
            return
        record = design_record(p, jobs, rt);
        dp = out / 'experiment_design.json'
        if dp.is_file():
            need(readj(dp) == record, 'Design changed; use original settings or a new output directory.')
        else:
            need(a.mode in ('train_validate', 'all'),
                 'Run train_validate first to establish the design and validation lock.');writej(dp, record)
        if a.mode in ('train_validate', 'all'):
            check_gpu_mapping(p, rt);
            prime_and_audit(p, rt, jobs)
            rt[0].cuda.empty_cache()
            # Complete independent native training before any new forward inference.
            run_jobs(p, jobs, 'training');
            repeatability(p, jobs, rt);
            run_eval_sequential(p, jobs, 'validation', rt)
            rows = collect_phase(p, jobs, 'validation');
            reports(p, rows, 'validation');
            training_audit(p, jobs);
            lock = make_lock(p, jobs, rows)
            writej(out / 'VALIDATION_COMPLETE.json',
                   dict(n_rows=len(rows), selection_lock_sha256=sha(out / 'selection_lock.json'),
                        primary=lock['primary'],
                        note='Validation only; earlier historical test observations acknowledged.'))
            export(p, jobs, 'validation')
            if a.mode == 'train_validate': print(
                '[COMPLETE] Validation locked. Review validation ZIP before running --mode test.');return
        lock = verify_lock(p, jobs);
        need(readj(out / 'VALIDATION_COMPLETE.json')['selection_lock_sha256'] == sha(out / 'selection_lock.json'),
             'Validation completion marker differs');
        repeatability(p, jobs, rt)
        if a.mode in ('test', 'all'): run_eval_sequential(p, jobs, 'test', rt)
        if a.mode in ('test', 'all', 'report', 'export'):
            rows = collect_phase(p, jobs, 'test');
            reports(p, rows, 'test');
            final_report(p, jobs, lock)
            writej(out / 'TEST_COMPLETE.json',
                   dict(n_forward_rows=1200, n_same_session_rows=480, n_rows=len(rows), primary=lock['primary'],
                        selection_lock_sha256=sha(out / 'selection_lock.json'), caution=CAUTION))
            export(p, jobs, 'test');
            print('[COMPLETE] All eight encoder configurations evaluated; primary remains', lock['primary'], flush=True)


if __name__ == '__main__': main()
