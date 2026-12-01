THREad the Needle
thren

Work in progress...

06/11/26
it now seems that DOP853 is the fastest, and was being bottlenecked by max_steps, which is now removed

to do list :
 - change precision of simulation to check if the result is very different
    FOR PHI_V AND MAPPING

python -m thren.test.test_phi_v

06/11/26
it now seems that DOP853 is the fastest, and was being bottlenecked by max_steps, which is now removed

METHOD, PRECISION (ATOL AND RTOL)
s.nfev, len(s.t)
max(abs(jacobi_centered(s, settings)))
calculation time

01/12/26

to do list :
 - find minimum speed (before too chaotic results) depending on m1, m2, d, pos_y
 - find max speed (before velocity gained is too small) depending on m1, m2, d, and pos_y
 - find arrival phase for max velocity
 - find escape angle at max velocity

============

RK23, 0.001
332 92
551.6740503832698
0.0025489330291748047

RK23, 1e-06
2624 847
1.1813462749123573
0.019294261932373047

RK23, 1e-09
25307 8413
0.0016119256615638733
0.18713688850402832

RK23, 1e-12
252431 84130
1.7210841178894043e-06
1.9026031494140625

DOP853, 0.001
350 24
90.70795949548483
0.001644134521484375

DOP853, 1e-06
650 42
0.6994575932621956
0.0025970935821533203

DOP853, 1e-09
1298 85
0.00016429275274276733
0.005134105682373047

DOP853, 1e-12
2498 185
3.0547380447387695e-07
0.009665966033935547

RK45, 0.001
230 31
844.0962535165017
0.0012519359588623047

RK45, 1e-06
668 93
4.195917554199696
0.0034160614013671875

RK45, 1e-09
2102 340
0.0035738125443458557
0.010632991790771484

RK45, 1e-12
8054 1331
2.644956111907959e-06
0.04064679145812988

LSODA, 0.001
330 147
1473.3015737012029
0.002469778060913086

LSODA, 1e-06
693 344
1.9415294006466866
0.0051000118255615234

LSODA, 1e-09
1675 835
0.002189919352531433
0.012037992477416992

LSODA, 1e-12
8067 3659
2.822279930114746e-05
0.05416417121887207