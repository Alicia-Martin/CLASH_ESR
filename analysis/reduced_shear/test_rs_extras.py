"""which of ρ_s, r_s are added, for functions where the answer is known; and the pilot's crashes"""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import rs_sweep as R, esr_lite
T = {'x': (1, 0), '1/x': (1, 0), 'pow(x,a0)': (1, 0), 'a0*pow(x,a1)': (0, 0), 'a0/x': (0, 0), '1/(x*(1+x)**2)': (1, 1), '1/(x*(a0+x)**2)': (1, 0),
     'a0/(x*(1+x)**2)': (0, 1), 'a0/(x*(a1+x)**2)': (0, 0), 'pow(Abs(a0),x)': (1, 0), 'a1*pow(Abs(a0),x)': (0, 0), 'a0+x': (1, 0), 'a0 + 1/x': (1, 0),
     '(a1*pow(Abs(a0),x)+a2)/x': (0, 0), 'pow(Abs(a0),(pow(x,a1)))': (1, 0), 'a0/(a1 - x*pow(x,a2))': (0, 0), 'pow(x,x)': (1, 1),
     '(a0 - 1/x)/(a1 - x**2)': (1, 0)}
bad = 0
for f, want in T.items():
    eq, k = esr_lite.get_eq_numpy(f)
    got = tuple(int(v) for v in R.extras(eq, k))
    bad += got != want
    print('ok ' if got == want else 'BAD', f, got, want)
print('failures', bad)
