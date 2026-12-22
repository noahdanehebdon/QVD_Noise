import csv
import itertools
import tempfile
import numpy as np
from qvd_multistart import (
    QVD, B, U, find_equilibria, structured_candidates,
    vector_from_angles, find_structured_equilibria, recognize_clean_root,
    search_equilibria, run_sweep, same_strategy,
)

I = np.eye(2, dtype=complex)
X = np.array([[0,1],[1,0]], complex)
Y = np.array([[0,-1j],[1j,0]], complex)
Z = np.diag([1,-1]).astype(complex)

def kron_all(items):
    out = np.array([[1]], dtype=complex)
    for item in items:
        out = np.kron(out,item)
    return out

def direct(n,gamma,channel,s,v):
    D=2**n
    J=np.cos(gamma/2)*np.eye(D)-1j*np.sin(gamma/2)*kron_all([Y]*n)
    psi=J[:,0]
    rho=np.outer(psi,psi.conj())
    if channel=="dephasing":
        Ks=[np.sqrt((1+s)/2)*I,np.sqrt((1-s)/2)*Z]
    elif channel=="amplitude_damping":
        Ks=[np.diag([1,np.sqrt(1-s)]),np.array([[0,np.sqrt(s)],[0,0]])]
    else:
        Ks=[np.sqrt(1-3*s/4)*I,*[np.sqrt(s/4)*p for p in (X,Y,Z)]]
    for a in range(n):
        operators=[kron_all([I]*a+[K]+[I]*(n-a-1)) for K in Ks]
        rho=sum(K@rho@K.conj().T for K in operators)
    pi=[]
    for y in range(D):
        n_volunteers=n-y.bit_count()
        a_volunteers=(y>>(n-1))==0
        pi.append(0 if n_volunteers==0 else 2-1/n_volunteers if a_volunteers else 2)
    Pi=np.diag(pi)
    G=[kron_all([Bi]+[U(v)]*(n-1)) for Bi in B]
    M=np.array([[np.trace(rho@Gi.conj().T@J@Pi@J.conj().T@Gj).real for Gj in G] for Gi in G])
    return M,rho,J,Pi

rng=np.random.default_rng(123)
max_matrix=0
max_rho=0
max_payoff=0
cases=0
for n,channel,s,gamma in itertools.product(range(2,6),["dephasing","amplitude_damping","depolarizing"],[0.,.2,.8,1.],[0.,.43,np.pi/2]):
    g=QVD(n,gamma,channel,s)
    v=rng.normal(size=3); v/=np.linalg.norm(v)
    M,rho,J,Pi=direct(n,gamma,channel,s,v)
    rho2=np.diag([g.d[x.bit_count()] for x in range(2**n)]).astype(complex)
    rho2[0,-1]=g.zeta
    rho2[-1,0]=g.zeta.conjugate()
    max_rho=max(max_rho,np.max(np.abs(rho2-rho)))
    max_matrix=max(max_matrix,np.max(np.abs(g.payoff_matrix(v)-M)))
    deviation=rng.normal(size=3); deviation/=np.linalg.norm(deviation)
    W=kron_all([U(deviation)]+[U(v)]*(n-1))
    rho_f=J.conj().T@W@rho@W.conj().T@J
    max_payoff=max(max_payoff,abs(np.trace(Pi@rho_f).real-deviation@g.payoff_matrix(v)@deviation))
    cases+=1
assert max_rho<1e-12 and max_matrix<1e-12 and max_payoff<1e-12

# Analytic Q, A, general Pk tests across a grid (including odd/even n).
threshold_tests=0
for n,gamma,eta in itertools.product(range(2,11),np.linspace(0,np.pi/2,7),np.linspace(0,1,11)):
    g=QVD(n,gamma,"dephasing",eta)
    for k in range(n):
        v=np.array([np.cos(k*np.pi/n), np.sin(k*np.pi/n),0])
        M=g.payoff_matrix(v)
        regret=np.linalg.eigvalsh(M)[-1]-v@M@v
        expected=np.sin(gamma)**2*(eta**n*np.sin(k*np.pi/n)**2-(n-1)/(2*n)*(1-eta**n))>=1/n-1e-10
        assert (regret<1e-9)==expected,(n,gamma,eta,k,regret,expected)
        threshold_tests+=1
    v=np.array([0.,1.,0.])
    M=g.payoff_matrix(v)
    regret=np.linalg.eigvalsh(M)[-1]-v@M@v
    expected=n%2==0 and np.sin(gamma)**2*((3*n-1)*eta**n-(n-1))>=2-1e-10
    assert (regret<1e-9)==expected,(n,gamma,eta,'A',regret,expected)
    threshold_tests+=1
# Completely depolarized payoff matrix should be proportional to I.
g=QVD(6,.7,"depolarizing",1.)
v=np.array([.5,.5,np.sqrt(.5)])
M=g.payoff_matrix(v)
assert np.max(abs(M-np.trace(M)/3*np.eye(3)))<1e-12

# Independent verification of the six equilibria discovered in the default run.
g=QVD(5,np.pi/2,"dephasing",.9)
eq,stationary=find_equilibria(g,n_random=200)
for e in eq:
    M,*_=direct(5,np.pi/2,"dephasing",.9,e["v"])
    assert np.linalg.eigvalsh(M)[-1]-e["v"]@M@e["v"]<1e-10
print(f"passed {cases} randomized dense comparisons; max rho error={max_rho:.3e}; max M error={max_matrix:.3e}; max payoff error={max_payoff:.3e}")
print(f"passed {threshold_tests} analytical threshold comparisons (Q, A, Pk)")
print(f"verified {len(eq)} default numerical candidates independently")

# Verify catalogue coverage, deduplication and exact-candidate recognition.
catalogue = structured_candidates(5, max_denominator=8, max_ratio=2, max_radical=2)
vectors = np.array([c["v"] for c in catalogue])
assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
for i, v in enumerate(vectors):
    others = vectors[i+1:]
    distances = np.minimum(np.linalg.norm(others-v, axis=1),
                           np.linalg.norm(others+v, axis=1))
    assert np.all(distances > 1e-10), "Duplicate catalogue representative"
for v in (vector_from_angles(0, np.pi/5),
          vector_from_angles(0, np.pi/2),
          vector_from_angles(np.pi/3, np.pi/4),
          np.ones(3)/np.sqrt(3),
          np.array([1, np.sqrt(2), 0])/np.sqrt(3)):
    assert any(same_strategy(v, c["v"], 1e-10) for c in catalogue)

# Player-dependent phase denominators must not be cut off by the angle limit.
small_catalogue = structured_candidates(11, max_denominator=3, max_ratio=1, max_radical=1)
for k in range(11):
    assert any(same_strategy(vector_from_angles(0, k*np.pi/11), c["v"], 1e-10)
               for c in small_catalogue)

# The Q^5 phase is not stable at eta=0.9; P_2^5 and P_3^5 are.
g = QVD(5, np.pi/2, "dephasing", 0.9)
clean = find_structured_equilibria(g, catalogue)
q = vector_from_angles(0, np.pi/5)
p2 = vector_from_angles(0, 2*np.pi/5)
p3 = vector_from_angles(0, 3*np.pi/5)
assert not any(same_strategy(q, e["v"]) for e in clean)
assert all(any(same_strategy(v, e["v"]) for e in clean) for v in (p2,p3))
assert recognize_clean_root(g, q, catalogue) is None
recognized = recognize_clean_root(g, -p2 + np.array([1e-8,0,0]), catalogue)
assert recognized is not None and same_strategy(recognized["v"], p2, 1e-10)
# Numerically accepted prescribed candidates must also pass the dense reference.
clean_count = 0
for n, channel, strength, gamma in (
    (5, "dephasing", 0.9, np.pi/2),
    (4, "amplitude_damping", 0.1, np.pi/2),
    (3, "depolarizing", 0.15, np.pi/2),
):
    game = QVD(n, gamma, channel, strength)
    candidates = structured_candidates(n, 6, 2, 2)
    for e in find_structured_equilibria(game, candidates):
        M, *_ = direct(n, gamma, channel, strength, e["v"])
        assert np.linalg.eigvalsh(M)[-1] - e["v"] @ M @ e["v"] < 1e-8
        assert np.linalg.norm(M @ e["v"] - (e["v"] @ M @ e["v"])*e["v"]) < 1e-8
        clean_count += 1

# Combining modes should retain both clean and nonsimple roots without duplicates.
combined, stats = search_equilibria(g, catalogue, "both", n_random=200)
assert stats["clean_equilibria"] == sum(e["clean"] for e in combined)
assert any(e["clean"] for e in combined)
assert any(not e["clean"] for e in combined)
for i,e in enumerate(combined):
    assert not any(same_strategy(e["v"], other["v"]) for other in combined[i+1:])
    if e["clean"]:
        assert e["label"] and any(same_strategy(e["v"], c["v"], 1e-10) for c in catalogue)

# Verify CSV schema and summary counts on a small sweep in a temporary folder.
with tempfile.TemporaryDirectory() as directory:
    eq_path, summary_path = run_sweep(
        [5], [0.5], ["dephasing"], [0.9,1.0], "both",
        max_denominator=4, max_ratio=1, max_radical=1, n_random=10,
        output_dir=directory)
    with eq_path.open(newline="", encoding="utf-8") as f:
        eq_rows = list(csv.DictReader(f))
    with summary_path.open(newline="", encoding="utf-8") as f:
        summary_rows = list(csv.DictReader(f))
    assert len(summary_rows) == 2
    for summary in summary_rows:
        rows = [r for r in eq_rows if r["strength"] == summary["strength"]]
        assert len(rows) == int(summary["total_equilibria"])
        assert sum(r["clean"] == "True" for r in rows) == int(summary["clean_equilibria"])
        assert all(float(r["max_unilateral_gain"]) <= 1e-8 for r in rows)

print(f"passed catalogue checks ({len(catalogue)} distinct prescribed vectors)")
print(f"verified {clean_count} structured equilibria against the independent dense reference")
print("passed recognition, invalid-snap rejection, combined-search and CSV tests")
