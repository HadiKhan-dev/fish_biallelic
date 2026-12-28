"""Independent small sums for ancestry and endpoint proposals."""
from itertools import product
from types import SimpleNamespace
import numpy as np
import pytest
from haploom import path_search as ps, path_mesh as link


def close(x,y):
    # Independent probability and log-domain reductions.
    np.testing.assert_allclose(x,y,rtol=1.e-8,atol=1.e-9)


@pytest.mark.parametrize("sizes",[(2,1,3),(3,2,2,3)])
def test_chain_edges_against_diploid_enumeration(sizes):
    rng=np.random.default_rng(73)
    w=[rng.uniform(.05,1.,(a,b))for a,b in zip(sizes,sizes[1:])]
    e=[]
    for n in sizes:
        raw=rng.random((4,n,n))
        e.append(.5*(raw+raw.swapaxes(-1,-2)))
    values=link._expectation(e,w)
    choices=list(product(*map(range,sizes)))
    expected=[np.zeros_like(a)for a in w]
    for i in range(4):
        weights=[]
        for a,b in product(choices,repeat=2):
            value=np.prod([q[i,u,v]for q,u,v in zip(e,a,b)])
            for path in (a,b):
                value*=np.prod([q[u,v]for q,u,v in zip(w,path,path[1:])])
            weights.append(value)
        for (a,b),prob in zip(product(choices,repeat=2),weights/np.sum(weights)):
            for path in (a,b):
                for q,u,v in zip(expected,path,path[1:]):q[u,v]+=prob
    for a,b in zip(values,expected):
        close(a,b)
        close(a.sum(),8.)
    edges,_=link.affinities(e,None)
    mirrored,_=link.affinities(e[::-1],None)
    for (i,j),x in edges.items():
        close(x,mirrored[len(e)-1-j,len(e)-1-i].T)


@pytest.mark.parametrize("mass",[0.,.07])
@pytest.mark.parametrize("positions",[[0.],[0.,.034],[0.,.01,.02],[0.,0.,0.],[0.,0.,.036]])
def test_signed_proxy_matches_every_latent_path(mass,positions):
    b=len(positions)
    center=.5*(positions[0]+positions[-1])
    rng=np.random.default_rng(406)
    e=rng.uniform(.005,.95,(b,3,3,2))
    frequency=np.array([.25,.75])
    p=np.r_[(1.-mass)*frequency,mass]
    rows=np.tile([0,1],(b,1))
    delta=-np.expm1(-ps.REDRAWS_PER_MORGAN*np.diff(positions))
    t=np.log(e.reshape((1,b*9,2)))
    grid=ps.Grid(np.logaddexp(t[...,0],t[...,1]),np.arange(b+1)*9,np.full(b,2),delta,
                 np.array([[0,b]]),np.arange(b),mass,t)
    child=SimpleNamespace(lo=0,hi=1,paths=rows,frequency=frequency)
    actual=link.proxy(grid,child,np.array(positions))[0]
    # Enumerate the physical assignments conditional on the two midpoint
    # copies. Propagate the role of the sequenced chromosome exactly.
    def probability(path,anchor):
        out=1.
        for sign in (1,-1):
            held=anchor
            left=center
            idx=[i for i,t in enumerate(positions) if (t<center)==(sign<0)]
            for i in idx[::sign]:
                r=-np.expm1(-ps.REDRAWS_PER_MORGAN*abs(left-positions[i]))
                out*=r*p[path[i]]+(1.-r)*(path[i]==held)
                held=path[i];left=positions[i]
        return out
    options=list(product(range(3),repeat=b))
    paths=[]
    for anchor in range(3):
        q=[probability(path,anchor)for path in options]
        close(sum(q),1.)
        paths.append(q)
    values=np.zeros((len(options),len(options)))
    for i,a in enumerate(options):
        for j,y in enumerate(options):
            x,z=.5,.5
            for k,(u,v)in enumerate(zip(a,y)):
                x,z=(x*e[k,u,v,0]+z*e[k,v,u,1],z*e[k,v,u,0]+x*e[k,u,v,1])
            values[i,j]=x+z
    paths=np.asarray(paths)
    projected=(1.-mass)*paths[:2]+mass*paths[2]
    expected=projected@values@projected.T
    close(actual,expected/expected.max())


def test_all_active_skip_chains_and_zero_information():
    rng=np.random.default_rng(41)
    e=[rng.random((9,k,k)) for k in [2,3,1,4,2,2]]
    e=[t+t.swapaxes(1,2)for t in e]
    e[2].fill(1.)
    for h in (None,1.,2.,3.2):
        edges,trace=link.affinities(e,h)
        expected={(i,j)for i in range(len(e))for j in range(i+1,len(e))if h is None or j-i-1<h}
        assert set(edges)==expected
        assert all(np.isfinite(t).all()for t in edges.values())
        assert all(n>0 and np.isfinite(residual) for _,_,n,residual in trace)
