"""Finite examples of the matrix identities used in supplement A.1 and A.6."""
import numpy as np

def op(a):
    return np.linalg.norm(a,2)

def check():
    rng=np.random.default_rng(20261209)
    trials=0
    for p,k in ((15,1),(37,3),(61,4)):
        for _ in range(20):
            u=np.linalg.qr(rng.normal(size=(p,p)))[0]
            v=u[:,:k]
            # A tie within the retained block is allowed.
            spectrum=np.r_[np.full(k,p),rng.uniform(0,2,size=p-k)]
            s=(u*spectrum)@u.T
            eye=np.eye(p)
            P=v@v.T
            q=np.linalg.qr(v+0.012*rng.normal(size=v.shape))[0]
            Q=q@q.T
            e=Q-P
            R=s-P@s@P
            ru=(eye-Q)@s@(eye-Q)
            np.testing.assert_allclose(ru-R,-e@R-R@e+e@s@e,atol=2e-12,rtol=0)
            # Compare observation-space regression with the Nystrom expression.
            # Here X is scaled so S = X.T @ X.
            x=np.sqrt(spectrum)[:,None]*u.T
            z=np.linalg.qr(x@q,mode="reduced")[0]
            ls=(x.T@z)@(x.T@z).T
            sw=s@q
            np.testing.assert_allclose(ls,sw@np.linalg.solve(q.T@sw,sw.T),atol=2e-12,rtol=0)
            residual=s-ls
            assert np.linalg.eigvalsh(residual)[0]>=-2e-12
            np.testing.assert_allclose(residual@q,0,atol=2e-12,rtol=0)
            nxt=np.linalg.qr(sw,mode="reduced")[0]
            plus=nxt@nxt.T
            difference=plus@s@plus-ls
            np.testing.assert_allclose(difference,plus@residual@plus,atol=2e-12,rtol=0)
            assert np.linalg.eigvalsh(difference)[0]>=-2e-12
            tan_angle=op((eye-P)@q)/np.linalg.svd(v.T@q,compute_uv=False)[-1]
            t=np.sqrt(max(spectrum[k:])/spectrum[k-1])*tan_angle
            assert np.abs(ls-P@s@P).max()<=max(np.diag(s))*t/np.hypot(1,t)+2e-12
            d=np.linalg.norm(e,axis=0).max()
            bound=2*d*np.sqrt(max(spectrum[k:])*max(np.diag(s)))+d*d*op(s)
            assert np.abs(ru-R).max()<=bound+2e-12
            w=np.linalg.qr(v+0.01*(rng.normal(size=v.shape)+1j*rng.normal(size=v.shape)))[0]
            B=w@w.conj().T
            eps=op(B-P)
            assert eps<0.5 and op(B.real-P)<=eps+1e-12
            h=np.column_stack((w.real,w.imag))
            z=np.linalg.svd(h,full_matrices=False)[0][:,:k]
            Pr=z@z.T
            assert op(Pr-B.real)<=eps+2e-12 and op(Pr-P)<=2*eps+2e-12
            assert np.linalg.eigvalsh(z.T@s@z)[0]>0
            trials+=1
    print(f"Projected residual, least-squares refit, extra update and real subspace checks passed on {trials} examples.")

if __name__=="__main__":
    check()
