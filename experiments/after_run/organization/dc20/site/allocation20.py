from common11 import *
def run(item):
    # True family probability 1/37. Synthetic auxiliary available before outcome.
    # Y=.002-.037*event. Perfect strata, imperfect (80% TPR 10% FPR), uninformative.
    results=[];p=T(1/37)
    for h1,h0 in [(1,0),(.8,.1),(.1,.1)]:
        pi=p*h1+(1-p)*h0
        r1=h1*p/pi;r0=(1-h1)*p/(1-pi)
        sigma=lambda r:.037*(r*(1-r)).sqrt()
        # Proportional plus balanced oversampling. Residualization uses the known conditional mean.
        n=512
        values=[]
        for n1 in [int((n*pi).round()),n//2]:
            n0=n-n1
            s1=pi*sigma(r1);s0=(1-pi)*sigma(r0)
            eff=1/(pi*pi/n1+(1-pi)**2/n0)
            values.append(t.stack([T(n1),T(n0),eff,(s1*s1/n1+s0*s0/n0).sqrt(),(1-r1)**n1*(1-r0)**n0]))
        results.append(dict(tpr=h1,fpr=h0,mass=pi,cond=t.stack([r1,r0]),independent_sd=sigma(p)/n**.5,
            strata=t.stack(values),resid_sd=((pi*sigma(r1)**2+(1-pi)*sigma(r0)**2)/n).sqrt(),
            covariance=-.037*(p*h1-p*pi),census=37))
    return dict(rows=results),None
