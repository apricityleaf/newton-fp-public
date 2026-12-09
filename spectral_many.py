# 多数の軌道について spectral_test.py の並べ替え検定を行い、
# 「並べ替えた列で統計量が実測値以上になった割合」の分布が一様かを調べる。
# p=1000003 で (a, b, x0) を無作為に選び、長さ 400 以上の軌道 400 本を使う。
# 無作為な並び順と区別できないなら、この割合は 0 から 1 に一様に分布する。

import numpy as np
import spectral_test as st
from scipy import stats as ss
rng=np.random.default_rng(7); p=1000003
pm=[];pk=[]
while len(pm)<400:
    a,b,x0=(int(v) for v in rng.integers(1,p,3))
    xs=st.orbit(p,a,b,x0)
    if len(xs)<400: continue
    m,ks=st.stats(xs,p)
    sm,sk=zip(*(st.stats(rng.permutation(xs),p) for _ in range(300)))
    pm.append((np.sum(np.array(sm)>=m)+1)/301); pk.append((np.sum(np.array(sk)>=ks)+1)/301)
pm=np.array(pm);pk=np.array(pk)
print("orbits",len(pm),"count q<0.05 (M):",int((pm<0.05).sum()))
for name,q in (("M",pm),("KS",pk)):
    print(name,"mean",q.mean().round(3),"frac<0.05",(q<0.05).mean().round(3),"frac<0.1",(q<0.1).mean().round(3),"uniformity KS p",ss.kstest(q,'uniform').pvalue.round(3))

# q は 1/301, 2/301, ..., 1 の離散値を取るので、連続一様分布との KS 検定は近似になる。
# 同じ離散一様分布から 400 個を引く模擬実験で KS 統計量の分布を作り、p 値を較正する。
d_obs = ss.kstest(pm, 'uniform').statistic
sim = np.array([ss.kstest(rng.integers(1, 302, len(pm)) / 301, 'uniform').statistic
                for _ in range(20000)])
print("M: KS statistic", round(float(d_obs), 4),
      "calibrated p (discrete null, 20000 sims):", round(float((sim >= d_obs).mean()), 3))
