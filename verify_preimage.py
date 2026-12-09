# 判別式による逆像の個数の分類を、実測と照合する（報告書 2.5 節）。
#
# 各 (a, b) について、N(x)=y となる x の個数を数え、
# 判別式 D(y) = -108 (ay+b)(y^3+ay+b) の平方剰余性から予測される個数と一致するかを調べる。
#   - 逆像 2 個は D(y)=0 の点（f の根と -b/a）に限られる
#   - D(y) が非剰余なら 1 個、剰余なら 0 個か 3 個
# p <= 2003 の 8 個の素数で、重根を持たない (a, b) を乱数（seedは固定）で選ぶ。

import random, math
def leg(v,p):
    v%=p
    if v==0: return 0
    return 1 if pow(v,(p-1)//2,p)==1 else -1
def run(p,a,b):
    inv=[0]*p
    for i in range(1,p): inv[i]=pow(i,p-2,p)
    cnt=[0]*p; poles=0
    for x in range(p):
        d=(3*x*x+a)%p
        if d==0: poles+=1; continue
        cnt[(2*x*x*x-b)*inv[d]%p]+=1
    n=[cnt.count(k) for k in range(4)]
    ok=True; two=set()
    for y in range(p):
        D=(-108*(a*y+b)*(y**3+a*y+b))%p
        s=leg(D,p); k=cnt[y]
        if k==2:
            two.add(y)
            if s!=0: ok=False
        elif k==1:
            if s==1: ok=False # s=-1、または不定形みたいな形 (いわゆるpole-cancel)
        else:
            if s==-1: ok=False
    crit={y for y in range(p) if (y**3+a*y+b)%p==0}
    if a%p: crit.add((-b*inv[a%p])%p)
    S=sum(leg(-3*(a*y+b)*(y**3+a*y+b),p) for y in range(p))
    return n,poles,ok,two<=crit,S
random.seed(1)
bad=0;mx=0
for p in [7,11,13,101,211,499,1009,2003]:
    for _ in range(40 if p<600 else 6):
        a=random.randrange(p);b=random.randrange(p)
        if (4*a**3+27*b*b)%p==0: continue
        n,poles,ok,sub,S=run(p,a,b)
        ident = (n[1]+2*n[2]+3*n[3]==p-poles)
        if not(ok and sub and ident and n[2]<=4 and abs(S)<=3*math.sqrt(p)): bad+=1; print("BAD",p,a,b,n,ok,sub,ident,S)
        mx=max(mx,abs(S)/math.sqrt(p))
print("bad",bad,"max|S|/sqrt p",mx)
for p,a,b in [(211,5,4),(2003,5,4),(100003,5,4)]:
    n,poles,ok,sub,S=run(p,a,b); print(p,n,[round(v/p,4) for v in n],poles,ok,sub,S, round(3*math.sqrt(p),1))
