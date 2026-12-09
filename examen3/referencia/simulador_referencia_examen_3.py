"""Simulador de referencia para el examen 3 · SAM 2026-2. Solo simula; no resuelve filtros.
Python 3, biblioteca estándar. Ver --help. Temperaturas en °C, tiempo en s.
"""
import argparse, csv, math, random
from pathlib import Path

def simulate(seed=101,scenario='nominal',out='datos',dt=1.0):
 if dt not in (1.0,0.5): raise ValueError('dt debe ser 1 o 0.5 s')
 p=Path(out);p.mkdir(parents=True,exist_ok=True)
 phy=random.Random(seed); noise=random.Random(seed+10000)
 nominal=[6000,60000,30000,8,3,.8,.15,12]
 ca,cp,cw,gaw,gap,gwe,gs,gd=[v*phy.uniform(.9,1.1) for v in nominal]
 te=phy.uniform(23,27)
 biases=[phy.uniform(-.3,.3) for _ in range(3)]
 r0=100*phy.uniform(.999,1.001); alpha=.00385*phy.uniform(.995,1.005)
 r25=10000*phy.uniform(.999,1.001); beta=3950*phy.uniform(.995,1.005)
 doors=[]; t=phy.expovariate(.5/3600)
 while t<43200:
  end=t+phy.uniform(20,90);doors.append((t,end));t=end+phy.expovariate(.5/3600)
 def door(t): return float(any(a<=t<b for a,b in doors))
 def deriv(x,t,q):
  a,pr,w=x;g=gs+gd*door(t)
  return [(gaw*(w-a)+gap*(pr-a)+g*(te-a)-q)/ca,gap*(a-pr)/cp,(gwe*(te-w)+gaw*(a-w))/cw]
 def adc(v): return round(max(0,min(3.3,v))/3.3*65535)*3.3/65535
 def sig(a,w):
  ar=a+biases[0]+noise.gauss(0,.15);an=a+biases[1]+noise.gauss(0,.35)
  rr=r0*(1+alpha*ar);rn=r25*math.exp(beta*(1/(an+273.15)-1/298.15))
  vr=adc(3.3*rr/(100+rr));vn=adc(3.3*rn/(100000+rn))
  tr=(100*vr/(3.3-vr)/100-1)/.00385
  rn_nom=100000*vn/(3.3-vn)
  tn=1/(1/298.15+math.log(rn_nom/10000)/3950)-273.15
  return [vr,vn,tr,tn,w+biases[2]+noise.gauss(0,.20)]
 measurements=[];truth=[];x=[-25.,-25.,-20.45];on=False
 for k in range(int(43200/dt)+1):
  t=k*dt
  if x[0]>=-24:on=True
  elif x[0]<=-26:on=False
  q=250. if on else 0.
  if scenario=='falla' and 14400<=t<21600:q=0.
  if k%int(10/dt)==0:
   s=sig(x[0],x[2]);missing=scenario=='perdida' and 21600<=t<22200
   if missing:s=['']*5
   measurements.append([t,q,te,*s,door(t) if scenario=='nominal' else ''])
   truth.append([t,*x,door(t)])
  if k==int(43200/dt):break
  f1=deriv(x,t,q);f2=deriv([v+dt*d/2 for v,d in zip(x,f1)],t+dt/2,q)
  f3=deriv([v+dt*d/2 for v,d in zip(x,f2)],t+dt/2,q);f4=deriv([v+dt*d for v,d in zip(x,f3)],t+dt,q)
  x=[v+dt*(a+2*b+2*c+d)/6 for v,a,b,c,d in zip(x,f1,f2,f3,f4)]
 stem=f'{scenario}_{seed}'
 for suffix,rows,fields in [('mediciones',measurements,['t_s','q_frio_W','T_amb_C','V_RTD','V_NTC','T_RTD_C','T_NTC_C','T_pared_C','puerta_conocida']),('verdad',truth,['t_s','T_aire_C','T_producto_C','T_pared_C','puerta_real'])]:
  with (p/f'{stem}_{suffix}.csv').open('w',newline='') as f:
   writer=csv.writer(f);writer.writerow(fields);writer.writerows(rows)
 print(stem, 'muestras=',len(truth),'Tproducto min/max=',min(r[2] for r in truth),max(r[2] for r in truth),'aperturas=',len(doors))
 return measurements,truth
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--seed',type=int,default=101);a.add_argument('--scenario',choices=['nominal','puerta_oculta','perdida','falla'],default='nominal');a.add_argument('--out',default='datos');a.add_argument('--dt',type=float,default=1.)
 v=a.parse_args();simulate(v.seed,v.scenario,v.out,v.dt)
