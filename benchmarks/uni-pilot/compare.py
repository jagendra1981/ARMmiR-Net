"""From repository root with CUDA PyTorch, NumPy and scikit-learn:
PYTHONPATH=. P7_DATA=/private/pilot python benchmarks/uni-pilot/compare.py
Requires the original private manifest.json (patient, tss, fold, project,
rna.id, slides[0].id), corresponding .npz caches and .sha checksums,
pilot.pt and replay.npz. Writes baseline checkpoints and comparison.csv
inside P7_DATA. Use a working copy. No data download or UNI training.
CSV names follow KINDS plus mol/image/concat for flat MLPs and five SVMs."""
import os,json,hashlib,csv
from pathlib import Path
D=Path(os.environ['P7_DATA'])
def ready(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()==p.with_suffix('.sha').read_text().strip()
import torch,numpy as np,itertools
from armmirnet.model import ARMmiRNet
from sklearn.metrics import f1_score,accuracy_score
torch.manual_seed(17)
cases=json.loads((D/'manifest.json').read_text())
tr,va,te=[[i for i,r in enumerate(cases) if f(int(r['fold']))] for f in [lambda x:x>0,lambda x:x==0,lambda x:x<0]]
assert [len(tr),len(va),len(te)]==[8,4,6] and len({x['patient'] for x in cases})==18
sites=[{cases[i]['tss'] for i in ix} for ix in [tr,va,te]]
assert sum(map(len,sites))==len(set.union(*sites))
labels=['GBM','LGG']
y=np.array([labels.index(r['project']) for r in cases])
X=[];H=[]
for r in cases:
 p,q=[D/(x['id']+'.npz') for x in (r['rna'],r['slides'][0])]
 assert ready(p) and ready(q)
 X.append(np.load(p)['m'])
 with np.load(q) as f:
  a=f['feat']
  assert len(a)==len(f['xy']) and 0<len(a)<=64 and a.shape[1]==1024 and np.isfinite(a).all()
  H.append(torch.tensor(a,dtype=torch.float32,device='cuda')[None])
X=np.stack(X);assert X.shape==(18,932,3) and np.isfinite(X).all()
v=X[tr,:,1];X[:,:,1]=(X[:,:,1]-v.mean(0))/np.maximum(v.std(0),1e-6)
X=torch.tensor(X,device='cuda')
from armmirnet.baselines import Baseline,KINDS
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from copy import deepcopy
assert sum(h.shape[1] for h in H)==1006
assert len(set(s['id'] for r in cases for s in r['slides']))==18
assert all(r['rna']['barcode'][:15]==r['slides'][0]['barcode'][:15] for r in cases)
assert all(np.bincount(y[ix]).tolist()==[len(ix)//2]*2 for ix in (tr,va,te))
class Flat(nn.Module):
 def __init__(self,k):
  super().__init__()
  self.k=k
  sizes={'mol':[2796],'image':[1024],'concat':[2796,1024]}[k]
  self.enc=nn.ModuleList([nn.Sequential(nn.Linear(n,128),nn.GELU(),nn.Dropout(.1)) for n in sizes])
  self.head=nn.Linear(len(sizes)*128,2)
 def forward(self,m,h):
  a=[m.flatten(1),h.mean(1)]
  if self.k=='mol':a=a[:1]
  if self.k=='image':a=a[1:]
  return {'logits':self.head(torch.cat([f(b) for f,b in zip(self.enc,a)],1))}
def build(k):
 if k=='arm':return ARMmiRNet(n_classes=2,survival_head=False).cuda()
 if k in KINDS:return Baseline(k,n_classes=2,survival_head=False).cuda()
 return Flat(k).cuda()
def forward(n,i):return n(X[i:i+1],H[i])['logits'][0]
@torch.no_grad()
def scores(n,I):
 n.eval()
 z=torch.stack([forward(n,i) for i in I]).cpu().numpy()
 assert np.isfinite(z).all()
 return z
rows=[]
def record(k,p,epoch='-'):
 a=y[te];cm=np.bincount(2*a+p,minlength=4).reshape(2,2)
 f=f1_score(a,p,average='macro')
 assert np.isclose(f,(2*np.diag(cm)/(cm.sum(0)+cm.sum(1))).mean())
 rows.append([k,epoch,int(cm[0,0]),int(cm[1,1]),float(accuracy_score(a,p)),float(f)])
 print(*rows[-1],flush=True)
net=build('arm');net.load_state_dict(torch.load(D/'pilot.pt',map_location='cpu',weights_only=True))
z=scores(net,te);ref=np.load(D/'replay.npz');lookup=dict(zip(map(tuple,ref['pairs']),ref['logits']))
np.testing.assert_allclose(z,np.stack([lookup[i,i] for i in te]),rtol=1e-5,atol=1e-5)
record('arm',z.argmax(1))
for k in [*KINDS,'mol','image','concat']:
 torch.manual_seed(17);net=build(k);opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001)
 best=-1;rng=np.random.default_rng(17)
 for epoch in range(8):
  net.train()
  for block in rng.permutation(tr).reshape(2,4):
   opt.zero_grad(set_to_none=True)
   for i in block:
    loss=-forward(net,i).log_softmax(0)[y[i]]/4
    assert torch.isfinite(loss)
    loss.backward()
   torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step()
  score=f1_score(y[va],scores(net,va).argmax(1),average='macro')
  if score>best:
   best=score;chosen=epoch+1;state=deepcopy(net.state_dict())
 net.load_state_dict(state);z=scores(net,te)
 torch.save(state,D/('bench_'+k+'.pt'))
 restored=build(k);restored.load_state_dict(torch.load(D/('bench_'+k+'.pt'),weights_only=True))
 np.testing.assert_allclose(scores(restored,te),z,rtol=1e-5,atol=1e-5)
 record(k,z.argmax(1),chosen)
m=X[:,:,:2].flatten(1).cpu().numpy();h=torch.cat([v.mean(1) for v in H]).cpu().numpy()
for k,x in [('ratio',m[:,::2]),('total',m[:,1::2]),('joint',m),('slide',h),('fusion',np.c_[m,h])]:
 def fit_svm(C):return make_pipeline(StandardScaler(),SVC(C=C,kernel='rbf',class_weight='balanced')).fit(x[tr],y[tr])
 c=max([1,10,100],key=lambda v:f1_score(y[va],fit_svm(v).predict(x[va]),average='macro'))
 p=fit_svm(c).predict(x[te]);assert np.array_equal(p,fit_svm(c).predict(x[te]))
 record('svm_'+k,p,'C='+str(c))
assert len(rows)==15
with open(D/'comparison.csv','w') as out:csv.writer(out).writerows([['model','epoch_or_C','GBM_correct','LGG_correct','accuracy','macro_F1']]+rows)
print('MATCHED_BENCHMARK_VERIFIED',flush=True)
