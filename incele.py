import json,re
from collections import defaultdict

TR_HARF=re.compile('[çğıöşüÇĞİÖŞÜ]')
# nokta/soru/unlem + bosluk + buyuk harf = yeni cumle
CUMLE=re.compile(r'(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ])')

def tr_puan(o):
    return len(TR_HARF.findall(o))

def en_puan(o):
    return len(re.findall(r'\b(the|and|of)\b',o,re.I))

def cumleler(metin):
    # 4 kelimeden kisa parcalari cumle saymiyoruz
    return [c for c in CUMLE.split(metin) if len(c.split())>=4]

istat=defaultdict(lambda:{'n':0,'tr_c':0,'en_c':0,'esit':0,'cift':0,'konu':0,'ornek':None})
for satir in open('kayitlar.jsonl',encoding='utf-8'):
    k=json.loads(satir)
    oz=k['ozetler']
    if len(oz)<2:
        continue
    tr=max(oz,key=tr_puan)
    en=max(oz,key=en_puan)
    if tr==en or tr_puan(tr)<10 or en_puan(en)<3:
        continue
    s=istat[k['dergi']]
    trc=len(cumleler(tr))
    enc=len(cumleler(en))
    s['n']+=1
    s['tr_c']+=trc
    s['en_c']+=enc
    s['esit']+=trc==enc
    s['cift']+=min(trc,enc)
    s['konu']+=len(k['konular'])
    if s['ornek'] is None:
        s['ornek']=(k['basliklar'][:1],k['konular'][:6])

print(f'\n{"dergi":<12}{"n":>5}{"tr_cml":>8}{"en_cml":>8}{"esit%":>7}{"cift":>7}{"konu":>6}')
for d,s in sorted(istat.items(),key=lambda x:-x[1]['n']):
    n=s['n']
    print(f'{d:<12}{n:>5}{s["tr_c"]/n:>8.1f}{s["en_c"]/n:>8.1f}{100*s["esit"]/n:>7.0f}{s["cift"]:>7}{s["konu"]/n:>6.1f}')
print(f'TAHMINI CUMLE CIFTI: {sum(s["cift"] for s in istat.values())}')

print('\n--- ornekler ---')
for d,s in sorted(istat.items()):
    print(f'{d}: {s["ornek"][0]} | {s["ornek"][1]}')
