import json,re

TR_HARF=re.compile('[çğıöşüÇĞİÖŞÜ]')
SECILEN={'tiha','jnse','guvenlikstrtj','gbd','gcd','jsis','icad','traddergi','stramarine'}
# alt alan etiketi: modelleri alan bazinda karsilastirmak icin
HAVACILIK={'adenj','hfaa','ijaa','jar','jasam','jass','jav','saarj','sjsmse','suhad','ram','tiha'}
TARIH={'htde'}

def tr_mi(o):
    return len(TR_HARF.findall(o))>=10

def en_mi(o):
    return len(re.findall(r'\b(the|and|of)\b',o,re.I))>=3

def alan(dergi):
    if dergi in HAVACILIK:
        return 'havacilik'
    if dergi in TARIH:
        return 'askeri_tarih'
    return 'savunma_guvenlik'

gorulen=set()
sayac={}
with open('derlem.jsonl','w',encoding='utf-8') as cikis:
    for dosya in ['kayitlar.jsonl','ek_kayitlar.jsonl']:
        for satir in open(dosya,encoding='utf-8'):
            k=json.loads(satir)
            if dosya=='ek_kayitlar.jsonl' and k['dergi'] not in SECILEN:
                continue
            if k['oai_id'] in gorulen:
                continue
            oz=k['ozetler']
            # sadece TR+EN ozeti olanlar derleme girer
            if not (any(tr_mi(o) for o in oz) and any(en_mi(o) for o in oz)):
                continue
            gorulen.add(k['oai_id'])
            k['alan']=alan(k['dergi'])
            cikis.write(json.dumps(k,ensure_ascii=False)+'\n')
            sayac[k['alan']]=sayac.get(k['alan'],0)+1

for a,n in sorted(sayac.items(),key=lambda x:-x[1]):
    print(f'{a:<18}{n:>6}')
print(f'TOPLAM MAKALE: {sum(sayac.values())}')
