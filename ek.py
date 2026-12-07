import re,json,time,requests
import xml.etree.ElementTree as ET

URL='https://dergipark.org.tr/api/public/oai/'
NS={'o':'http://www.openarchives.org/OAI/2.0/','dc':'http://purl.org/dc/elements/1.1/'}
BEKLE=2.5
DESEN=re.compile(r'güvenlik|security|asker|military|strateji|strategic|jandarma|istihbarat|intelligence|terör|terror|siber|cyber|naval|pilot|uçak|aircraft|drone|insansız|unmanned|füze|missile|radar|roket|rocket|uydu|satellite',re.I)
# alakasiz "guvenlik" dergilerini ele
HARIC=re.compile(r'gıda|food|iş sağlığı|occupational|sosyal güvenlik|social security|hasta|patient|ilaç|tarım|işletme|business|pazarlama|marketing',re.I)
TR_HARF=re.compile('[çğıöşüÇĞİÖŞÜ]')

def kucuk(ad):
    # GÜVENLİK gibi buyuk harfli Turkce isimleri dogru kucult
    return ad.replace('İ','i').replace('I','ı').lower()

def uyar(desen,ad):
    return desen.search(ad) or desen.search(kucuk(ad))

def iste(params):
    for deneme in range(5):
        try:
            r=requests.get(URL,params=params,timeout=60)
            if r.status_code==200:
                return ET.fromstring(r.content)
        except requests.RequestException:
            pass
        time.sleep(5*(deneme+1))
    raise RuntimeError('istek 5 kez basarisiz oldu')

def sonraki(kok):
    tok=kok.find('.//o:resumptionToken',NS)
    if tok is None or not (tok.text or '').strip():
        return None
    return tok.text.strip()

def setleri_bul(eski):
    bulunan={}
    params={'verb':'ListSets'}
    while True:
        kok=iste(params)
        for s in kok.iter('{%s}set'%NS['o']):
            spec=s.findtext('o:setSpec',default='',namespaces=NS)
            ad=s.findtext('o:setName',default='',namespaces=NS)
            if spec not in eski and uyar(DESEN,ad) and not uyar(HARIC,ad):
                bulunan[spec]=ad
        tok=sonraki(kok)
        if tok is None:
            return bulunan
        params={'verb':'ListSets','resumptionToken':tok}
        time.sleep(BEKLE)

def metinler(rec,etiket):
    return [e.text.strip() for e in rec.findall('.//dc:%s'%etiket,NS) if (e.text or '').strip()]

def tr_mi(o):
    return len(TR_HARF.findall(o))>=10

def en_mi(o):
    return len(re.findall(r'\b(the|and|of)\b',o,re.I))>=3

def topla(spec,dosya):
    params={'verb':'ListRecords','metadataPrefix':'oai_dc','set':spec}
    sayac={'toplam':0,'tr_en':0}
    while True:
        kok=iste(params)
        if kok.find('.//o:error',NS) is not None:
            return sayac
        for rec in kok.iter('{%s}record'%NS['o']):
            bas=rec.find('o:header',NS)
            if bas.get('status')=='deleted':
                continue
            ozetler=metinler(rec,'description')
            sayac['toplam']+=1
            if any(tr_mi(o) for o in ozetler) and any(en_mi(o) for o in ozetler):
                sayac['tr_en']+=1
            kayit={
                'dergi':spec,
                'oai_id':bas.findtext('o:identifier',default='',namespaces=NS),
                'basliklar':metinler(rec,'title'),
                'ozetler':ozetler,
                'konular':metinler(rec,'subject'),
                'dil':metinler(rec,'language'),
                'tarih':metinler(rec,'date'),
                'link':metinler(rec,'identifier'),
            }
            dosya.write(json.dumps(kayit,ensure_ascii=False)+'\n')
        tok=sonraki(kok)
        if tok is None:
            return sayac
        params={'verb':'ListRecords','resumptionToken':tok}
        time.sleep(BEKLE)

# ilk turda topladigimiz dergileri tekrar cekme
eski={json.loads(s)['dergi'] for s in open('kayitlar.jsonl',encoding='utf-8')}
print('dergi listesi taraniyor...')
bulunan=setleri_bul(eski)
print(f'{len(bulunan)} yeni aday dergi')

sonuc={}
with open('ek_kayitlar.jsonl','w',encoding='utf-8') as dosya:
    for spec,ad in sorted(bulunan.items()):
        print(f'toplaniyor: {spec} | {ad}')
        sonuc[spec]=topla(spec,dosya)
        time.sleep(BEKLE)

print('\n===== EK OZET (tr_en>0) =====')
print(f'{"dergi":<14}{"toplam":>7}{"tr_en":>7}  ad')
for spec,s in sorted(sonuc.items(),key=lambda x:-x[1]['tr_en']):
    if s['tr_en']>0:
        print(f'{spec:<14}{s["toplam"]:>7}{s["tr_en"]:>7}  {bulunan[spec][:55]}')
print(f'YENI TR+EN: {sum(s["tr_en"] for s in sonuc.values())} (eski: 784)')
