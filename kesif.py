import re,json,time,requests
import xml.etree.ElementTree as ET

URL='https://dergipark.org.tr/api/public/oai/'
NS={'o':'http://www.openarchives.org/OAI/2.0/','dc':'http://purl.org/dc/elements/1.1/'}
BEKLE=2.5
# desen kacirirsa diye bildigimiz dergiler elle ekli
BILINEN=['jass','adenj','jav','jasam','ijaa','saga']
DESEN=re.compile(r'havac|uzay|aviation|aerospace|aeronaut|savunma|defen[cs]e|\bharp\b',re.I)
TR_HARF=re.compile('[çğıöşüÇĞİÖŞÜ]')

def iste(params):
    # baglanti koparsa ya da 429/5xx gelirse bekleyip tekrar dene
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
    # resumptionToken varsa devam sayfasi var
    tok=kok.find('.//o:resumptionToken',NS)
    if tok is None or not (tok.text or '').strip():
        return None
    return tok.text.strip()

def setleri_bul():
    # tum dergi listesini sayfa sayfa gez, isme gore filtrele
    bulunan={}
    params={'verb':'ListSets'}
    while True:
        kok=iste(params)
        for s in kok.iter('{%s}set'%NS['o']):
            spec=s.findtext('o:setSpec',default='',namespaces=NS)
            ad=s.findtext('o:setName',default='',namespaces=NS)
            if DESEN.search(ad):
                bulunan[spec]=ad
        tok=sonraki(kok)
        if tok is None:
            return bulunan
        params={'verb':'ListSets','resumptionToken':tok}
        time.sleep(BEKLE)

def metinler(rec,etiket):
    return [e.text.strip() for e in rec.findall('.//dc:%s'%etiket,NS) if (e.text or '').strip()]

def tr_mi(o):
    # Turkce ozette onlarca Turkce harf olur, Ingilizcede sadece isimlerden birkac tane
    return len(TR_HARF.findall(o))>=10

def en_mi(o):
    return len(re.findall(r'\b(the|and|of)\b',o,re.I))>=3

def topla(spec,dosya):
    params={'verb':'ListRecords','metadataPrefix':'oai_dc','set':spec}
    sayac={'toplam':0,'iki_ozet':0,'tr_en':0}
    while True:
        kok=iste(params)
        hata=kok.find('.//o:error',NS)
        if hata is not None:
            print(f'  {spec}: {hata.get("code")}')
            return sayac
        for rec in kok.iter('{%s}record'%NS['o']):
            bas=rec.find('o:header',NS)
            if bas.get('status')=='deleted':
                continue
            ozetler=metinler(rec,'description')
            sayac['toplam']+=1
            if len(ozetler)>=2:
                sayac['iki_ozet']+=1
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

print('dergi listesi taraniyor...')
bulunan=setleri_bul()
for spec in BILINEN:
    bulunan.setdefault(spec,'(elle eklendi)')
print(f'{len(bulunan)} dergi:')
for spec,ad in sorted(bulunan.items()):
    print(f'  {spec} | {ad}')

sonuc={}
with open('kayitlar.jsonl','w',encoding='utf-8') as dosya:
    for spec in sorted(bulunan):
        print(f'toplaniyor: {spec}')
        sonuc[spec]=topla(spec,dosya)
        time.sleep(BEKLE)

print('\n===== OZET =====')
print(f'{"dergi":<15}{"toplam":>8}{"iki_ozet":>10}{"tr_en":>8}')
for spec,s in sorted(sonuc.items(),key=lambda x:-x[1]['tr_en']):
    print(f'{spec:<15}{s["toplam"]:>8}{s["iki_ozet"]:>10}{s["tr_en"]:>8}')
print(f'GENEL TR+EN: {sum(s["tr_en"] for s in sonuc.values())}')
