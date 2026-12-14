"""Read the seven specified Zotero collections. Export bibliographic information only."""
import csv
import json
from pathlib import Path
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
API='http://127.0.0.1:23119/api/users/0/'
KEYS='H8W7FQ2T Y8UXZMNE MFT26LAF HZQLGWJP 5USE6JBL U42X4VAK XRRCXJVT'.split()
# Indexed primary text passages used in the review, not a claim of full appraisal.
LOCATORS={
    'XRBTGKP8':('ANBWKBDK','Методы, табл. 1, результаты'),
    'RT2AHW2Z':('CIVQW9GD','Методы, результаты, рис. 1'),
    'GWPVL5DW':('SHCZJXHA','Методы, рис. 3 и 4'),
    '6EIJQCB2':('XCQEURR9','Методы, результаты, рис. 2'),
    'DTF2FDQQ':('C9TX2BKE','Методы, табл. 2'),
    'C4NFFN5B':('5TAICDI6','Методы, результаты, рис. 3'),
    'WH2L4R2Z':('ZMDMD6XC','Результаты, рис. 5'),
    'W26PLBY3':('ESWVE2V6','Результаты, девятое ребро'),
    'NX2VX9IF':('RWGTWTCK','Резюме, исходный кровоток'),
    'HZ3PBUHK':('WHPG2T2D','Резюме, результаты'),
    '3J2IRBL4':('A7H9SIEE','Резюме, сопоставление с ОФЭКТ'),
    'P3BLN6YE':('UZVX7NTV','Резюме, модель движения'),
    '7BKU8B9U':('78J7TICA','Методы, раздел 2.1, резюме'),
}


def get(route):
    with urlopen(API+route,timeout=30) as reply:
        return json.load(reply)


def main():
    rows=[]
    for key in KEYS:
        meta=get('collections/'+key)
        if key!=KEYS[0]:
            assert meta['data']['parentCollection']==KEYS[0]
        hits=get('collections/'+key+'/items/top?limit=100')
        assert len(hits)==meta['meta']['numItems']
        for hit in hits:
            item=hit['data']
            code=hit['key']
            attach,where=LOCATORS.get(code,('','Библиографическая запись и реферат'))
            if attach:
                assert get('items/'+attach)['data']['parentItem']==code
                assert len(get('items/'+attach+'/fulltext')['content'])>8000
            assert item['abstractNote']
            rows.append(dict(collection=key,key=code,version=hit['version'],
                             first_author=item['creators'][0]['lastName'],year=item['date'],
                             title=item['title'],doi=item.get('DOI',''),url=(
                             'https://doi.org/'+item['DOI'] if item.get('DOI') else item['url']),
                             attachment=attach,reviewed=where))
    assert len(rows)==len({r['key'] for r in rows})==34, 'Re-evaluate changed corpus'
    with (HERE/'sources.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
