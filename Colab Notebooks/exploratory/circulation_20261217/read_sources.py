"""Read the supplementary Europe PMC abstracts used in the review."""
from search import fetch, BASE, OUT, urllib
import json

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    for code in ["30017910","40349323"]:
        q=urllib.parse.urlencode(dict(query="EXT_ID:"+code+" AND SRC:MED",format="json",resultType="core",pageSize=1))
        row=json.loads(fetch(BASE+"search?"+q,OUT/("id"+code+".json")))["resultList"]["result"][0]
        if row["id"]!=code or not row["abstractText"]:raise ValueError(code)
        print(code,row["title"])
if __name__=="__main__":
    main()
