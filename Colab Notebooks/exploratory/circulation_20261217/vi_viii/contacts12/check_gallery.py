"""Локальная проверка взаимодействия с листами без подключения к сети."""
import os
import tempfile

from sources12 import OUT, PEOPLE, require
from playwright.sync_api import sync_playwright


def exercise(page, who):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.route("http://**/*",lambda route:route.abort())
    page.route("https://**/*",lambda route:route.abort())
    page.goto((OUT/(who+".html")).as_uri(),wait_until="load",timeout=90000)
    require(not errors,str(errors))
    page.wait_for_selector("#viewer canvas",timeout=30000)
    def ready():
        page.evaluate("async()=>{await window.ready;await el('slice').decode();await el('patch').decode()}")
        require(not errors,str(errors))
    def camera():
        return page.evaluate("()=>[scene.layout.scene.camera,scene.layout.scene.aspectratio]")
    ready()
    page.click("#side")
    ready()
    require(camera()[0]["eye"]["x"]<0,"Ракурс справа")
    page.evaluate("""async()=>{let c=cam();c.eye={x:.8,y:-1.6,z:.4};c.center={x:.08,y:.03,z:-.05};
        await Plotly.relayout(scene,{"scene.camera":c,"scene.aspectratio":{x:2.4,y:1.2,z:1.3}})}""")
    ref = camera()
    for key in ("centre","model","skin","raw"):
        page.select_option("#layer",key)
        ready()
        require(camera()==ref,"Сброс камеры при смене слоя")
    codes=page.evaluate("()=>Object.keys(data)")
    require(len(codes)==(28 if who=="U1" else 27),"Число вариантов")
    count=0
    for code in codes:
        page.evaluate("key=>{el('lead').value=key;choose()}",code)
        ready()
        require(camera()==ref,"Сброс камеры при смене схемы")
        count += page.evaluate("""async()=>{let n=item().contacts.length;
            for(let i=0;i<n;i++){el('contact').value=i;detail();
            await Promise.all([el('slice').decode(),el('patch').decode()])}
            return n}""")
    require(count==(122 if who=="U1" else 118),"Число меток")
    page.select_option("#lead","A14")
    page.wait_for_function("()=>el('contact').options.length===10")
    ready()
    require(camera()==ref,"Сброс камеры при выборе из списка")
    page.click("#front")
    ready()
    require(camera()[0]["eye"]["y"]<0,"Вид спереди")
    print(who, len(codes), "вариантов,",count,"срезов и карточек",flush=True)


if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        os.environ.update(TEMP=work,TMP=work,TMPDIR=work)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="msedge",headless=True,
                args=["--enable-unsafe-swiftshader","--disable-background-networking"])
            try:
                for who in PEOPLE:
                    page=browser.new_page(viewport={"width":1450,"height":975},offline=True)
                    exercise(page,who)
                    page.close()
            finally:
                browser.close()
