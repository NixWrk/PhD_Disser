"""Проверка автономного атласа в Edge. Все файлы проверки остаются закрытыми."""
from source3 import OUT, require, read, close, np
from playwright.sync_api import sync_playwright
import os


def check(page):
    errors, requests = [], []
    page.on("pageerror", lambda e:errors.append(str(e)))
    page.on("request", lambda r:requests.append(r.url[:70]) if r.url.startswith("http") else None)
    page.route("https://**/*", lambda route:route.abort())
    page.route("http://**/*", lambda route:route.abort())
    page.goto((OUT/"index.html").as_uri())
    page.wait_for_selector("#plot canvas")
    page.wait_for_function("document.getElementById('plot').data[4].x.length===8")
    page.screenshot(path=OUT/"audit.png")

    def camera():
        return page.evaluate("()=>{const v=document.getElementById('plot').layout.scene; return [v.camera,v.aspectratio]}")

    first = camera()
    box = page.locator("#plot").bounding_box()
    x,y = box["x"]+box["width"]*.45, box["y"]+box["height"]*.55
    page.mouse.move(x,y)
    page.mouse.down()
    page.mouse.move(x+72,y+42,steps=6)
    page.mouse.up()
    page.wait_for_timeout(650)
    rotated = camera()
    page.mouse.wheel(0,-120)
    page.wait_for_timeout(700)
    zoomed = camera()
    require(first[0]!=rotated[0] and zoomed!=rotated,"Поворот или масштаб")
    page.evaluate("Plotly.relayout('plot',{'scene.camera.center':{x:.08,y:-.09,z:.05}}).then(()=>1)")
    moved = camera()
    require(moved[0]["center"]!=zoomed[0]["center"],"Смещение")
    meta = read(OUT/"pads.json")
    total = 0
    for code,g in meta["groups"].items():
        page.locator("#btn_"+code).click()
        ids = sum(g["groups"].values(),[])
        total += len(ids)
        require(page.locator("#coords tr").count()==len(ids),"Число меток")
        for el,subdir in (("sheet","view"),("cuts","details")):
            name = page.locator("#"+el).evaluate("async i=>{await i.decode();return i.src}")
            require(name.endswith(f"/{subdir}/{code}.png"),"Ссылка на КТ")
        shown = page.evaluate("()=>{const t=document.getElementById('plot').data[4];return t.x.map((x,k)=>[x,t.y[k],t.z[k]])}")
        close(shown,[meta["pads"][k]["raw"] for k in ids])
        require(camera()==moved,"Переключение изменило камеру")
    for mode in ("model","centre"):
        page.select_option("#layer",mode)
        page.locator("#sheet").evaluate("async i=>await i.decode()")
        shown = page.evaluate("()=>{const t=document.getElementById('plot').data[4];return t.x.map((x,k)=>[x,t.y[k],t.z[k]])}")
        close(shown,[meta["pads"][k][mode] for k in ids])
        require(camera()==moved,"Смена меток изменила камеру")
    page.click("#near")
    page.click("#reset")
    page.wait_for_timeout(500)
    require(camera()==first,"Начальный вид")
    require(total==114 and not requests and not errors, str((total,requests,errors)))
    print("26 вариантов, 114 меток, срезы, поворот, масштаб, смещение и возврат. Сетевых запросов нет.")


if __name__=="__main__":
    tmp=OUT/"browser"
    tmp.mkdir(exist_ok=True)
    for k in ("TMP","TEMP","TMPDIR"):
        os.environ[k]=str(tmp)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True,
                args=["--enable-unsafe-swiftshader","--disable-background-networking","--disable-crash-reporter"])
        try:
            check(browser.new_page(viewport={"width":1500,"height":975}))
        finally:
            browser.close()
