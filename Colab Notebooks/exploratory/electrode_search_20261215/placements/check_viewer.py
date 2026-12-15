"""Offline local browser regression for both subjects, slices, patches and camera."""
import os
from pathlib import Path
import tempfile

import numpy as np
from playwright.sync_api import sync_playwright

from sheets import OUT, PEOPLE, read, require


def check(page):
    errors, external = [], []
    page.on("pageerror", lambda e:errors.append(str(e)))
    page.on("request", lambda r:external.append(r.url[:70]) if r.url.startswith("http") else None)
    page.route("https://**/*", lambda route:route.abort())
    page.route("http://**/*", lambda route:route.abort())
    page.goto((OUT / "atlas.html").as_uri())

    def ready():
        page.evaluate("async()=>{await window.ready;await Promise.all([$('slice').decode(),$('patch').decode()])}")
        require(not errors, str(errors))

    def camera():
        return page.evaluate("()=>{const s=$('viewer').layout.scene;return [s.camera,s.aspectratio]}")

    def change(id_, value):
        if page.locator("#"+id_).input_value() == value:
            return
        page.select_option("#"+id_, value)
        ready()

    ready()
    page.wait_for_selector("#viewer canvas")
    page.wait_for_timeout(650)
    page.screenshot(path=OUT/"test_front.png", full_page=True)
    original = camera()
    box = page.locator("#viewer").bounding_box()
    x, y = box["x"]+box["width"]*.42, box["y"]+box["height"]*.55
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x+72, y+45, steps=8)
    page.mouse.up()
    page.wait_for_timeout(440)
    rotated = camera()
    page.mouse.wheel(0,-95)
    page.wait_for_timeout(640)
    zoomed = camera()
    require(original[0] != rotated[0] and rotated[1] != zoomed[1], "rotation or zoom failed")
    page.evaluate("Plotly.relayout($('viewer'), {'scene.camera.center':{x:.05,y:-.04,z:.03}}).then(()=>1)")
    moved = camera()
    require(moved[0]["center"] != zoomed[0]["center"], "pan failed")
    n = 0
    for who in PEOPLE:
        print("Checking", who, flush=True)
        change("who",who)
        require(camera() == moved, "camera moved across participants")
        for a in page.locator("#links a").all():
            require((OUT/a.get_attribute("href")).is_file(), "missing plate")
        meta = read(OUT/(who+"_contacts.json"))
        for code, contacts in meta["leads"].items():
            if code[0] == "T":
                change("mode", "T")
                change("chest", code)
            elif code[0] in "LR":
                change("mode", "S")
                change("side", code[0])
                change("length", code[1:])
            else:
                change("mode","A")
            require(camera() == moved, "camera reset on lead change")
            xyz = page.evaluate("()=>{const t=$('viewer').data[5];return t.x.map((x,j)=>[x,t.y[j],t.z[j]])}")
            np.testing.assert_array_equal(xyz, [q["raw"] for q in contacts])
            require(page.locator("#data tr").count() == 4, "incomplete table")
            for i,q in enumerate(contacts):
                page.locator("#poles button").nth(i).click()
                ready()
                require(page.evaluate("""([who,key,i])=>{
                    const q=data[who].leads[key][i];
                    return $('slice').src===q.slice&&$('patch').src===q.patch
                     &&$('data').rows[i].classList.contains('active')&&$('current').textContent.startsWith(q.role)
                }""", [who,code,i]), "slice, patch or role mismatch")
                n += 1
        for mode, count in [("TS",8),("TA",8),("SA",8),("RL",8),("TSA",12)]:
            change("mode",mode)
            require(page.evaluate("$('viewer').data[5].x.length") == count, "lead count")
        for action in ("model","centre","skin","raw"):
            change("markers",action)
            require(camera() == moved, "camera reset at transfer")
        page.uncheck("#arms")
        ready()
        page.check("#bones")
        ready()
        require(camera() == moved, "camera reset on visibility change")
        page.check("#arms")
        page.uncheck("#bones")
        ready()
    page.click("#back")
    ready()
    require(camera()[0]["eye"]["y"]>0, "back camera")
    page.click("#top")
    ready()
    require(camera()[0]["eye"]["z"]>1, "upper camera")
    page.click("#front")
    ready()
    require(camera()==original, "reset failed")
    change("mode","SA")
    change("side","R")
    change("length","200")
    change("focus","A")
    page.screenshot(path=OUT/"test_arms.png",full_page=True)
    require(not errors and not external, str((errors,external)))
    print("PASS",n,"centres, CT levels, footprints, 3D views, rotation, zoom, pan, reset, offline")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        os.environ.update(TEMP=work,TMP=work,TMPDIR=work)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="msedge",headless=True,
                args=["--enable-unsafe-swiftshader","--disable-background-networking"])
            try:
                check(browser.new_page(viewport={"width":1450,"height":975}))
            finally:
                browser.close()
