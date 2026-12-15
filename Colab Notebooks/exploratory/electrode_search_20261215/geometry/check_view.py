"""Check the generated local CT viewer without accessing any network services."""
from playwright.sync_api import sync_playwright
from landmarks import PRIVATE, read, require


def check(page):
    errors, requests = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: requests.append(r.url[:70]) if r.url.startswith("http") else None)
    page.route("https://**/*", lambda route: route.abort())
    page.route("http://**/*", lambda route: route.abort())
    page.goto((PRIVATE / "TEPC.html").as_uri())

    def camera():
        return page.evaluate("() => {let s = $('viewer').layout.scene; return [s.camera,s.aspectratio]}")

    def ready(ident):
        page.locator("#" + ident).evaluate("(img) => img.decode()")

    for j in range(6):
        page.locator("#leads button").nth(j).click()
        for i in range(2):
            ready(f"img{i}")
            require(page.evaluate("i => $('img'+i).src === data[i].leads[lead].front", i),
                    "wrong frontal projection")
    page.locator("#leads button").first.click()
    page.click("#nik")
    page.wait_for_selector("#viewer canvas")
    page.wait_for_timeout(750)
    page.screenshot(path=PRIVATE / "check_nik.png")
    original = camera()
    box = page.locator("#viewer").bounding_box()
    x = box["x"] + box["width"] * .45
    y = box["y"] + box["height"] * .57
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 95, y + 54, steps=10)
    page.mouse.up()
    page.wait_for_timeout(440)
    rotated = camera()
    page.mouse.wheel(0, -100)
    page.wait_for_timeout(700)
    changed = camera()
    require(original[0] != rotated[0] and rotated[1] != changed[1], "rotation or zoom did not work")
    page.evaluate("Plotly.relayout($('viewer'), {'scene.camera.center':{x:.05,y:-.04,z:.03}}).then(()=>1)")
    moved = camera()
    require(moved[0]["center"] != changed[0]["center"], "pan did not work")
    n = 0
    for i, subject in enumerate(["nik", "georg"]):
        audit = read(PRIVATE / (subject + ".local.json"))
        page.click("#" + subject)
        page.wait_for_timeout(300)
        for j in range(6):
            page.locator("#leads button").nth(j).click()
            require(page.locator("#coords tr").count() == 4, "incomplete table")
            require(camera() == moved, "camera moved when switching leads")
            shown = page.evaluate("""() => {
                const t = $('viewer').data[6];
                return t.x.map((x,k)=>[x,t.y[k],t.z[k]]);
            }""")
            centres = audit["source_lps_mm"][j * 4:j * 4 + 4]
            require(all(abs(a - b) <= .000051 for k in range(4)
                        for a, b in zip(shown[k], centres[k])), "3-D centre changed")
            for k in range(4):
                page.locator("#roles button").nth(k).click()
                ready("cut")
                require(page.evaluate("""([i,j,k]) => $('cut').src===data[i].leads[j].slices[k]
                    && $('coords').rows[k].classList.contains('focus')""", [i, j, k]), "wrong slice")
                n += 1
        page.uncheck("#arms")
        page.check("#nearest")
        page.wait_for_timeout(180)
        require(camera() == moved, "camera moved on visibility change")
        page.check("#arms")
    page.locator("#leads button").nth(3).click()
    page.click("#reset")
    page.wait_for_timeout(500)
    page.screenshot(path=PRIVATE / "check_georg.png")
    require(camera() == original, "reset failed")
    require(not errors and not requests, f"page errors {errors}, remote requests {requests}")
    print(f"PASS: 12 frontal projections, {n} centres and slices, rotation/zoom/pan, reset, offline")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True,
                                     args=["--enable-unsafe-swiftshader", "--disable-background-networking"])
        try:
            check(browser.new_page(viewport={"width":1360, "height":910}))
        finally:
            browser.close()
