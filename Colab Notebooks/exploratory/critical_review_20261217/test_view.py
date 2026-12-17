"""Local, offline browser checks of all combinations. Run after view.py."""
from playwright.sync_api import sync_playwright
from source import HERE, check


def run():
    path=HERE/"private"
    with sync_playwright() as p:
        browser=p.chromium.launch(channel="msedge",headless=True)
        page=browser.new_page(viewport={"width":1200,"height":915},offline=True)
        errors=[]
        page.on("pageerror",lambda e: errors.append(str(e)))
        page.goto((path/"review.html").as_uri())
        check(page.locator(".graph").count()==2,"first two transitions")
        for size in (1200,390):
            page.set_viewport_size(dict(width=size,height=915))
            for btn,name in (("first","forward"),("third","probe"),("second","inverse")):
                page.click("#"+btn)
                check(page.locator("#"+name).is_visible(),name)
                check(page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"),"overflow")
                page.screenshot(path=str(path/f"{name}_{size}.png"),full_page=True)
        visited=page.evaluate("""() => {
            let count=0;
            const fire=(id,val)=>{const a=document.getElementById(id);a.value=val;a.dispatchEvent(new Event('change'))};
            const list=id=>[...document.getElementById(id).options].map(o=>o.value);
            for (const k of list('setup')){
                fire('setup',k);
                for(const keep of list('keep')){
                    fire('keep',keep);
                    for(const stage of list('stage')){
                        fire('stage',stage);
                        for (const tau of list('tau')){
                            fire('tau',tau);
                            const r=document.getElementById('rows');
                            if(r.querySelectorAll('.dot').length!==10 || /NaN|undefined|Infinity/.test(r.innerHTML))
                                throw new Error('incomplete interval view');
                            count++;
                        }
                    }
                }
            }
            return count;
        }""")
        check(visited==990 and not errors,(visited,errors[:2]))
        print("verified",visited,"views")
        browser.close()


if __name__=="__main__":
    run()
