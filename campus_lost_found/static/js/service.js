(() => {
  "use strict";
  document.querySelectorAll("time[datetime]").forEach(el=>{
    const date = new Date(el.dateTime);
    if(Number.isFinite(+date)) el.textContent = date.toLocaleString("zh-CN",{dateStyle:"medium",timeStyle:"short"});
  });
  document.addEventListener("click", e => {
    const button = e.target.closest("[data-check]");
    if (button && !confirm(button.dataset.check)) e.preventDefault();
  });
  function imageFailure(img) {
    if (!(img instanceof HTMLImageElement)) return;
    const original = img.dataset.original;
    if (original && img.getAttribute("src") !== original) {
      img.removeAttribute("data-original");
      img.src = original;
      return;
    }
    if (img.closest(".photo")) img.remove();
    else if (img.matches(".detail-image, .ai-result-card img")) {
      const label = document.createElement("span");
      label.className = "help-text";
      label.textContent = "图片暂时无法加载";
      (img.closest("[data-zoom]") || img).replaceWith(label);
    }
  }
  document.addEventListener("error", e => imageFailure(e.target), true);
  document.querySelectorAll(".photo img, .detail-image").forEach(img=>{
    if(img.complete && !img.naturalWidth) imageFailure(img);
  });
  const form = document.querySelector("#post-form");
  if (!form) return;
  const check = document.querySelector("#similar-check");
  const submit = form.querySelector("button[type=submit]");
  const keys = ["item_name","category","location","event_date"];
  const snapshot = () => JSON.stringify(Object.fromEntries(keys.map(k=>[k,form.elements[k].value.trim()])));
  let approved="", checking=false;
  form.addEventListener("input",()=>{
    if (approved) submit.textContent="确认发布";
    approved="";
    check.hidden=true;
  });
  form.addEventListener("submit",async e=>{
    const key = snapshot();
    if(approved===key) return;
    e.preventDefault();
    if(checking) return;
    checking=true;
    submit.disabled=true;
    check.hidden=false;
    check.textContent="正在检查相似发布…";
    const controller=new AbortController();
    const timer=setTimeout(()=>controller.abort(),5500);
    let matches=[],failed=false;
    try {
      const req=await fetch(location.pathname.replace("/publish/","/api/similar/"),{
        method:"POST",headers:{"Content-Type":"application/json","X-CSRF-Token":form.elements.csrf_token.value},
        body:key,signal:controller.signal
      });
      if(!req.ok)throw new Error();
      matches=(await req.json()).items;
    }catch{failed=true}
    finally{
      clearTimeout(timer);
      checking=false;
      submit.disabled=false;
      submit.removeAttribute("aria-busy");
    }
    if(snapshot()!==key){check.hidden=true;return}
    approved=key;
    if(!matches.length&&!failed){
      check.hidden=true;
      form.requestSubmit(submit);
      return;
    }
    check.hidden=false;
    check.textContent=failed ? "暂时无法检查重复信息，可重试或继续发布。" :
      "发现相似发布，请先核对是否已发布过。";
    for(const item of matches){
      const link=document.createElement("a");
      link.href=item.url;
      link.target="_blank";
      link.rel="noopener";
      link.textContent=[item.name,item.location,item.day].join(" · ");
      check.append(link);
    }
    const again=document.createElement("button");
    again.type="button";
    again.className="btn btn-small btn-secondary";
    again.textContent="重新检查";
    again.onclick=()=>{approved="";form.requestSubmit(submit)};
    check.append(again);
    submit.textContent="确认继续发布";
    check.scrollIntoView({block:"center"});
  },true);
})();
