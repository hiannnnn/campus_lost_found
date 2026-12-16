const $ = s => document.querySelector(s);
const all = s => document.querySelectorAll(s);
const dialog = $('#posting');
all('[data-post]').forEach(b=>b.onclick=()=>dialog.showModal());
$('[data-close]').onclick=()=>dialog.close();
document.querySelectorAll('dialog').forEach(d=>d.addEventListener('click',e=>{
  if(e.target===d && !d.matches(':hover')) d.close();
}));
all('[data-dismiss]').forEach(b=>b.onclick=()=>b.parentElement.remove());
const target=$('[data-target]');
if(target){
  const sync=()=>{
    target.form.action=target.value;
    all('[data-term]').forEach(a=>a.href=target.value+'?keyword='+encodeURIComponent(a.dataset.term));
  };
  target.onchange=sync;window.addEventListener('pageshow',sync);
}
all('.toggle input[name=real]').forEach(t=>t.onchange=()=>t.form.requestSubmit());
// Preserve the user's data filter across search, details and matching.
if(new URLSearchParams(location.search).get('real')==='1'){
  if(target){
    const real=document.createElement('input');
    real.type='hidden';real.name='real';real.value='1';target.form.append(real);
  }
  document.addEventListener('click',e=>{
    const a=e.target.closest('a[href]');
    if(!a || a.closest('.filter-foot'))return;
    const u=new URL(a.href);
    if(u.origin===location.origin && /^\/(?:list\/|detail\/|match$|$)/.test(u.pathname)){
      u.searchParams.set('real','1');a.href=u.href;
    }
  },true);
}
function setView(mode){
  document.querySelectorAll('.cards').forEach(c=>c.classList.toggle('rows',mode==='list'));
  all('[data-layout]').forEach(b=>b.setAttribute('aria-pressed',String(mode===b.dataset.layout)));
}
setView('grid');
try{if(localStorage.getItem('sw-layout')==='list')setView('list')}catch{}
all('[data-layout]').forEach(b=>b.onclick=()=>{
  setView(b.dataset.layout);
  try{localStorage.setItem('sw-layout',b.dataset.layout)}catch{}
});
all('.photo img').forEach(img=>{
  img.onerror=()=>img.remove();
  if(img.complete && !img.naturalWidth)img.remove();
});
const back=$('.backtop');
window.addEventListener('scroll',()=>back.hidden=scrollY<580,{passive:true});
back.onclick=()=>window.scrollTo({top:0,behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});
const file=$('.upload input');
if(file){
  const preview=$('.upload img'),remove=$('.remove');
  let last;
  const update=()=>{
    if(last)URL.revokeObjectURL(last);
    const f=file.files[0];
    preview.hidden=remove.hidden=!f;
    preview.removeAttribute('src');
    if(f){last=URL.createObjectURL(f);preview.src=last}
  };
  file.onchange=update;
  remove.onclick=()=>{file.value='';update()};
  const zone=$('.upload');
  zone.ondragover=e=>{e.preventDefault();zone.classList.add('drag')};
  zone.ondragleave=()=>zone.classList.remove('drag');
  zone.ondrop=e=>{
    e.preventDefault();zone.classList.remove('drag');
    if(e.dataTransfer.files.length===1 && /\.(png|jpe?g|gif|webp)$/i.test(e.dataTransfer.files[0].name)){
      file.files=e.dataTransfer.files;update();
    }else alert('请选择一张 JPG、PNG、GIF 或 WebP 图片');
  };
}
const dates=$('[name=start]');
if(dates){
 const end=$('[name=end]');
 const validate=()=>end.setCustomValidity(dates.value && end.value && end.value<dates.value?'结束日期不能早于起始日期':'');
 dates.onchange=end.onchange=validate;validate();
}
const zoom=$('[data-zoom]');
if(zoom){
 zoom.onclick=()=>$('#viewer').showModal();
 $('#viewer').onclick=()=>$('#viewer').close();
}
all('form[method=post]').forEach(form=>form.addEventListener('submit',e=>{
  if(e.defaultPrevented)return;
  const button=e.submitter;
  if(!button||button.name)return;
  button.disabled=true;button.setAttribute('aria-busy','true');
}));
window.addEventListener('pageshow',()=>all('button[aria-busy]').forEach(b=>{b.disabled=false;b.removeAttribute('aria-busy')}));
