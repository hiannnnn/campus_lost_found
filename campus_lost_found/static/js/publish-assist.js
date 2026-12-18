(() => {
  'use strict';
  const form = document.querySelector('#post-form');
  if (!form || !window.fetch || !window.AbortController) return;
  const el = name => form.querySelector('#draft-' + name);
  const input = name => form.elements.namedItem(name);
  const names = {
    item_name: '物品名称', category: '物品类别', color: '颜色',
    event_date: '日期', location: '地点', description: '特征描述'
  };
  const note = el('note'), usePhoto = el('photo'), file = input('image');
  const output = el('output'), status = el('status'), preview = el('preview');
  const fields = el('fields'), apply = el('apply'), risk = el('risk');
  const card = form.querySelector('.draft');
  const originalTip = card.querySelector('.draft-tip');
  const sensitive = /[\w.+-]+@[\w.-]+\.\w+|(?:^|[^\d])(?!\d{4}-\d\d?-\d\d?(?!\d))(?:\d[ -]?){7,18}|(?:微信号?|电话|联系方式|学号|姓名|QQ|V信|身份证号?)\s*[:：是为]?\s*[\w.-]{2,}/i;
  let pending = null, rows = [], undo = [], photoRisk = false;
  let previousPhoto = file.files[0];

  function privacy() {
    const sensitiveItem = input('category').value === '证件卡类' ||
      /身份证|校园卡|学生证|银行卡|驾驶证|护照/.test(note.value + input('item_name').value);
    const flagged = [note, input('description'), input('location'), input('item_name')]
      .some(field => sensitive.test(field.value));
    risk.hidden = !(sensitiveItem || flagged || photoRisk);
    risk.textContent = risk.hidden ? '' : '隐私提醒 · 请检查原图和文字，遮挡人脸、证件号码及二维码。可保留一项独有特征用于认领核对。';
    originalTip.classList.toggle('caution', !risk.hidden);
    originalTip.textContent = (risk.hidden ? '' : '可能涉及隐私，请先检查。') +
      (file.files.length && usePhoto.checked ?
        '将照片缩略图和这句话发给通义千问，请先遮挡隐私。' : '仅将这句话发给通义千问。') +
      '你可以逐项确认建议。';
  }

  function busy(value) {
    el('fill').disabled = el('polish').disabled = value;
    el('cancel').hidden = !value;
    card.setAttribute('aria-busy', String(value));
  }
  function show(message, warn = false) {
    output.hidden = false;
    status.textContent = message;
    output.classList.toggle('warn', warn);
  }
  function reset() {
    if (pending) pending.abort();
    pending = null;
    busy(false);
    output.hidden = preview.hidden = el('undo').hidden = true;
    fields.replaceChildren();
    rows = [];
    undo = [];
  }
  function invalidate() {
    if (pending || !preview.hidden) {
      reset();
      show('内容已变化，请重新生成建议。');
    }
  }
  function syncPhoto() {
    if (file.files[0] !== previousPhoto) {
      invalidate();
      previousPhoto = file.files[0];
      photoRisk = false;
    }
    usePhoto.parentElement.hidden = !file.files.length;
    privacy();
  }
  // campus.js updates the preview on selection, removal and drag-and-drop.
  new MutationObserver(syncPhoto).observe(form.querySelector('.upload img'), {
    attributes: true, attributeFilter: ['src']
  });
  note.addEventListener('input', invalidate);
  usePhoto.addEventListener('change', () => { invalidate(); privacy(); });
  form.addEventListener('input', privacy);
  input('description').addEventListener('input', () => {
    if (pending?.polish) invalidate();
  });

  async function jpeg(fileToRead) {
    const img = form.querySelector('.upload img');
    if (fileToRead.size > 10 * 1024 * 1024) throw Error('照片不能超过 10 MB。');
    try { await img.decode(); } catch { throw Error('无法读取图片，请重新选图。'); }
    if (file.files[0] !== fileToRead) throw Error('照片已更换，请重新生成。');
    const scale = Math.min(1, 960 / Math.max(img.naturalWidth, img.naturalHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(img.naturalWidth * scale);
    canvas.height = Math.round(img.naturalHeight * scale);
    const ctx = canvas.getContext('2d');
    if (!ctx || Math.min(canvas.width, canvas.height) < 16) throw Error('请换一张清晰的图片。');
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    for (const quality of [.84, .67, .6]) {
      if (quality === .6) {
        canvas.width = Math.round(canvas.width * .7);
        canvas.height = Math.round(canvas.height * .7);
        ctx.fillStyle = '#fff';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      }
      const data = canvas.toDataURL('image/jpeg', quality).split(',')[1];
      if (data && data.length <= 436900) {
        canvas.width = canvas.height = 1;
        return data;
      }
    }
    throw Error('图片过大，请换图或仅使用文字。');
  }

  function refreshSelection() {
    apply.disabled = !rows.some(row => row.box.checked);
  }
  function render(result, before, polish) {
    if (result.privacy_risk) photoRisk = true;
    privacy();
    for (const [key, title] of Object.entries(names)) {
      const value = result.fields?.[key];
      const field = input(key);
      if (typeof value !== 'string' || !value || value === field.value) continue;
      const row = document.createElement('label'), box = document.createElement('input');
      box.type = 'checkbox';
      box.checked = field.value === before[key] && (!field.value || polish);
      box.onchange = refreshSelection;
      const label = document.createElement('strong'), detail = document.createElement('span');
      label.textContent = title;
      detail.textContent = (field.value ? field.value + ' → ' : '') + value;
      row.append(box, label, detail);
      fields.append(row);
      rows.push({field, value, previous: field.value, box});
    }
    const notice = result.privacy_risk ? '可能含隐私信息，请检查原图与文字。' : '';
    show(notice + (rows.length ? '勾选后填入，未选字段保持原样。' : '没有新的可用建议，请检查输入或手动填写。'), !!notice);
    preview.hidden = !rows.length;
    refreshSelection();
    status.focus({preventScroll: true});
    output.scrollIntoView({block:'nearest'});
  }

  async function generate(polish) {
    if (pending) return;
    reset();
    const text = (polish ? input('description') : note).value.trim();
    const photo = !polish && usePhoto.checked ? file.files[0] : null;
    if (!text && !photo) {
      show(polish ? '请先写下想润色的特征描述。' : '请先选一张照片或写一句话。', true);
      (polish ? input('description') : note).focus();
      if (polish) output.scrollIntoView({block:'nearest'});
      return;
    }
    if (sensitive.test(text)) {
      show('请移除姓名、长号码或联系方式后再试。本次没有发送。', true);
      output.scrollIntoView({block:'nearest'});
      return;
    }
    const before = Object.fromEntries(Object.keys(names).map(k => [k, input(k).value]));
    const job = new AbortController();
    job.polish = polish;
    pending = job;
    busy(true);
    show(polish ? '正在润色描述…' : photo ? '正在识别物品…' : '正在整理信息…');
    if (polish) output.scrollIntoView({block:'nearest'});
    const timer = setTimeout(() => job.abort(), 25000);
    try {
      const body = {mode: polish ? 'polish' : 'fill', text};
      if (photo) body.image = await jpeg(photo);
      if (pending !== job) return;
      const response = await fetch(form.dataset.assistant, {
        method:'POST', credentials:'same-origin', signal:job.signal,
        headers:{'Content-Type':'application/json', 'X-CSRF-Token':input('csrf_token').value},
        body: JSON.stringify(body)
      });
      const result = await response.json().catch(() => null);
      if (pending !== job) return;
      if (!response.ok || !result?.fields) {
        const msg = result?.error === 'CSRF validation failed' ? '页面已过期，请刷新后重试。' : result?.error;
        show((msg || 'AI 暂不可用。') + '仍可手动填写。', true);
      } else {
        render(result, before, polish);
      }
    } catch (err) {
      if (pending !== job) return;
      const message = job.signal.aborted ? '等待超时。' :
        err.name === 'Error' ? err.message : '暂时无法连接 AI。';
      show(message + '仍可手动填写。', true);
    } finally {
      clearTimeout(timer);
      if (pending === job) { pending = null; busy(false); }
    }
  }
  el('apply').onclick = () => {
    let skipped = false;
    for (const {field, previous, value, box} of rows) {
      if (!box.checked) continue;
      if (field.value !== previous) { skipped = true; continue; }
      field.value = value;
      undo.push({field, previous, value});
    }
    preview.hidden = true;
    el('undo').hidden = !undo.length;
    privacy();
    show((skipped ? '已保留你刚刚修改的内容。' : '') + '已填入 ' + undo.length + ' 项，请核对后再确认发布。');
  };
  el('undo').onclick = () => {
    for (const {field, previous, value} of undo) if (field.value === value) field.value = previous;
    reset(); privacy(); show('已撤销 AI 填入，保留后续手动修改。');
  };
  el('discard').onclick = reset;
  el('cancel').onclick = () => { reset(); show('已停止等待，表单未改动。'); };
  el('fill').onclick = () => generate(false);
  el('polish').onclick = () => generate(true);
  form.addEventListener('submit', () => { if (pending) reset(); });
  card.hidden = el('polish').hidden = el('polish-hint').hidden = false;
  syncPhoto();
})();
