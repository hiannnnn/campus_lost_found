"""Post management, claims and match feedback. All writes use the app's CSRF guard."""
from collections import Counter
from datetime import datetime, date, timezone
from difflib import SequenceMatcher
import secrets
from flask import abort, flash, g, jsonify, redirect, render_template, request, url_for
from itsdangerous import URLSafeTimedSerializer, BadSignature

KINDS = ('lost', 'found')


def masked(value):
    text = str(value or '').strip()
    if not text:
        return '未填写'
    return ('••••' + text[-3:]) if len(text) >= 7 else '••••'


def active(row):
    return bool(row and row.get('status') not in ('已找回', '已认领'))


def thumb(url):
    if url and '/items/sw2_' in url and url.endswith('.jpg'):
        return url[:-4] + '_sm.jpg'
    return url or ''


def register(api):
    app = api.app
    app.jinja_env.globals.update(thumb=thumb, active=active)
    signer = URLSafeTimedSerializer(app.secret_key, salt='match-event-v1')

    def owner(kind, item):
        return bool(item and api.owns_item(kind, item['id'], item.get('manage_code')))

    def fetch(kind, item_id, private=False):
        if kind not in KINDS:
            abort(404)
        item = api.get_item_by_id(api.get_table_name(kind), item_id)
        if not item:
            abort(404)
        if private and not owner(kind, item):
            abort(403)
        return item

    def back(message, success=False):
        flash(message, 'success' if success else 'warning')
        return redirect(url_for('manage_lookup'), code=303)

    def limited(key, maximum=20):
        if not api.rate_limit('service:'+key+':'+api.get_client_ip(), maximum, 60):
            abort(429)

    def owned():
        if not hasattr(g, 'verified_posts'):
            g.verified_posts = api.get_owned_items()
        return g.verified_posts

    def service_context(posts):
        pairs = {(entry['kind'],int(entry['item']['id'])):entry['item'] for entry in posts}
        claims = {}
        unavailable = False
        for kind in KINDS:
            ids = [str(i) for k,i in pairs if k == kind]
            if not ids:
                continue
            rows = api.sb_select_safe('claim_requests', {
                kind+'_id':'in.('+','.join(ids)+')','order':'id.desc','limit':'80'})
            if rows is None:
                unavailable = True
            for row in rows or []:
                claims[row['id']] = row
        # Read only the contact fields needed after approval. Never send a hidden raw contact.
        contacts = {}
        for kind in KINDS:
            ids = {str(c[kind+'_id']) for c in claims.values() if c['state']=='approved'}
            if ids:
                records = api.sb_select_safe(api.get_table_name(kind), {
                    'id':'in.('+','.join(sorted(ids))+')','select':'id,contact,status'})
                if records is None:
                    unavailable = True
                for row in records or []:
                    if active(row):
                        contacts[(kind, int(row['id']))] = row.get('contact')
        for c in claims.values():
            lost, found = ('lost',int(c['lost_id'])), ('found',int(c['found_id']))
            c['reviewer'] = found in pairs
            other = lost if c['reviewer'] else found
            if c['state']=='approved' and lost in contacts and found in contacts:
                c['shared_contact'] = contacts[other]
        return dict(claims=sorted(claims.values(),key=lambda x:x['id'],reverse=True),
                    claim_unavailable=unavailable)

    api.service_context = service_context
    api.verified_posts = owned

    def event_data(kind, query, chosen):
        data = {'q':query['id'], 'k':kind, 'e':secrets.token_hex(16),
                's':not api.is_visible_item(query, True),
                'ids':[str(x['candidate']['id']) for x in chosen]}
        return {'event_token':signer.dumps(data), 'can_feedback':owner(kind,query)}
    api.event_data = event_data

    @app.post('/api/match-event')
    def record_event():
        limited('event', 60)
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get('token'),str) or len(payload['token'])>3000:
            return jsonify(error='请求格式错误'),400
        try:
            data = signer.loads(payload['token'],max_age=3600)
        except BadSignature:
            return jsonify(error='页面已过期，请刷新后重新匹配'),403
        if not data['ids']:
            return jsonify(error='暂无候选'),400
        if 'matched' not in payload:
            ok = api.sb_insert_ignore('match_events',{'event_key':data['e'],'simulated':data['s']},timeout=5)
        else:
            kind, item_id = data['k'], data['q']
            other_id = str(payload.get('candidate_id'))
            if other_id not in data['ids'] or not isinstance(payload['matched'],bool):
                return jsonify(error='请重新选择匹配结果'),400
            other = 'found' if kind=='lost' else 'lost'
            if not active(fetch(kind,item_id,True)) or not active(fetch(other,int(other_id))):
                return jsonify(error='记录已关闭，请刷新'),409
            row = {kind+'_id':int(item_id),other+'_id':int(other_id),'by_kind':kind,
                   'matched':payload['matched'],'updated_at':datetime.now(timezone.utc).isoformat()}
            ok = api.sb_upsert('match_feedback',[row],on_conflict='lost_id,found_id,by_kind',timeout=6)
        if not ok:
            return jsonify(error='暂时无法记录，请稍后重试'),503
        return jsonify(ok=True)

    @app.post('/api/similar/<kind>')
    def similar_items(kind):
        limited('similar',30)
        data = request.get_json(silent=True)
        if kind not in KINDS or not isinstance(data,dict):
            abort(400)
        name,location,category,day = [str(data.get(k,'')).strip()[:120] for k in ('item_name','location','category','event_date')]
        if not name or category not in api.CATEGORIES:
            return jsonify(items=[])
        rows = api.sb_select_safe(api.get_table_name(kind),{
            'select':'id,item_name,category,event_date,location,status,image_url',
            'category':'eq.'+category,'order':'id.desc','limit':'200'},timeout=4)
        if rows is None:
            return jsonify(error='相似信息检查暂不可用'),503
        matches = []
        for row in rows:
            if not active(row) or not api.is_visible_item(row,True):
                continue
            ratio = SequenceMatcher(None, name.casefold(),str(row.get('item_name') or '').casefold()).ratio()
            same_place = location and api.similarity(location,row.get('location')) >= .75
            same_day = day and day==str(row.get('event_date'))
            if ratio>=.6 and (same_place or same_day):
                matches.append((ratio+bool(same_place)*.25+bool(same_day)*.25,row))
        return jsonify(items=[{'name':r['item_name'],'location':r['location'],'day':r['event_date'],
                                'url':url_for('detail',kind=kind,item_id=r['id'])}
                               for _,r in sorted(matches,key=lambda m:-m[0])[:3]])

    @app.route('/manage/edit/<kind>/<int:item_id>',methods=['GET','POST'])
    def edit_post(kind,item_id):
        item = fetch(kind,item_id,True)
        def form(error=None):
            if error:
                flash(error,'error')
            return render_template('edit_post.html',kind=kind,item=item,choices=api.CATEGORIES)
        if request.method=='GET':
            return form()
        limited('edit')
        limits={'item_name':80,'category':30,'location':120,'color':30,'event_date':10,'description':1500,'contact':120}
        changes={k:request.form.get(k,'').strip() for k in limits}
        if (any(not changes[k] for k in ('item_name','location','contact')) or
            changes['category'] not in api.CATEGORIES or any(len(changes[k])>v for k,v in limits.items())):
            return form('请检查必填项、类别及文字长度。')
        try:
            if not 2000 <= date.fromisoformat(changes['event_date']).year <= 2100:
                raise ValueError
        except ValueError:
            return form('日期格式有误。')
        image = request.files.get('image')
        if image and image.filename:
            changes['image_url'] = api.upload_image_to_supabase(image)
            if not changes['image_url']:
                return form('新照片上传失败，原图已保留。请换一张较小的图片重试。')
        elif request.form.get('remove_photo')=='1':
            changes['image_url']=''
        if not api.sb_update(api.get_table_name(kind),item_id,changes):
            return form('未能保存，请检查连接及数据库升级状态，再试一次。')
        api.cleanup_item_side_data(kind,item_id)
        flash('信息已更新。','success')
        return redirect(url_for('detail',kind=kind,item_id=item_id),code=303)

    @app.post('/claims/<int:found_id>')
    def submit_claim(found_id):
        limited('claim',8)
        found = fetch('found',found_id)
        lost_id = request.form.get('lost_id',type=int)
        proof = request.form.get('proof','').strip()
        if not lost_id or not 8<=len(proof)<=400:
            return back('请选择自己的失物记录，填写 8 至 400 字的未公开特征。')
        lost = fetch('lost',lost_id,True)
        if owner('found',found) or not active(found) or not active(lost):
            return back('不能认领自己的招领记录或已结束的物品。')
        if api.is_visible_item(lost,True) != api.is_visible_item(found,True):
            return back('模拟信息与真实信息不能交叉认领。')
        row = api.sb_insert('claim_requests',{'lost_id':lost_id,'found_id':found_id,'proof':proof})
        if not row:
            return back('申请未提交。请检查是否已经申请，或稍后重试。')
        return back('已发送核验申请，请在这里查看审核结果。',True)

    @app.post('/manage/claims/<int:claim_id>')
    def review_claim(claim_id):
        limited('review')
        rows = api.sb_select_safe('claim_requests',{'id':f'eq.{claim_id}','limit':'1'})
        if not rows:
            return back('暂时无法读取申请，请刷新页面。')
        c = rows[0]
        action = request.form.get('decision')
        if action not in ('approved','withdrawn','rejected'):
            abort(400)
        withdrawal = action=='withdrawn'
        found = fetch('found',c['found_id'],not withdrawal)
        lost = fetch('lost',c['lost_id'],withdrawal)
        if c['state']!='pending' and not (withdrawal and c['state']=='approved'):
            return back('申请状态已变化，请刷新。')
        if action=='approved' and (not active(found) or not active(lost) or owner('lost',lost)):
            return back('记录已关闭或属于当前会话，无法通过。')
        patch = {'state':action,'reviewed_at':datetime.now(timezone.utc).isoformat()}
        if action!='approved':
            patch['proof']='已结束，核验内容已清除'
        ok = api.sb_update_where('claim_requests',{'id':f'eq.{claim_id}','state':'eq.'+c['state']},patch)
        if not ok:
            return back('操作未完成，请检查是否已有其他申请通过。')
        return back('核验已通过，请双方联系并在交接后更新物品状态。' if action=='approved' else '申请已结束。',True)

    @app.get('/admin/insights')
    def insights():
        if not api.require_admin():
            return redirect(url_for('admin_login'))
        rows = api.sb_select_safe('campus_service_stats',{'select':'kind,category,simulated,total,completed'})
        if rows is None:
            return render_template('service_error.html',message='暂时无法获取统计，请确认数据库升级完成后重试。'),503
        include = request.args.get('demo')=='1'
        totals=Counter()
        completed=Counter()
        categories=Counter()
        for row in rows:
            if row['simulated'] and not include:
                continue
            k=row['kind']
            totals[k]+=int(row['total'])
            completed[k]+=int(row['completed'])
            if k in KINDS:
                categories[row['category']]+=int(row['total'])
        return render_template('insights.html',counts=totals,done=completed,
                               categories=categories.most_common(),include=include)

    @app.errorhandler(503)
    def unavailable(error):
        if request.path.startswith('/api/'):
            return jsonify(error='数据服务连接超时或暂不可用，请稍后重试。'),503
        return render_template('service_error.html',message='数据服务暂时无法连接，请稍后重试。'),503
