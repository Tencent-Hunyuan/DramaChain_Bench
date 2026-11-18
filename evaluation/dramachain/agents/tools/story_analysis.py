"""分镜设计（storyboard）阶段的文本取证工具：LLM 辅助抽取 + 对齐。

分镜是纯文本样本（无媒体），感知小模型不适用；本模块用一次 LLM 调用把
【原始剧本 meta_info.script】与【生成分镜 sample.prompt】做结构化取证分析，
产出可核验的对齐证据，交由 judge 定档：

  - event_align   → 事件覆盖率 / 杜撰 / 叙事顺序   （服务 S-A1）
  - dialogue_align→ 对白保真 / 说话人归属 / 遗漏改写（服务 S-A2）
  - shot_stats    → 单镜动作密度 / 节奏画像        （服务 S-C2）
  - emotion_beats → 情绪外化捕捉：逐情绪节点抽视听八通道设计（服务 S-C3）
  - supplement_audit → 多余细节 / 转场衔接 / 关键补充缺口（服务 S-B2）
  - narrative_flow_audit → 硬切 / 衔接断裂 / 镜内顺序 / OS 错位 / 景别混写 / 泄底 / 繁琐（服务 S-C1）

emotion_beats、supplement_audit 与 narrative_flow_audit 的通道/问题分类按分镜评审中常见的
扣分理由归纳，见各自实现处的注释。

设计约定（对齐 routing.py 原则）：
  - 每维各自调用一次 LLM（per-dim 粒度）；用任务提交的评测模型（judge marker）。
  - 成功 → available=True, source="llm-analysis:<marker>"。
  - 凭据缺失 / 调用失败 / JSON 解析失败 → available=False, source="vlm-fallback"，
    该维优雅回退到纯 VLM 判分，绝不吞掉真实错误为"劣质代理"占位。
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from dramachain.llm import gateway as bridge

_JSON_RE = re.compile(r"\{.*\}", re.S)

_SYSTEM = ("你是短剧分镜评测的取证分析器。只做客观抽取与对齐，不打分、不评价优劣。"
           "严格只输出一个 JSON 对象，不要 markdown 代码块、不要多余文字。")


def _resolve_marker(marker: Optional[str]) -> str:
    if marker:
        return marker
    return "gpt-5.6-sol"


def _script(sample) -> str:
    mi = getattr(sample, "meta_info", None) or {}
    s = mi.get("script") or mi.get("original_script") or ""
    return s.strip() if isinstance(s, str) else ""


def _fallback(reason: str) -> Dict[str, Any]:
    return {"available": False, "source": "vlm-fallback", "reason": reason}


def _parse_json(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    m = _JSON_RE.search(raw)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _call_llm(marker: str, user_prompt: str) -> str:
    """同步驱动一次纯文本 LLM 调用（run_tool 在 worker 线程内执行，可安全用 asyncio.run）。"""
    import asyncio

    import httpx

    call, adapter, config, _ = bridge.get_call_handles(marker)
    prepare_question = bridge.get_prepare_question()
    q = {"question": user_prompt, "media_urls": "[]", "system_prompt": _SYSTEM}

    async def _go() -> str:
        async with httpx.AsyncClient(timeout=config.get("timeout", 600)) as client:
            qq = await prepare_question(client, config, q)
            result = await call(client, adapter, config, qq)
            return getattr(result, "response", "") or ""

    return asyncio.run(_go())


def _analyze(sample, marker: Optional[str], user_prompt: str, tag: str) -> Dict[str, Any]:
    """通用：校验凭据 → 调 LLM → 解析 JSON → 打上 available/source。"""
    def _fb(reason: str) -> Dict[str, Any]:      # 回退也带上请求 prompt，供调用记录展示
        r = _fallback(reason)
        r["_request_prompt"] = user_prompt
        return r
    if not _script(sample):
        return _fb("样本缺少 meta_info.script（原始剧本），无法做文本取证对齐")
    mk = _resolve_marker(marker)
    if not bridge.available(mk):
        return _fb(f"model {mk} unavailable (unknown model or missing API key)")
    try:
        raw = _call_llm(mk, user_prompt)
    except Exception as e:                       # 网关/网络/模型错误：暴露原因，回退 VLM
        return _fb(f"剧情分析调用失败({tag}): {type(e).__name__}: {e}")
    parsed = _parse_json(raw)
    if parsed is None:
        return _fb(f"剧情分析结果非 JSON({tag})，回退 VLM")
    parsed["available"] = True
    parsed["source"] = f"llm-analysis:{mk}"
    parsed["_request_prompt"] = user_prompt
    return parsed


# --------------------------------------------------------------------- 各维度工具
def event_align(sample, dim=None, marker: Optional[str] = None) -> Dict[str, Any]:
    """事件覆盖 + 叙事顺序（S-A1）。

    注：本工具的 order_consistency/order_issues 是「分镜事件序 vs 剧本事件序」的宏观比对，
    只服务 S-A1。S-C1 叙事流畅度不用它——S-C1 的「事件顺序混乱」指的是镜头内对白与动作的
    先后颠倒、台词与画面分离，与剧本宏观顺序无关；把本工具接给 S-C1 会诱导判官据
    order_consistency 误判「事件顺序混乱」。S-C1 走 narrative_flow_audit。
    """
    prompt = (
        "对照【原始剧本】与【生成分镜】做事件覆盖与叙事顺序的取证分析。\n\n"
        f"【原始剧本 · ground truth】:\n{_script(sample)}\n\n"
        f"【生成分镜 · 被评内容（含【镜头 N】）】:\n{(sample.prompt or '')}\n\n"
        "步骤：①从剧本抽出有序的关键剧情节点（事件）；②判断每个节点是否被某个分镜镜头承载；"
        "③找出分镜里剧本没有的杜撰情节；④比较事件在剧本与分镜中的先后顺序。\n"
        "严格输出 JSON：\n"
        '{"script_events":[{"id":1,"text":"...","kind":"钩子|冲突|反转|结局|铺垫|其他"}],'
        '"shot_count":<int>,'
        '"coverage":[{"event_id":1,"covered":true,"shot_no":3}],'
        '"omitted_events":[{"event_id":2,"text":"..."}],'
        '"fabricated_shots":[{"shot_no":7,"desc":"剧本无对应"}],'
        '"coverage_ratio":<0-1 两位小数>,'
        '"order_consistency":<0-1，1=顺序与剧本完全一致>,'
        '"order_issues":["镜头5与6顺序与剧本相反"]}'
    )
    return _analyze(sample, marker, prompt, "event_align")


def dialogue_align(sample, dim=None, marker: Optional[str] = None) -> Dict[str, Any]:
    """对白保真 / 说话人归属 / 遗漏改写（S-A2）。"""
    prompt = (
        "对照【原始剧本】与【生成分镜】做对白保真取证分析。\n\n"
        f"【原始剧本 · ground truth】:\n{_script(sample)}\n\n"
        f"【生成分镜 · 被评内容】:\n{(sample.prompt or '')}\n\n"
        "步骤：①抽剧本关键对白（说话人+台词，含内心独白 OS）；②抽分镜各镜头对白（说话人+台词）；"
        "③逐句对齐，判断保真度（逐字/口语化保真/改写/遗漏）、说话人归属是否正确。\n"
        "严格输出 JSON：\n"
        '{"script_lines":[{"speaker":"角色A","line":"..."}],'
        '"shot_lines":[{"shot_no":1,"speaker":"角色A","line":"..."}],'
        '"aligned":[{"script_line":"...","shot_line":"...","fidelity":"逐字|口语化保真|改写|遗漏","speaker_ok":true}],'
        '"matched_ratio":<0-1>,"verbatim_ratio":<0-1>,'
        '"missing_lines":["..."],'
        '"altered_lines":[{"script":"...","shot":"...","issue":"篡改语义"}],'
        '"speaker_mismatches":[{"line":"...","script_speaker":"A","shot_speaker":"B"}]}'
    )
    return _analyze(sample, marker, prompt, "dialogue_align")


# ------------------------------------------------- S-C3 情绪表达：情绪外化捕捉
# 要抓的核心问题：情绪高点/转折只靠台词与内心独白直说，缺特写、肢体调度、光影烘托把情绪演出来。
# 故按【听】台词/语气/内心独白/音效配乐 与【视】动作/神态/镜头/光影 八个通道逐节点抽取；
# 另标出三类反向问题：用力过猛、情绪被削弱改味、冲突铺排混乱。
_EMO_AUDIO = ("dialogue", "tone", "os", "sound")
_EMO_VISUAL = ("action", "expression", "shot_design", "lighting")
_EMO_CH_CN = {
    "dialogue": "台词承载情绪", "tone": "语气语调提示", "os": "内心独白/画外音",
    "sound": "音效/配乐/环境声", "action": "肢体动作/空间调度", "expression": "面部神态/微表情",
    "shot_design": "景别/运镜设计", "lighting": "光影/色调氛围",
}
# LLM 抽不到某通道时可能写「无」「未提及」等占位而非空串，统一按缺失处理。
_EMO_ABSENT = {"", "无", "无。", "没有", "未提及", "未标注", "不适用", "none", "null", "n/a", "-", "—"}


def _emo_hit(v: Any) -> bool:
    """该通道是否真的抽到了分镜原文里的外化设计。"""
    return str(v or "").strip().strip("。，、").lower() not in _EMO_ABSENT


def _emo_aggregate(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """把 LLM 的逐节点抽取结果汇总成可判分的确定性指标（计数/占比在本地算，不让 LLM 做算术）。"""
    raw = [b for b in (parsed.get("emotion_beats") or []) if isinstance(b, dict)]
    ch_counts = {cn: 0 for cn in _EMO_CH_CN.values()}
    beats, dialogue_only, flat, overwrought, weakened, thin = [], [], [], [], [], []
    n_audio_tot = n_visual_tot = n_both = n_visual = n_audio = n_tone = n_strong = 0
    for i, b in enumerate(raw, 1):
        ch = b.get("channels") if isinstance(b.get("channels"), dict) else {}
        hit_a = [k for k in _EMO_AUDIO if _emo_hit(ch.get(k))]
        hit_v = [k for k in _EMO_VISUAL if _emo_hit(ch.get(k))]
        for k in hit_a + hit_v:
            ch_counts[_EMO_CH_CN[k]] += 1
        n_audio_tot += len(hit_a)
        n_visual_tot += len(hit_v)
        n_tone += 1 if "tone" in hit_a else 0
        n_visual += 1 if hit_v else 0
        n_audio += 1 if hit_a else 0
        ref = {"beat_no": b.get("beat_no", i), "shot_nos": b.get("shot_nos") or [],
               "emotion": b.get("emotion", "")}
        if hit_a and hit_v:
            verdict = "视听双通道外化"
            n_both += 1
        elif hit_v:
            verdict = "仅视觉外化（缺语气/音效等听觉设计）"
        elif hit_a:
            verdict = "仅听觉外化（台词或内心独白直说，无神态/动作/镜头/光影承接）"
            dialogue_only.append(ref)
        else:
            verdict = "几乎无外化（平铺直叙）"
            flat.append(ref)
        # 外化「力度」：通道抽到了只说明写了，写得薄不薄是另一回事——「有外化但笼统」
        # （如只聚焦眼部、缺少递进光影变化）同样是扣分点。
        strength = str(b.get("strength") or "").strip() or "中"
        if strength.startswith("薄"):
            thin.append({**ref, "reason": b.get("strength_reason") or b.get("note", "")})
        elif strength.startswith("强"):
            n_strong += 1
        if b.get("overwrought"):
            overwrought.append({**ref, "desc": b.get("overwrought_desc") or b.get("note", "")})
        w = b.get("weakened")
        if isinstance(w, dict) and (w.get("script") or w.get("shot")):
            weakened.append({**ref, "script_emotion": w.get("script", ""),
                             "shot_emotion": w.get("shot", "")})
        # 逐节点明细直接进判分 prompt：只留命中通道的原文 + 缺哪些通道（丢掉空串通道，
        # 否则八通道半数为空的 JSON 会又长又难读，且被 prompt 的字段长度上限截断）。
        beats.append({**ref, "kind": b.get("kind", ""),
                      "hit_channels": {_EMO_CH_CN[k]: str(ch.get(k)).strip()
                                       for k in hit_a + hit_v},
                      "missing_channels": [_EMO_CH_CN[k] for k in _EMO_AUDIO + _EMO_VISUAL
                                           if k not in hit_a and k not in hit_v],
                      "n_audio_channels": len(hit_a), "n_visual_channels": len(hit_v),
                      "verdict": verdict, "strength": strength,
                      **({"strength_reason": b["strength_reason"]}
                         if strength.startswith("薄") and b.get("strength_reason") else {}),
                      **({"note": b["note"]} if b.get("note") else {})})
    n = len(beats)
    if not n:                                   # 抽不到情绪节点：无实质产物，交 VLM 判
        return _fallback("未抽取到可分析的情绪节点（分镜可能无明显情绪高点/转折），情绪外化交 VLM 判")

    def _r(x: float) -> float:
        return round(x / n, 3)
    return {
        "emotion_beats": beats,
        "n_emotion_beats": n,
        "channel_hit_counts": ch_counts,
        "av_channel_mean": round((n_audio_tot + n_visual_tot) / n, 2),
        "audio_channel_mean": round(n_audio_tot / n, 2),
        "visual_channel_mean": round(n_visual_tot / n, 2),
        "visual_externalized_ratio": _r(n_visual),
        "audio_externalized_ratio": _r(n_audio),
        "av_both_ratio": _r(n_both),
        "tone_cue_ratio": _r(n_tone),
        "strong_externalized_ratio": _r(n_strong),
        "thin_ratio": _r(len(thin)),
        "thin_beats": thin,
        "dialogue_only_beats": dialogue_only,
        "flat_beats": flat,
        "overwrought_beats": overwrought,
        "weakened_beats": weakened,
        "conflict_arrangement_issues": parsed.get("conflict_arrangement_issues") or [],
    }


def emotion_beats(sample, dim=None, marker: Optional[str] = None) -> Dict[str, Any]:
    """情绪外化捕捉（S-C3）：逐情绪节点抽【听】台词/语气/内心独白/音效 与【视】动作/神态/镜头/光影。"""
    prompt = (
        "对【生成分镜】做「情绪外化设计」的取证分析（只客观抽取分镜原文里写了什么，不评价优劣、不打分）。\n\n"
        f"【原始剧本 · 对照基准】:\n{_script(sample)}\n\n"
        f"【生成分镜 · 被评内容（含【镜头 N】）】:\n{(sample.prompt or '')}\n\n"
        "「情绪外化」= 把人物内心情绪通过**可被看见或听见**的手段呈现出来，而不是只用台词把情绪说出来。"
        "分【听觉】【视觉】两方面共八个通道：\n"
        "· 听①台词承载情绪 dialogue：该节点的台词本身是否带情绪张力/潜台词/情绪递进，"
        "而不是平铺直叙地交代信息。\n"
        "· 听②语气语调提示 tone：分镜是否写明语气/语调/音量/停顿"
        "（如「压低声音」「颤声」「一字一顿」「嘶声吼出」「声音发抖」）。\n"
        "· 听③内心独白 os：是否用 OS/画外音/内心独白承接心理活动。\n"
        "· 听④音效配乐 sound：是否有音效/配乐/环境声烘托（雷声、心跳声、配乐渐强、骤然静音、雨声）。\n"
        "· 视⑤肢体动作/空间调度 action：是否用肢体动作或站位/动线外化情绪"
        "（攥拳、后退半步、步步逼近、摔杯、扶墙、背身而立）。\n"
        "· 视⑥面部神态/微表情 expression：是否有神态描写（瞳孔一缩、嘴角抽动、泪光、下颌绷紧、眼神闪避）。\n"
        "· 视⑦景别/运镜设计 shot_design：是否有景别或运镜设计放大情绪"
        "（特写、缓推、手持微晃、慢镜、空镜留白、大远景压人）。\n"
        "· 视⑧光影/色调氛围 lighting：是否有光影/色调/氛围渲染（逆光、明暗渐变、暖光转冷、光影递进）。\n\n"
        "步骤：\n"
        "①从分镜里找出全部【情绪节点】——情绪高点、情绪转折、冲突爆发、情绪释放、隐忍克制处，"
        "并标出承载它的镜头号（一个节点可跨多镜）。\n"
        "②逐节点逐通道抽取**分镜原文里对应的具体文字**（照抄关键短语即可）；"
        "该通道分镜没写就填空字符串 \"\"——不要替它想象、不要把剧本里有而分镜没写的算进来。\n"
        "③对每个节点判「外化力度」strength：\n"
        "  · 强 = 多种手段叠加、且有具体可拍的递进（神态+肢体+镜头推近+光影变化，情绪层层加码）；\n"
        "  · 中 = 手段够用但平实（写了神态或动作，镜头景别常规，无递进）；\n"
        "  · 薄 = **虽然写了、但笼统单薄**——只有一个泛泛的特写或一句概括性情绪形容"
        "（「神色复杂」「情绪激动」），没有具体到可拍的微表情/肢体，或情绪高点全程一个景别、"
        "无递进光影与镜头变化。这一档是关键：情绪高点上「有外化但不到位」是需要重点核查的问题，"
        "不要因为该通道抽到了文字就判成「中」。\n"
        "④标出 overwrought=true 的节点：情绪形容词、氛围渲染、修饰话术堆砌，"
        "但没有具体可拍的表演/镜头设计（「用力过猛」）。\n"
        "⑤对照剧本标出 weakened：剧本原有的情绪基调在分镜里被写淡或写偏"
        "（如剧本的戒备/危机感在分镜里变成真诚示好），填 {\"script\":\"剧本情绪\",\"shot\":\"分镜情绪\"}，"
        "没有则填 null。\n"
        "⑥单独列出冲突/情绪转换的铺排是否混乱（前后情绪跳脱、转换无过渡）。\n"
        "不要自己计算任何比例或计数，只输出逐节点事实。严格输出 JSON：\n"
        '{"emotion_beats":[{"beat_no":1,"shot_nos":[2,3],"emotion":"震惊→隐忍",'
        '"kind":"情绪高点|情绪转折|冲突爆发|情绪释放|隐忍克制",'
        '"channels":{"dialogue":"","tone":"","os":"","sound":"",'
        '"action":"","expression":"","shot_design":"","lighting":""},'
        '"strength":"强|中|薄","strength_reason":"判薄时说明薄在哪（如只有单薄特写、无递进光影）",'
        '"overwrought":false,"overwrought_desc":"","weakened":null,"note":""}],'
        '"conflict_arrangement_issues":["镜头4情绪从暴怒直接跳到谈笑，无过渡"]}'
    )
    out = _analyze(sample, marker, prompt, "emotion_beats")
    if not out.get("available"):
        return out
    agg = _emo_aggregate(out)                    # 抽不到情绪节点时 agg 自带 available=False
    agg.setdefault("available", True)
    agg.setdefault("source", out["source"])
    agg["_request_prompt"] = out["_request_prompt"]
    return agg


def shot_stats(sample, dim=None, marker: Optional[str] = None) -> Dict[str, Any]:
    """单镜动作密度 / 拍摄节奏画像（S-C2）。"""
    prompt = (
        "对【生成分镜】做拍摄节奏的取证分析（不评价好坏，只客观统计）。\n\n"
        f"【生成分镜（含【镜头 N】）】:\n{(sample.prompt or '')}\n\n"
        "步骤：逐镜统计连续动作数（可拍成一条镜头的连续动作），标注是否含对白、是否为反应镜头；"
        "找出一镜串多连续动作（几秒内拍不完）的镜头；判断整体是否过度切碎。\n"
        "严格输出 JSON：\n"
        '{"shot_count":<int>,'
        '"shots":[{"shot_no":1,"action_count":<int>,"has_dialogue":true,"is_reaction":false,"note":""}],'
        '"actions_per_shot_mean":<float>,'
        '"overloaded_shots":[{"shot_no":4,"action_count":5,"reason":"一镜串多连续动作"}],'
        '"too_fragmented":<bool>,"pacing_note":"..."}'
    )
    return _analyze(sample, marker, prompt, "shot_stats")


# --------------------------------------------- S-B2 补充适度性：多余细节 + 转场衔接
# 三类问题各自的具体形态：
# ① 多余细节：重复复述人物外貌；无剧本依据的成套风格/运镜术语（特征是**同质化、通篇重复**）；
#    过细的环境/光影/构图描写；过细的器物/表情/外形细节；与剧本冲突的臆造、破坏连贯或泄露反转。
# ② 转场衔接：只在**跨场景/跨时间**边界上判，且只看有没有补过渡空镜、淡入淡出、光影渐变、音效等要素。
# ③ 漏补关键信息：站位、动线、人物表演、环境交代、镜头调度等影响可拍性的要素没补到位。
_SUP_REDUNDANT_KINDS = ("重复复述人物外貌", "无依据风格运镜术语", "过细环境光影描写",
                        "过细器物表情细节", "与剧本冲突的臆造", "多余画面破坏连贯或泄露反转")
# 转场衔接要素只认「真的做了过渡」的手段。特别不含「在镜头开头写明新的时间地点」——
# 只写场景标题恰恰就是硬切本身。
_SUP_BRIDGE_CUES = ("过渡空镜", "淡入淡出", "光影渐变", "音效", "动作衔接", "对白衔接")
_SUP_MISSING_KINDS = ("站位", "动线", "人物表演", "空间关系", "光线氛围", "环境交代", "镜头调度")


def _sup_aggregate(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """把 LLM 的逐条抽取结果汇总成确定性指标（计数/占比本地算）。"""
    def _lst(k: str):
        return [x for x in (parsed.get(k) or []) if isinstance(x, dict)]
    red = _lst("redundant_supplements")
    bnds = _lst("scene_boundaries")
    miss = _lst("missing_key_supplements")
    kind_counts: Dict[str, int] = {}
    repeated_shots, contradictions = [], []
    for r in red:
        kind = str(r.get("kind") or "其他")
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
        sn = r.get("shot_no")
        if kind == "重复复述人物外貌" and sn is not None and sn not in repeated_shots:
            repeated_shots.append(sn)
        if kind in ("与剧本冲突的臆造", "多余画面破坏连贯或泄露反转"):
            contradictions.append({"shot_no": sn, "kind": kind, "text": r.get("text", ""),
                                   "issue": r.get("note", "")})
    # has_bridge 一律由 bridge_cues 重算，不信 LLM 自己的布尔：模型常把「镜头开头写明了新的
    # 时间地点」也算成衔接，而那正是硬切（见 _SUP_BRIDGE_CUES 处注释）。
    for b in bnds:
        cues = [c for c in (b.get("bridge_cues") or [])
                if any(v in str(c) for v in _SUP_BRIDGE_CUES)]
        b["bridge_cues"] = cues
        b["has_bridge"] = bool(cues)
    unbridged = [b for b in bnds if not b["has_bridge"]]
    n_shots = parsed.get("shot_count") or 0
    crit_shots = {m.get("shot_no") for m in miss
                  if m.get("shot_no") is not None and str(m.get("severity", "")).startswith("关键")}
    miss_shots = {m.get("shot_no") for m in miss if m.get("shot_no") is not None}
    boiler = [t for t in (parsed.get("style_boilerplate_terms") or []) if isinstance(t, dict)]
    out: Dict[str, Any] = {
        "shot_count": n_shots,
        # ── 多余细节
        "redundant_supplements": red[:30],
        "n_redundant_supplements": len(red),
        "redundant_kind_counts": kind_counts,
        "repeated_appearance_shots": repeated_shots,
        "style_boilerplate_terms": boiler[:20],
        "n_style_boilerplate_terms": len(boiler),
        "boilerplate_max_shot_span": max((int(t.get("n_shots") or 0) for t in boiler), default=0),
        "redundant_supplement_ratio": parsed.get("redundant_supplement_ratio"),
        "contradictions": contradictions,
        "n_contradictions": len(contradictions),
        # ── 转场衔接
        "scene_boundaries": bnds[:20],
        "n_scene_boundaries": len(bnds),
        "n_unbridged_boundaries": len(unbridged),
        "unbridged_boundaries": [{"from_shot": b.get("from_shot"), "to_shot": b.get("to_shot"),
                                  "kind": b.get("kind", ""),
                                  "from_place_time": b.get("from_place_time", ""),
                                  "to_place_time": b.get("to_place_time", "")} for b in unbridged],
        # ── 漏补关键信息
        "missing_key_supplements": miss[:30],
        "n_shots_missing_key_supplement": len(miss_shots),
        "n_shots_missing_critical": len(crit_shots),
    }
    if bnds:
        out["bridged_boundary_ratio"] = round((len(bnds) - len(unbridged)) / len(bnds), 3)
    if n_shots:
        # 占比只按 severity=关键 的缺口算：「一般」级缺口（如没写清门与病床的相对位置）
        # 几乎每篇都能挑出好几条，按全部缺口算占比会虚高、失去区分度。
        out["critical_missing_ratio"] = round(len(crit_shots) / n_shots, 3)
        out["shots_missing_key_ratio"] = round(len(miss_shots) / n_shots, 3)
        out["redundant_per_shot"] = round(len(red) / n_shots, 2)
    return out


def supplement_audit(sample, dim=None, marker: Optional[str] = None) -> Dict[str, Any]:
    """补充适度性取证（S-B2）：多余细节 + 跨场景转场衔接 + 关键补充缺口。"""
    prompt = (
        "对照【原始剧本】与【生成分镜】做「补充适度性」的取证分析——分镜相对剧本**额外补充**了什么、"
        "该补的有没有补（只客观抽取，不评价优劣、不打分）。\n\n"
        f"【原始剧本 · ground truth】:\n{_script(sample)}\n\n"
        f"【生成分镜 · 被评内容（含【镜头 N】）】:\n{(sample.prompt or '')}\n\n"
        "分三部分抽取：\n\n"
        "**一、多余细节（乱加/冗余的补充）**。逐镜找出剧本没有、且删掉不影响可拍性与叙事的补充文字，"
        f"按以下类别归类（kind 只能取其一）：{list(_SUP_REDUNDANT_KINDS)}\n"
        "  · 重复复述人物外貌：同一人物的身形/长相/服饰在多个镜头被反复完整复述"
        "（剧本开篇的人物小传已交代过，重复即冗余）——请标出所有复述镜头号。\n"
        "  · 无依据风格运镜术语：剧本完全未提及、却被通篇统一加上的成套摄影/运镜/风格限定词"
        "（斯坦尼康、电影级光影、写实电影质感、手持微晃、凌厉快切、动漫风格、甩镜/环绕/急推等），"
        "特征是同质化、跨镜重复堆砌；请另在 style_boilerplate_terms 里汇总每个术语出现在几个镜头。\n"
        "  · 过细环境光影描写：与情节推进无关的环境/天色/光影/色调的文学化铺陈。\n"
        "  · 过细器物表情细节：眼角细纹、手部纹理、年龄/婴儿肥等剧本未提的外形与器物微细节。\n"
        "  · 与剧本冲突的臆造：**必须与剧本明确写出的设定相矛盾**——剧本说 A 而分镜写成非 A"
        "（如分镜里道具的位置与剧本写的不一致、道具的状态与剧本写的相反）。"
        "note 里必须指明剧本原文哪一句与之冲突；指不出冲突的原文，就不属于这一类。"
        "注意「剧本没提到」≠「与剧本冲突」——剧本未提的补充属于正常补充或上面几类冗余，"
        "**不要归到这一类**，本类只收真正的自相矛盾。\n"
        "  · 多余画面破坏连贯或泄露反转：多加的画面与前后动作接不上，或提前透露后文反转。\n\n"
        "**二、转场衔接**。只在**跨场景或跨时间**的镜头边界上判（同场景内连续镜头不算）：\n"
        "  ①按顺序列出每个跨场景/跨时间边界，写清前后的地点·时间（如「室内·夜」→「户外·清晨」）；\n"
        f"  ②该边界是否补了转场衔接要素，命中哪些：{list(_SUP_BRIDGE_CUES)}；\n"
        "  ③**判定总原则：衔接要素必须是「跨越这个边界」的额外设计，而不是新场自己的描写。**"
        "任何新场的头一个镜头都必然要交代地点、时段、环境陈设与光线——那是建场描写、是基本盘，"
        "不构成转场衔接；把它算成衔接就等于所有硬切都成了「有衔接」。具体地：\n"
        "    · 过渡空镜 = 两场【之间】单独存在的一个过渡镜头/空镜；新场首镜开头描述晨光、窗户、"
        "陈设、监护仪等环境 ✗ 不算。\n"
        "    · 淡入淡出 / 光影渐变 = 明确写出跨这个边界的画面渐变（「画面渐暗」「叠化」「白光过曝转入」）；"
        "新场自身的光影氛围描写 ✗ 不算。\n"
        "    · 音效 = 声音跨镜承接（上一镜的声音延续到下一镜，或下一镜的声音提前进入）；"
        "新场自身的环境音（烤箱嗡嗡、监护仪滴滴）✗ 不算。\n"
        "    · 动作衔接 / 对白衔接 = 前后两镜有连续的动作、物件或话语（上一镜的 OS 延续到下一镜、"
        "上一镜拍下的照片出现在下一镜、上一镜起身下一镜落座）✓ 算。\n"
        "    · 只在镜头开头写明新的时间地点/场景标题 ✗ 不算，那正是硬切本身。\n"
        "  ④一个都没补（直接硬切过去）则 has_bridge=false，bridge_cues 留空。"
        "宁可判 false 也不要为了凑衔接而把建场描写算进去。\n\n"
        "**三、关键补充缺口**。剧本未写明但影响可拍性、分镜也没补上的要素，逐镜列出，"
        f"missing 只能取：{list(_SUP_MISSING_KINDS)}；"
        "「人物表演」指神态/肢体，「镜头调度」指镜头间的机位与人物调度关系。\n"
        "  severity 的判据是**「不补这一条，这一镜到底还拍不拍得出来」**，务必从严认定「关键」：\n"
        "  · 关键 = 缺了就无从开拍——连人物在什么空间里、谁和谁对着、主要动作发生在哪都不知道，"
        "或多人对峙完全没交代谁在哪一侧。\n"
        "  · 一般 = 已经能大致拍出来，只是不够周全——物件之间的精确距离与朝向、群戏里每个次要人物的"
        "确切站位、机位轴线与遮挡关系、次要道具的摆放位置、人物在镜头内的具体走位路径。\n"
        "  **短剧分镜的通例是不写这种精细空间关系，下游导演/生成模型可自行发挥，这类一律记「一般」。**"
        "不要因为「没有写清 N 个物件两两之间的相对距离/朝向」就判成关键级——只要读完这一镜"
        "能想象出画面大致怎么摆，就不是关键级。\n\n"
        "不要自己计算任何计数或占比（redundant_supplement_ratio 除外）。严格输出 JSON：\n"
        '{"shot_count":<int>,'
        '"redundant_supplements":[{"shot_no":1,"kind":"<上列六类之一>","text":"照抄的冗余原文片段",'
        '"in_script":false,"repeated_across_shots":true,"note":""}],'
        '"style_boilerplate_terms":[{"term":"电影级光影","n_shots":10}],'
        '"redundant_supplement_ratio":<0-1 两位小数，多余细节文字占分镜正文字数比例>,'
        '"scene_boundaries":[{"from_shot":2,"to_shot":3,"kind":"跨场景|跨时间|两者",'
        '"from_place_time":"室内·夜","to_place_time":"户外·清晨",'
        '"bridge_cues":[],"has_bridge":false,"note":""}],'
        '"missing_key_supplements":[{"shot_no":1,"missing":"站位","why_needed":"两人对峙未交代相对位置",'
        '"severity":"关键|一般"}]}'
    )
    out = _analyze(sample, marker, prompt, "supplement_audit")
    if not out.get("available"):
        return out
    agg = _sup_aggregate(out)
    agg["available"] = True
    agg["source"] = out["source"]
    agg["_request_prompt"] = out["_request_prompt"]
    return agg


# ===================== S-C1 叙事流畅度：narrative_flow_audit =====================
# ⚠ prompt 里只能出现「什么算问题」的判据，不能出现标注的分数、分布或次数——那是标签泄露，
#   判官会照着分布猜分，meta-eval 一致性虚高、换批样本即失效。
# 七类问题形态：
#   ① 跨场景/跨时间硬切
#   ② 段落内衔接断裂
#   ③ 镜头内对白/动作顺序颠倒
#   ④ OS/画外音/内心独白错位
#   ⑤ 单镜内景别混写
#   ⑥ 伏笔过早泄底
#   ⑦ 叙事繁琐无效描写
# 刻意不抽的东西：分镜事件序 vs 剧本事件序（event_align 的 order_consistency）——与本维度口径
# 不同，喂给判官只会诱发误判（见 event_align docstring）。
_FLOW_BREAK_KINDS = ("插入镜头打断段落", "漏铺垫物料致突兀", "转折跳得太快", "因果接不上")
_FLOW_OS_KINDS = ("OS内容不属于该镜场景", "OS遗漏致转折突兀", "内心独白与对白混淆", "说话人不在画面")


def _flow_aggregate(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """把逐条抽取汇总成确定性指标（计数/占比本地算，不信 LLM 自报）。"""
    def _lst(k: str):
        return [x for x in (parsed.get(k) or []) if isinstance(x, dict)]
    bnds = _lst("scene_boundaries")
    breaks = _lst("broken_links")
    order = _lst("internal_order_issues")
    os_is = _lst("os_placement_issues")
    mixed = _lst("mixed_size_shots")
    early = _lst("early_reveals")
    redun = _lst("redundant_narration")
    # has_bridge 一律据 bridge_cues 重算：模型惯于把「新场首镜写明了时间地点环境」也算作衔接，
    # 而那恰恰是硬切本身（与 supplement_audit 同一套判定，保持两维度口径一致）。
    for b in bnds:
        cues = [c for c in (b.get("bridge_cues") or [])
                if any(v in str(c) for v in _SUP_BRIDGE_CUES)]
        b["bridge_cues"] = cues
        b["has_bridge"] = bool(cues)
    unbridged = [b for b in bnds if not b["has_bridge"]]
    n_shots = parsed.get("shot_count") or 0
    break_kinds: Dict[str, int] = {}
    for x in breaks:
        k = str(x.get("kind") or "其他")
        break_kinds[k] = break_kinds.get(k, 0) + 1
    out: Dict[str, Any] = {
        "shot_count": n_shots,
        # ── ① 跨场景/跨时间硬切
        "scene_boundaries": bnds[:20],
        "n_scene_boundaries": len(bnds),
        "n_unbridged_boundaries": len(unbridged),
        "unbridged_boundaries": [{"from_shot": b.get("from_shot"), "to_shot": b.get("to_shot"),
                                  "from_place_time": b.get("from_place_time", ""),
                                  "to_place_time": b.get("to_place_time", "")} for b in unbridged],
        # ── ② 段落内衔接断裂
        "broken_links": breaks[:20],
        "n_broken_links": len(breaks),
        "broken_link_kinds": break_kinds,
        # ── ③ 镜头内对白/动作顺序颠倒、台词画面分离
        "internal_order_issues": order[:20],
        "n_internal_order_issues": len(order),
        # ── ④ OS/画外音/内心独白错位
        "os_placement_issues": os_is[:20],
        "n_os_placement_issues": len(os_is),
        # ── ⑤⑥⑦ 低频形态
        "mixed_size_shots": mixed[:20],
        "n_mixed_size_shots": len(mixed),
        "early_reveals": early[:10],
        "n_early_reveals": len(early),
        "redundant_narration": redun[:20],
        "n_redundant_narration": len(redun),
        "redundant_narration_ratio": parsed.get("redundant_narration_ratio"),
    }
    if bnds:
        out["bridged_boundary_ratio"] = round((len(bnds) - len(unbridged)) / len(bnds), 3)
    return out


def narrative_flow_audit(sample, dim=None, marker: Optional[str] = None) -> Dict[str, Any]:
    """叙事流畅度取证（S-C1）：硬切 / 衔接断裂 / 镜内顺序 / OS 错位 / 景别混写 / 泄底 / 繁琐。"""
    prompt = (
        "对【生成分镜】做「叙事流畅度」的取证分析——读这份分镜时，情节能否被自然带着走"
        "（只客观抽取，不评价优劣、不打分）。\n\n"
        f"【原始剧本 · 对照基准】:\n{_script(sample)}\n\n"
        f"【生成分镜 · 被评内容（含【镜头 N】）】:\n{(sample.prompt or '')}\n\n"
        "**只抽下列七类，不要报告其它问题**（尤其：分镜事件顺序与剧本不完全一致、"
        "分镜漏掉剧本事件——这两类归其它维度，本工具一律不报）：\n\n"
        "**一、跨场景/跨时间硬切**（最重要）。只在跨场景或跨时间的镜头边界上判，同场景内连续镜头不算：\n"
        "  ①按顺序列出每个跨场景/跨时间边界，写清前后的地点·时间（如「客厅·日」→「写字楼办公室·夜」）；\n"
        f"  ②该边界命中哪些跨边界衔接要素：{list(_SUP_BRIDGE_CUES)}；\n"
        "  ③**判定总原则：衔接要素必须是「跨越这个边界」的额外设计，而不是新场自己的描写。**"
        "任何新场的头一镜都必然要交代地点、时段、环境与光线——那是建场描写、是硬切本身，✗ 不算衔接。"
        "过渡空镜必须是两场【之间】单独存在的镜头；音效必须是声音跨镜承接；"
        "动作/对白衔接必须是前后两镜连续的动作、物件或话语（上一镜 OS 延续到下一镜、"
        "上一镜拍下的照片出现在下一镜）。宁可判 has_bridge=false，也不要为凑衔接把建场描写算进去。\n\n"
        "**二、段落内衔接断裂**。同一场戏内部读起来接不上的地方，"
        f"kind 只能取：{list(_FLOW_BREAK_KINDS)}\n"
        "  · 插入镜头打断段落：连贯的多人对话/对峙段落中间，插进与该段主线无关的孤立镜头"
        "（如插入眼部特写+全屋虚化，打断多人连贯对话）。\n"
        "  · 漏铺垫物料致突兀：后文的转折/反应，其铺垫物料在剧本里有、分镜却没写"
        "（如剧本里交代病情的一个关键动作被略去，导致后面的担心显得没来由）——请写清缺的是哪个物料。\n"
        "  · 转折跳得太快：人物的决定/心理转折缺少过渡（如受挫后直接想到解法，中间的思考没交代）。\n"
        "  · 因果接不上：前后两镜的因果关系断裂或自相矛盾。\n\n"
        "**三、镜头内对白与动作顺序**。注意只看【单个镜头内部】或紧邻两镜之间：\n"
        "  · 同一镜内先后颠倒（先说了结果再写起因动作、对话与动作次序与情理相反）；\n"
        "  · 台词与画面分离（该镜写的台词其说话人不在画面里、或台词明显该挂在另一镜）。\n\n"
        "**四、OS/画外音/内心独白的位置**。逐条检查分镜里的 OS/画外音/内心独白，"
        f"命中则记，kind 只能取：{list(_FLOW_OS_KINDS)}\n"
        "  · 内容属于上一场的收尾、却被放进了新场（如某场戏的收尾独白被挪到了另一场）；\n"
        "  · 剧本有该 OS 而分镜漏掉，导致后续心理转折失去依据；\n"
        "  · 内心独白被写成了当众说出的对白（或反之）。\n\n"
        "**五、单镜内景别混写**：同一个镜头里同时写了多个互斥景别（如「特写且近景且全景」），"
        "使这一镜无法确定怎么拍。只报单镜内混写，**不要**报相邻镜头之间的景别跳变——那不是问题。\n\n"
        "**六、伏笔过早泄底**：某镜提前露出了后文反转的答案，削弱了结尾的意外性"
        "（如结尾才该揭晓的「关键道具」在中途就给了特写）。\n\n"
        "**七、叙事繁琐**：与情节推进无关、删掉不影响叙事与可拍性的无效环境/细节描写堆砌，"
        "判据是「是否打断行文、让人读不到重点」；服务于氛围或可拍性的描写不算。\n\n"
        "七类都没命中就返回空列表——分镜读起来顺是常态，不要为了凑数而报告问题。"
        "不要自己计算任何计数（redundant_narration_ratio 除外）。严格输出 JSON：\n"
        '{"shot_count":<int>,'
        '"scene_boundaries":[{"from_shot":2,"to_shot":3,"kind":"跨场景|跨时间|两者",'
        '"from_place_time":"客厅·日","to_place_time":"写字楼办公室·夜",'
        '"bridge_cues":[],"has_bridge":false,"note":""}],'
        '"broken_links":[{"shot_no":5,"kind":"<上列四类之一>","text":"照抄的原文片段",'
        '"missing":"剧本里有而分镜漏掉的物料，没有则留空","note":""}],'
        '"internal_order_issues":[{"shot_no":5,"kind":"镜内先后颠倒|台词与画面分离","text":"","note":""}],'
        '"os_placement_issues":[{"shot_no":3,"kind":"<上列四类之一>","os_text":"","note":""}],'
        '"mixed_size_shots":[{"shot_no":2,"sizes":["特写","近景","全景"],"text":""}],'
        '"early_reveals":[{"shot_no":7,"text":"","reveals":"结尾反转的什么"}],'
        '"redundant_narration":[{"shot_no":1,"text":"","note":""}],'
        '"redundant_narration_ratio":<0-1 两位小数，无效描写占分镜正文字数比例>}'
    )
    out = _analyze(sample, marker, prompt, "narrative_flow_audit")
    if not out.get("available"):
        return out
    agg = _flow_aggregate(out)
    agg["available"] = True
    agg["source"] = out["source"]
    agg["_request_prompt"] = out["_request_prompt"]
    return agg


# 工具名 → 实现（供 routing.run_tool 文本分支分发）
TEXT_TOOL_FNS = {
    "event_align": event_align,
    "dialogue_align": dialogue_align,
    "shot_stats": shot_stats,
    "emotion_beats": emotion_beats,
    "supplement_audit": supplement_audit,
    "narrative_flow_audit": narrative_flow_audit,
}
