"""短剧生成编排：docx → 拆解 → 建归档 + 分集入库 + 全局资产池持久化。

设计（路线B·惰性全局变体）：
- 拆解器从整本故事产出**全局人物小传 + 全局场景设计 + 分集剧本**，并标注每集出现
  哪些人物/场景。
- 全局小传/场景作为权威池持久化（``_short_drama/{id}.json``）。
- 每集入库时，把**该集出现的**全局人物小传 + 场景设计注入到该集剧本头部（符合
  「剧本格式建议」）。这样各集生成时：之前出过的人物/场景→走现有继承复用；本集
  新出现的→从注入的全局小传里生成。几乎零改动复用现有 series + 抽取 + 继承全链路。
"""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from datetime import datetime

from .config import CUSTOM_SCRIPTS_PATH, WEB_TASKS_DIR
from .helpers import load_all_scripts, read_json, write_json

SHORT_DRAMA_DIR = os.path.join(WEB_TASKS_DIR, "_short_drama")
os.makedirs(SHORT_DRAMA_DIR, exist_ok=True)


def _record_path(drama_id: str) -> str:
    return os.path.join(SHORT_DRAMA_DIR, f"{drama_id}.json")


def _slug(text: str) -> str:
    """A short ascii-safe token for ids (keeps cjk out of filenames)."""
    h = re.sub(r"[^0-9A-Za-z]+", "", text or "")[:8]
    return h or "drama"


def scene_element_id(location: str, time_of_day: str) -> str:
    """场景的稳定全局 element_id：同一 (地点, 时段) 在所有集得到完全相同的 id，
    供下游 KeyElementsExtractor 按 id 硬匹配/跨集复用，消除 LLM 语义匹配漂移。
    """
    key = f"{(location or '').strip()}|{(time_of_day or '').strip()}"
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    return f"Element_SD_{h}"


def assign_scene_element_ids(decomp: dict) -> None:
    """就地为 decomp['scenes'] 的每条补上稳定 element_id（已有则保留）。"""
    for s in decomp.get("scenes", []) or []:
        if not isinstance(s, dict):
            continue
        if not (s.get("element_id") or "").strip():
            loc = (s.get("location") or "").strip() or (s.get("name") or "").strip()
            tod = (s.get("time_of_day") or "").strip()
            s["element_id"] = scene_element_id(loc, tod)


def compose_episode_script(decomp: dict, episode: dict) -> str:
    """把某集出现的全局人物小传 + 场景设计注入到该集剧本头部。

    ``decomp``: ShortDramaDecomposition.model_dump() 结构。
    ``episode``: decomp["episodes"] 中的一项。
    成员列表为空时回退为「包含全部全局人物/场景」，保证不漏。
    """
    chars = {c["name"]: c for c in decomp.get("characters", []) if c.get("name")}
    scenes = {s["name"]: s for s in decomp.get("scenes", []) if s.get("name")}

    want_chars = [n for n in (episode.get("character_names") or []) if n in chars]
    want_scenes = [n for n in (episode.get("scene_names") or []) if n in scenes]
    # 回退：未标注成员时纳入全部，避免新角色/场景无小传可用。
    if not want_chars:
        want_chars = list(chars.keys())
    if not want_scenes:
        want_scenes = list(scenes.keys())

    blocks: list[str] = []

    if want_chars:
        lines = ["【人物小传】"]
        for n in want_chars:
            c = chars[n]
            sf = (c.get("static_features") or "").strip()
            lines.append(f"{n}：{sf}" if sf else f"{n}")
        blocks.append("\n".join(lines))

    if want_scenes:
        # 注入为「系列友好」的简洁格式：`地点（角度 / 时段）：场景描述`。
        # 同一地点（location）不同时段为一个系列；括号内列出所需相机角度与时段，
        # 让下游 KeyElementsExtractor 把同地点多时段归为场景系列、按角度×时段生成参考图。
        lines = ["【场景设计】（同一地点不同时段为一个系列；括号内 = 所需相机角度 / 时段）"]
        for n in want_scenes:
            s = scenes[n]
            desc = (s.get("description") or "").strip()
            loc = (s.get("location") or "").strip() or n
            tod = (s.get("time_of_day") or "").strip()
            views = s.get("views") or ["front"]
            if isinstance(views, str):
                views = [views]
            views_str = "、".join(str(v) for v in views) or "front"
            paren = f"{views_str} / {tod}" if tod else views_str
            eid = (s.get("element_id") or "").strip()
            prefix = f"[{eid}] " if eid else ""
            head = f"{prefix}{loc}（{paren}）"
            lines.append(f"{head}：{desc}" if desc else head)
        blocks.append("\n".join(lines))

    body = (episode.get("script") or "").strip()
    blocks.append("【正文】\n" + body)

    return "\n\n".join(blocks).strip()


def content_signature(story_text: str, episode_count: int) -> str:
    """剧本拆分的内容签名：相同文本 + 相同集数 → 相同拆分结果。

    只取决于「LLM 拆分的输入」（正文 + 集数），不含剧名/模型/运行方式——后者不影响
    拆分内容本身，因此用于判断「是否已拆分过、可直接复用」。
    """
    h = hashlib.sha256((story_text or "").strip().encode("utf-8")).hexdigest()[:16]
    return f"{h}|{int(episode_count)}"


def find_reusable_short_drama(content_sig: str) -> dict | None:
    """查找已拆分过且仍有效的同内容短剧记录；找不到返回 None。

    「仍有效」= 其归档下在剧本库里仍有剧本（避免归档/剧本被删后返回失效记录）。
    """
    if not content_sig:
        return None
    archives_with_scripts = {
        (s.get("archive") or "").strip()
        for s in load_all_scripts()
        if (s.get("archive") or "").strip()
    }
    for rec in list_short_dramas():  # 已按创建时间倒序，优先复用最新一次
        if rec.get("content_sig") != content_sig:
            continue
        if (rec.get("archive") or "").strip() in archives_with_scripts:
            return rec
    return None


def persist_short_drama(decomp: dict, *, title: str | None = None,
                        source_filename: str = "", content_sig: str = "",
                        style_tag: str = "", language_tag: str = "") -> dict:
    """落盘短剧：建归档 + 分集写入剧本库 + 存全局资产池记录。

    ``style_tag`` / ``language_tag``：入库标记（如「真人/漫剧」「中文/英文」）。写入每集剧本的
    tags，并存入短剧记录，供后续「批量任务」时默认匹配风格预设与台词语言。

    返回前端用的概要 dict（含 archive / drama_id / 各集 script_id 等）。
    """
    style_tag = (style_tag or "").strip()
    language_tag = (language_tag or "").strip()
    sd_tags = ["短剧生成"]
    if style_tag:
        sd_tags.append(style_tag)
    if language_tag:
        sd_tags.append(language_tag)
    drama_id = uuid.uuid4().hex[:8]
    final_title = (title or decomp.get("title") or "未命名短剧").strip()
    archive = final_title  # 归档名 = 剧名；series 按归档逐集生成

    # 为全局场景补稳定 element_id（同地点同时段跨集同 id），供下游硬匹配/复用。
    assign_scene_element_ids(decomp)

    # 避免归档重名冲突：若同名归档已存在剧本，追加短 id 区分。
    existing_archives = {
        (s.get("archive") or "").strip()
        for s in load_all_scripts()
        if (s.get("archive") or "").strip()
    }
    if archive in existing_archives:
        archive = f"{final_title}-{drama_id}"

    custom = read_json(CUSTOM_SCRIPTS_PATH) or []
    existing_ids = {s.get("id") for s in custom}
    # 也要避开 builtin id
    for s in load_all_scripts():
        existing_ids.add(s.get("id"))

    episodes_out: list[dict] = []
    episodes = sorted(decomp.get("episodes", []), key=lambda e: e.get("index", 0))
    base = _slug(final_title)
    for ep in episodes:
        idx = int(ep.get("index", len(episodes_out) + 1))
        sid = f"sd_{base}_{drama_id}_ep{idx}"
        while sid in existing_ids:
            sid = f"sd_{base}_{drama_id}_ep{idx}_{uuid.uuid4().hex[:4]}"
        existing_ids.add(sid)

        ep_title = (ep.get("title") or "").strip()
        script_name = f"{final_title} 第{idx}集" + (f" {ep_title}" if ep_title else "")
        composed = compose_episode_script(decomp, ep)

        custom.append({
            "id": sid,
            "script": composed,
            "script_name": script_name,
            "category1": "短剧",
            "category2": "",
            "category3": "",
            "tags": list(sd_tags),
            "reference_images": [],
            "archive": archive,
            "episode": idx,
        })
        episodes_out.append({
            "index": idx,
            "title": ep_title,
            "script_id": sid,
            "script_name": script_name,
            "character_names": ep.get("character_names") or [],
            "scene_names": ep.get("scene_names") or [],
        })

    write_json(CUSTOM_SCRIPTS_PATH, custom)

    record = {
        "drama_id": drama_id,
        "title": final_title,
        "archive": archive,
        "source_filename": source_filename,
        "content_sig": content_sig,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "episode_count": len(episodes_out),
        "style_tag": style_tag,
        "language_tag": language_tag,
        "characters": decomp.get("characters", []),
        "scenes": decomp.get("scenes", []),
        "episodes": episodes_out,
    }
    write_json(_record_path(drama_id), record)
    return record


def list_short_dramas() -> list[dict]:
    out: list[dict] = []
    if not os.path.isdir(SHORT_DRAMA_DIR):
        return out
    for fname in sorted(os.listdir(SHORT_DRAMA_DIR)):
        if not fname.endswith(".json"):
            continue
        rec = read_json(os.path.join(SHORT_DRAMA_DIR, fname))
        if rec:
            out.append(rec)
    out.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    return out


def load_short_drama(drama_id: str) -> dict | None:
    return read_json(_record_path(drama_id)) or None


def delete_short_drama(drama_id: str, *, remove_scripts: bool = True) -> dict:
    """删除一条已拆解短剧记录。

    默认同时删除它当初拆解入库的分集剧本（按记录里的 script_id）；
    返回 {deleted, removed_scripts, archive}。
    """
    rec = load_short_drama(drama_id)
    if not rec:
        return {"deleted": False, "reason": "not_found"}

    removed_scripts = 0
    if remove_scripts:
        script_ids = {
            e.get("script_id")
            for e in (rec.get("episodes") or [])
            if e.get("script_id")
        }
        if script_ids:
            custom = read_json(CUSTOM_SCRIPTS_PATH) or []
            kept = [s for s in custom if s.get("id") not in script_ids]
            removed_scripts = len(custom) - len(kept)
            if removed_scripts:
                write_json(CUSTOM_SCRIPTS_PATH, kept)

    try:
        os.remove(_record_path(drama_id))
    except OSError:
        pass

    return {
        "deleted": True,
        "removed_scripts": removed_scripts,
        "archive": rec.get("archive"),
        "title": rec.get("title"),
    }
