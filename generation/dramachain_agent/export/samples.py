"""把运行目录组装成评测样本（samples.jsonl 的一行一个 dict）。

每条样本的顶层字段为 ``prompt_id, stage, paradigm, shot_scope, prompt, reference_urls,
video_res_url, video_model, meta_info``。各样本类型：

- storyboard/single：每个运行一条；prompt 为渲染后的分镜，``meta_info.script`` 为去掉场景 id 的剧本；
- image/single：每个角色 / 场景 / 道具一条（图在 ``reference_urls``）；关键帧按镜头构造，首尾帧流程的
  首帧与尾帧各一条，宫格 / 多关键帧每个镜头合并成一条（图在 ``meta_info.output_frames``，参考在
  ``kf_inputs`` 与 ``ref_inputs_ordered`` / ``ref_input_labels``）；
- image/cross：本集关键帧不少于两张时一条（``meta_info.cross_frames``）；
- video/single：每个视频可用的镜头一条，prompt 与参考图取实际喂给视频模型的输入；
- video/cross：本集完整、镜头数在 2 到 ``MAX_CROSS_SHOT_VIDEOS`` 之间时一条（``meta_info.cross_shot_videos``）；
- episode/single：本集完整且有 ``final_video.mp4`` 时一条。

image 与 video 样本带 ``meta_info.character_bios``（剧本【人物小传】小节，抽取方式与评测侧相同），
只导出这两个阶段时评测侧也有人物设定可对照。被评模型名按阶段取组件：storyboard 取 LLM，image 取图像
模型，video / episode 取视频模型，写入 ``video_model`` 与 ``meta_info.gen_model``。``prompt_id`` 为
``{drama}__{stage}__ep{ep}__shot{token}__{model}``；不同运行目录撞 id 时追加运行目录短哈希，同一运行
目录内仍重复时再追加序号。媒体写存在的本地文件的绝对路径（或相对 ``ExportOptions.relative_to``）。
"""
from __future__ import annotations

import hashlib
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .layout import (STAGES, BatchInfo, RefResolver, RunInfo, UndecodableText, discover, infer_stages, read_json,
                     read_text, shot_dir, shot_indices, split_episode)
from .rules import (CONTENT_TYPES, PARADIGMS, FrameSpec, anchored_prompt, character_bios, character_items,
                    content_type_of, episode_incomplete, fflf_frame_specs, format_storyboard, frame_failed,
                    frame_refs_by_kind,
                    grid_layout, has_dialogue, has_image_anchor, is_broken_video, key_element_items, keyframe_inputs,
                    keyframe_outputs, keyframe_prompt, lang_of, load_element_names, ordered_refs,
                    paradigm_from_config, ref_label, run_paradigm, shot_failure, shot_paradigm, strip_scene_ids,
                    video_inputs_fallback, video_prompt)

STAGE_CHOICES = STAGES + ("all",)
IMAGE_CROSS_PROMPT = "【跨shot 整集评测】对本集所有帧图整体评跨shot一致性（MI-D），无单条 prompt 输入。"
VIDEO_CROSS_PROMPT = ("【跨shot 整集评测】对本集所有分镜视频整体评跨shot一致/物理/视听/表演（MV-*），"
                      "无单条 prompt 输入。")
# 评测侧直接看视频的判官一次最多收 10 段视频，镜头更多的跨镜样本要在准备样本集时剔除
MAX_CROSS_SHOT_VIDEOS = 10
_NON_WORD = re.compile(r"\W+")


class ExportUsageError(ValueError):
    """导出选项与输入不相容，例如用 ``drama_id`` / ``episode`` 覆盖多个剧本。"""


@dataclass
class ExportOptions:
    """导出选项；各项为 None 时按运行目录推断。"""

    stage: Optional[str] = None             # storyboard / image / video / episode / all
    paradigm: Optional[str] = None          # 覆盖全部样本的范式标签
    content_type: Optional[str] = None      # anime / live_action
    drama_id: Optional[str] = None          # 只能在全部运行属于同一个剧本时使用
    episode: Optional[int] = None           # 同上
    # 媒体改写成相对这个目录的路径。评测侧只相对 JSONL 所在目录解析相对路径，所以只应传输出文件所在目录
    relative_to: Optional[str] = None
    limit: Optional[int] = None             # 最多输出多少条


@dataclass
class BatchReport:
    """一个批次导出了哪些阶段、依据是什么；阶段推断不了时 ``stages`` 为空。"""

    path: Optional[str]
    stages: Tuple[str, ...]
    reason: str
    runs: int


@dataclass
class ExportResult:
    """导出结果：样本、计数与需要告诉用户的信息（库本身不打印，交给调用方）。"""

    samples: List[Dict[str, Any]]
    counts: Counter = field(default_factory=Counter)      # (stage, shot_scope) → 条数
    skips: Counter = field(default_factory=Counter)       # 跳过原因 → 次数
    notes: Counter = field(default_factory=Counter)       # 不影响样本构造的提示 → 次数
    warnings: List[str] = field(default_factory=list)
    batches: List[BatchReport] = field(default_factory=list)
    truncated: int = 0


def export_samples(paths: Iterable[str], options: Optional[ExportOptions] = None) -> ExportResult:
    """发现运行目录并组装全部样本。

    输入路径不存在时抛 ``ExportInputError``；选项与输入不相容时抛 ``ExportUsageError``。输出顺序确定：
    批次按路径排序，批次内运行目录按路径排序，每个运行内按 storyboard → image → video → episode、镜头按
    镜号排列。``prompt_id`` 的去重在截断（``limit``）之前完成，截断不改变留下来的样本的 id。
    """
    opts = options or ExportOptions()
    _validate(opts)
    result = ExportResult(samples=[])
    batches = discover(paths, result.skips)
    _check_overrides(opts, batches)
    rows: List[Tuple[str, Dict[str, Any]]] = []
    for batch in batches:
        if opts.stage is not None:
            stages, reason = (STAGES if opts.stage == "all" else (opts.stage,)), "--stage"
        else:
            stages, reason = infer_stages(batch)
        result.batches.append(BatchReport(path=batch.path, stages=stages or (), reason=reason,
                                          runs=len(batch.runs)))
        if stages is None:
            result.skips["stage_not_inferred"] += len(batch.runs)
            result.warnings.append(f"batch {batch.path}: {reason}; pass --stage to export it "
                                   "(model names then come from each run's .temp_config.yaml)")
            continue
        for run in batch.runs:
            rows.extend((run.path, s) for s in _RunExporter(run, opts, result).samples(stages))
    result.samples = _unique_ids(rows)
    if opts.limit is not None and len(result.samples) > opts.limit:
        result.truncated = len(result.samples) - opts.limit
        result.samples = result.samples[:opts.limit]
    result.counts = Counter((s["stage"], s["shot_scope"]) for s in result.samples)
    return result


def _validate(opts: ExportOptions) -> None:
    if opts.stage is not None and opts.stage not in STAGE_CHOICES:
        raise ExportUsageError(f"unknown stage: {opts.stage}")
    if opts.paradigm is not None and opts.paradigm not in PARADIGMS:
        raise ExportUsageError(f"unknown paradigm: {opts.paradigm} (choose from {', '.join(PARADIGMS)})")
    if opts.content_type is not None and opts.content_type not in CONTENT_TYPES:
        raise ExportUsageError(f"unknown content type: {opts.content_type}")
    if opts.episode is not None and opts.episode < 1:
        raise ExportUsageError("episode must be at least 1")
    if opts.limit is not None and opts.limit < 1:
        raise ExportUsageError("limit must be at least 1")


def _check_overrides(opts: ExportOptions, batches: Sequence[BatchInfo]) -> None:
    """``drama_id`` / ``episode`` 覆盖会让不同剧本的样本混成同一部剧的同一集，只允许单个剧本使用。"""
    if opts.drama_id is None and opts.episode is None:
        return
    scripts = sorted({run.script_id for batch in batches for run in batch.runs})
    if len(scripts) > 1:
        shown = ", ".join(scripts[:5]) + (", ..." if len(scripts) > 5 else "")
        raise ExportUsageError(f"--drama-id / --episode apply to a single script, but the runs cover "
                               f"{len(scripts)} scripts ({shown}); export each script separately")


def _run_hash(run_dir: str) -> str:
    """运行目录短哈希：取路径最后两级（批次目录名 / 运行目录名），整个批次搬家后不变。"""
    tail = "/".join(os.path.normpath(run_dir).split(os.sep)[-2:])
    return hashlib.sha1(tail.encode("utf-8")).hexdigest()[:8]


def _unique_ids(rows: Sequence[Tuple[str, Dict[str, Any]]]) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Tuple[str, Dict[str, Any]]]] = defaultdict(list)
    for run_dir, sample in rows:
        groups[sample["prompt_id"]].append((run_dir, sample))
    for pid, group in groups.items():
        if len({run_dir for run_dir, _ in group}) > 1:
            for run_dir, sample in group:
                sample["prompt_id"] = f"{pid}__{_run_hash(run_dir)}"
    taken = {s["prompt_id"] for _, s in rows}
    used: set = set()
    out: List[Dict[str, Any]] = []
    for _, sample in rows:
        pid = sample["prompt_id"]
        if pid in used:
            n = 2
            while f"{pid}__{n}" in used or f"{pid}__{n}" in taken:
                n += 1
            pid = sample["prompt_id"] = f"{pid}__{n}"
        used.add(pid)
        out.append(sample)
    return out


def _elem_token(kind: str, name: str) -> str:
    """角色 / 场景 / 道具样本的镜头位：``<类别>_<名称去掉非单词字符后的前 24 个字符>``（汉字保留）。"""
    return kind + "_" + _NON_WORD.sub("", name)[:24]


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else None
    if isinstance(value, str):
        try:
            v = float(value.strip())
        except ValueError:
            return None
        return v if v > 0 else None
    return None


def _clip_seconds(index: Any) -> Optional[float]:
    """镜头请求视频模型的时长：``index.json`` 的 ``actual_duration``，没有时取 ``video_params`` 的时长。"""
    if not isinstance(index, Mapping):
        return None
    value = _number(index.get("actual_duration"))
    if value is None and isinstance(index.get("video_params"), Mapping):
        params = index["video_params"]
        value = _number(params.get("duration_seconds")) or _number(params.get("duration"))
    return value


class _RunExporter:
    """单个运行目录的样本构造器。"""

    def __init__(self, run: RunInfo, opts: ExportOptions, result: ExportResult):
        self.run = run
        self.dir = run.path
        self.opts = opts
        self.skips = result.skips
        self.notes = result.notes
        self.warnings = result.warnings
        self.resolver = RefResolver(run.path)
        if run.models_from_config:
            self.notes["model_names_from_config"] += 1
        meta = run.meta or {}
        self.script, self.script_undecodable = self._read_script(meta)
        self.bios = character_bios(self.script)
        self.content_type = opts.content_type or content_type_of(self._read_style(meta))
        self.lang = lang_of(self.script)
        drama, episode = split_episode(run.script_id)
        self.drama_id = opts.drama_id or drama or run.name
        self.episode = opts.episode or episode
        self.element_names = load_element_names(self.dir)
        self.shots = shot_indices(self.dir)
        self.shot_desc: Dict[str, Dict[str, Any]] = {}
        self.index: Dict[str, Dict[str, Any]] = {}
        self.shot_para: Dict[str, Optional[str]] = {}
        self.failures: Dict[str, Optional[str]] = {}
        for sidx in self.shots:
            sdir = shot_dir(self.dir, sidx)
            desc = read_json(os.path.join(sdir, "shot_description.json"))
            index = read_json(os.path.join(sdir, "video_candidates", "index.json"))
            self.shot_desc[sidx] = desc if isinstance(desc, dict) else {}
            self.index[sidx] = index if isinstance(index, dict) else {}
            self.shot_para[sidx] = shot_paradigm(sdir, self.shot_desc[sidx], index)
            self.failures[sidx] = shot_failure(sdir)
        config = run.config if run.config is not None else run.meta
        config_para = paradigm_from_config(config) if config is not None else None
        self.run_para = run_paradigm(Counter(p for p in self.shot_para.values() if p), config_para)
        self.dialogue = any(has_dialogue(d) for d in self.shot_desc.values())

    def _read_script(self, meta: Mapping[str, Any]) -> Tuple[str, bool]:
        """剧本：优先 ``script.txt``，读不到时取批次元信息里同一剧本 id 的剧本。

        返回 (剧本, 是否因 ``script.txt`` 无法解码而没有剧本)。
        """
        undecodable = False
        try:
            script = read_text(os.path.join(self.dir, "script.txt"))
        except UndecodableText:
            script, undecodable = "", True
        if not script.strip():
            script = next((str(e[1]) for e in meta.get("scripts") or []
                           if isinstance(e, (list, tuple)) and len(e) >= 2 and e[0] == self.run.script_id), "")
        script = strip_scene_ids(script).strip()
        return script, undecodable and not script

    def _read_style(self, meta: Mapping[str, Any]) -> str:
        try:
            style = read_text(os.path.join(self.dir, "style.txt"))
        except UndecodableText:
            self.notes["undecodable_style"] += 1
            style = ""
        return style or str(meta.get("style") or "")

    # ------------------------------------------------------------ 公共

    def samples(self, stages: Sequence[str]) -> List[Dict[str, Any]]:
        if self.run_para is None and not self.opts.paradigm:
            self.skips["paradigm_unknown"] += 1
            self.warnings.append(f"cannot infer the paradigm of {self.dir}; pass --paradigm")
            return []
        out: List[Dict[str, Any]] = []
        if "storyboard" in stages:
            out += self._storyboard()
        if "image" in stages:
            out += self._image()
        if "video" in stages or "episode" in stages:
            out += self._video_and_episode(stages)
        if self.resolver.unresolved:
            self.notes["ref_unresolved"] += self.resolver.unresolved
        return out

    def _label(self, sidx: Optional[str] = None) -> str:
        """写进样本的范式：``--paradigm`` 优先，其次镜头产物，其次整个运行。"""
        return (self.opts.paradigm or (self.shot_para.get(sidx) if sidx is not None else None)
                or self.run_para or "")

    def _content_para(self, sidx: str) -> str:
        """决定 prompt 写法的范式：以镜头实际产物为准，与 ``--paradigm`` 无关。"""
        return self.shot_para.get(sidx) or self.run_para or self.opts.paradigm or ""

    def _media(self, path: str) -> str:
        ap = os.path.abspath(path)
        return os.path.relpath(ap, self.opts.relative_to) if self.opts.relative_to else ap

    def _row(self, *, stage: str, scope: str, paradigm: str, token: str, prompt: str, model: str,
             dialogue: bool, reference: Sequence[str] = (), video: str = "", script: str = "",
             output_frames: Sequence[str] = (), kf_inputs: Optional[Mapping[str, Sequence[str]]] = None,
             elem_kind: str = "", elem_name: str = "", extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        meta: Dict[str, Any] = {"drama_id": self.drama_id, "episode": self.episode, "shot_id": token,
                                "has_dialogue": bool(dialogue), "content_type": self.content_type}
        if self.lang:
            meta["lang"] = self.lang
        if script:
            meta["script"] = script
        if output_frames:
            meta["output_frames"] = [self._media(p) for p in output_frames]
        if kf_inputs and any(kf_inputs.values()):
            meta["kf_inputs"] = {k: [self._media(p) for p in v] for k, v in kf_inputs.items()}
        if elem_kind:
            meta["elem_kind"] = elem_kind
        if elem_name:
            meta["elem_name"] = elem_name
        meta.update(extra or {})
        if stage in ("image", "video") and self.bios:
            meta["character_bios"] = self.bios
        meta["gen_model"] = model
        return {
            "prompt_id": f"{self.drama_id}__{stage}__ep{self.episode}__shot{token}__{model}",
            "stage": stage,
            "paradigm": paradigm,
            "shot_scope": scope,
            "prompt": prompt,
            "reference_urls": [self._media(p) for p in reference],
            "video_res_url": self._media(video) if video else "",
            "video_model": model,
            "meta_info": meta,
        }

    def _inputs_meta(self, paths: Sequence[str], labels: Sequence[str]) -> Dict[str, Any]:
        """参考输入图：``ref_inputs_ordered`` 与 ``ref_input_labels`` 一一对应，没有输入图时不写。"""
        if not paths:
            return {}
        return {"ref_inputs_ordered": [self._media(p) for p in paths], "ref_input_labels": list(labels)}

    def _script_missing(self) -> str:
        return "undecodable_script" if self.script_undecodable else "no_script"

    # ------------------------------------------------------------ storyboard

    def _storyboard(self) -> List[Dict[str, Any]]:
        text = format_storyboard(read_json(os.path.join(self.dir, "storyboard.json")))
        if not text:
            self.skips["no_storyboard"] += 1
            return []
        if not self.script:
            self.skips[self._script_missing()] += 1
            return []
        return [self._row(stage="storyboard", scope="single", paradigm=self._label(), token="all", prompt=text,
                          model=self.run.llm, dialogue=self.dialogue, script=self.script)]

    # ------------------------------------------------------------ image

    def _image(self) -> List[Dict[str, Any]]:
        out = self._element_samples()
        frames, cross = self._frame_samples()
        out += frames
        if len(cross) >= 2:
            out.append(self._row(stage="image", scope="cross", paradigm=self._label(), token="cross",
                                 prompt=IMAGE_CROSS_PROMPT, model=self.run.image, dialogue=False, reference=cross,
                                 elem_kind="cross_frames", elem_name="本集所有帧图",
                                 extra={"cross_frames": [self._media(p) for p in cross]}))
        elif cross:
            self.skips["image_cross_too_few_frames"] += 1
        return out

    def _element_samples(self) -> List[Dict[str, Any]]:
        """角色、场景、道具设定图：每个一条，图放在 ``reference_urls``。"""
        out: List[Dict[str, Any]] = []
        scenes, elements = key_element_items(self.dir, self.resolver)
        for kind, items in (("char", character_items(self.dir)), ("scene", scenes), ("element", elements)):
            for name, desc, paths in items:
                out.append(self._row(stage="image", scope="single", paradigm=self._label(),
                                     token=_elem_token(kind, name), prompt=desc, model=self.run.image,
                                     dialogue=False, reference=paths, elem_kind=kind, elem_name=name))
        return out

    def _frame_samples(self) -> Tuple[List[Dict[str, Any]], List[str]]:
        """关键帧样本与按镜头顺序收集的全部关键帧（给跨镜样本用）。"""
        out: List[Dict[str, Any]] = []
        cross: List[str] = []
        missing = 0
        for sidx in self.shots:
            sdir = shot_dir(self.dir, sidx)
            if frame_failed(sdir):
                self.skips["frame_failed_marker"] += 1
                continue
            specs = fflf_frame_specs(sdir, sidx, self.shot_desc[sidx])
            if specs:
                for spec in specs:
                    out.append(self._fflf_frame_row(sidx, spec))
                    cross.append(spec.image)
                continue
            frames, missing_cuts = keyframe_outputs(sdir, self.shot_desc[sidx])
            if not frames:
                if "multiref2v" not in (self.shot_para.get(sidx), self.run_para):
                    missing += 1
            elif missing_cuts:
                self.skips["keyframe_panels_incomplete"] += 1
            else:
                out.append(self._merged_frame_row(sidx, sdir, frames))
                cross.extend(frames)
        if missing:
            if missing == len(self.shots):
                self.skips["frames_not_generated"] += 1
            else:
                self.skips["frame_missing"] += missing
        return out, cross

    def _fflf_frame_row(self, sidx: str, spec: FrameSpec) -> Dict[str, Any]:
        paths, labels, _ = ordered_refs(self.resolver, spec.ref_paths, self.element_names, shot=sidx)
        return self._row(stage="image", scope="single", paradigm=self._label(sidx), token=spec.shot_token,
                         prompt=spec.text, model=self.run.image, dialogue=False, output_frames=[spec.image],
                         kf_inputs=frame_refs_by_kind(self.resolver, spec.ref_paths), elem_kind="frame",
                         elem_name=spec.name, extra=self._inputs_meta(paths, labels))

    def _merged_frame_row(self, sidx: str, sdir: str, frames: List[str]) -> Dict[str, Any]:
        desc = self.shot_desc[sidx]
        kf, paths, labels = keyframe_inputs(self.resolver, sdir, self.element_names)
        extra = self._inputs_meta(paths, labels)
        content_para = self._content_para(sidx)
        layout = grid_layout(sdir, desc) if content_para == "grid2v" else None
        if layout:
            extra["grid_rows"], extra["grid_cols"] = layout
        return self._row(stage="image", scope="single", paradigm=self._label(sidx), token=f"frame_{sidx}",
                         prompt=keyframe_prompt(desc, content_para), model=self.run.image, dialogue=False,
                         output_frames=frames, kf_inputs=kf, elem_kind="frame", elem_name=f"镜头{sidx}关键帧",
                         extra=extra)

    # ------------------------------------------------------------ video / episode

    def _video_and_episode(self, stages: Sequence[str]) -> List[Dict[str, Any]]:
        model = self.run.video
        out: List[Dict[str, Any]] = []
        incomplete = episode_incomplete(self.dir, self.shots, self.failures)
        want_video = "video" in stages
        if want_video and self.shots and all(r == "shot_video_missing" for r in self.failures.values()):
            self.skips["videos_not_generated"] += 1
            want_video = False
        report_prompts = self._report_prompts() if want_video else {}
        cross: List[Dict[str, str]] = []
        for sidx in self.shots:
            if self.failures[sidx]:
                if want_video:
                    self.skips[self.failures[sidx]] += 1
                continue
            video = os.path.join(shot_dir(self.dir, sidx), "video.mp4")
            cross.append({"shot_id": sidx, "url": self._media(video)})
            if want_video:
                out.append(self._video_row(sidx, video, model, report_prompts.get(sidx)))
        if want_video:
            if incomplete:
                self.skips["video_cross_incomplete_episode"] += 1
            elif len(cross) < 2:
                self.skips["video_cross_too_few_shots"] += 1
            elif len(cross) > MAX_CROSS_SHOT_VIDEOS:
                self.skips["video_cross_over_10_shots"] += 1
            else:
                out.append(self._row(stage="video", scope="cross", paradigm=self._label(), token="cross",
                                     prompt=VIDEO_CROSS_PROMPT, model=model, dialogue=self.dialogue,
                                     video=os.path.join(shot_dir(self.dir, cross[0]["shot_id"]), "video.mp4"),
                                     extra={"cross_shot_videos": cross}))
        if "episode" in stages:
            out += self._episode(model, incomplete)
        return out

    def _report_prompts(self) -> Dict[str, str]:
        """``final_report.json`` 里各镜头实际下发给视频模型的 prompt：{镜号: prompt}。"""
        report = read_json(os.path.join(self.dir, "final_report.json"))
        out: Dict[str, str] = {}
        for shot in (report.get("shots") if isinstance(report, Mapping) else None) or []:
            if isinstance(shot, Mapping) and isinstance(shot.get("video"), Mapping):
                prompt = shot["video"].get("actual_prompt")
                if isinstance(prompt, str):
                    out[str(shot.get("idx"))] = prompt
        return out

    def _video_row(self, sidx: str, video: str, model: str, report_prompt: Optional[str]) -> Dict[str, Any]:
        desc = self.shot_desc[sidx]
        index = self.index[sidx]
        refs = index.get("reference_frames") if isinstance(index.get("reference_frames"), list) else None
        anchored = self._anchored(index, desc, report_prompt, refs)
        if anchored is not None:
            prompt, inputs, labels = anchored
        else:
            prompt = video_prompt(desc, self._content_para(sidx))
            inputs, labels = self._video_inputs(sidx, desc, refs)
        extra = self._inputs_meta(inputs, labels)
        seconds = _clip_seconds(index)
        if seconds is not None:
            extra["duration_s"] = int(seconds) if float(seconds).is_integer() else seconds
        return self._row(stage="video", scope="single", paradigm=self._label(sidx), token=sidx, prompt=prompt,
                         model=model, dialogue=has_dialogue(desc), reference=inputs, video=video, extra=extra)

    def _video_inputs(self, sidx: str, desc: Mapping[str, Any],
                      refs: Optional[List[Any]]) -> Tuple[List[str], List[str]]:
        """喂给视频模型的输入图：``index.json`` 的 ``reference_frames`` 全部解析到时照用；缺
        ``index.json`` 或有解析不到的图时按产物推断（记 ``video_inputs_from_files``）。"""
        if refs is not None:
            paths, labels, complete = ordered_refs(self.resolver, refs, self.element_names, ctx="video")
            if complete:
                return paths, labels
            self.notes["video_inputs_from_files"] += 1
        found = video_inputs_fallback(self.resolver, shot_dir(self.dir, sidx), desc)
        return [r.path for r in found], [ref_label(r.rel, self.element_names, "video") for r in found]

    def _anchored(self, index: Mapping[str, Any], desc: Mapping[str, Any], report_prompt: Optional[str],
                  refs: Optional[List[Any]]) -> Optional[Tuple[str, List[str], List[str]]]:
        """参考图生视频且 prompt 带 ``<<<image_N>>>`` 锚点时，返回 (转写后的 prompt, 按锚点顺序的输入图, 标签)。

        prompt 取 ``final_report.json`` 记录的实际下发 prompt，没有时取 ``shot_description.json`` 里的
        ``_anchored_motion_desc``；输入图按 ``index.json`` 的 ``reference_frames`` 顺序，第 N 张对应
        ``[Image N]``。任一输入图解析不到就返回 None（改走不带锚点的写法），免得编号错位。
        """
        if index.get("mode") != "refimg2v" or not refs:
            return None
        text = report_prompt if has_image_anchor(report_prompt) else desc.get("_anchored_motion_desc")
        if not has_image_anchor(text):
            return None
        paths, labels, complete = ordered_refs(self.resolver, refs, self.element_names)
        if not complete:
            self.notes["anchored_prompt_input_missing"] += 1
            return None
        return anchored_prompt(str(text)), paths, labels

    def _episode(self, model: str, incomplete: bool) -> List[Dict[str, Any]]:
        final = os.path.join(self.dir, "final_video.mp4")
        if not os.path.isfile(final):
            self.skips["episode_video_missing"] += 1
        elif is_broken_video(final):
            self.skips["episode_video_broken"] += 1
        elif incomplete:
            self.skips["episode_incomplete"] += 1
        elif not self.script:
            self.skips[self._script_missing()] += 1
        else:
            return [self._row(stage="episode", scope="single", paradigm=self._label(), token="all",
                              prompt=self.script, model=model, dialogue=self.dialogue, video=final,
                              script=self.script)]
        return []
