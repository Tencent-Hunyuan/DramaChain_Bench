"""运行目录的发现与读取（只读）。

``--runs`` 给出的每个路径按下面的规则展开成若干运行目录：

- 运行目录：目录下有 ``shots/`` 或 ``storyboard.json``；
- 批次目录：目录下有 ``_batch_meta.json``，或者直接子目录里有运行目录。批次里的运行目录命名为
  ``<llm>-<image>-<video>__<script_id>``，三段是组件 YAML 去掉扩展名后的文件名；
- 其他目录：逐层向下找批次目录与运行目录，不进入以点开头的目录。

批次里以下划线开头的子目录不是某个模型组合的产物，一律跳过；其中 ``_shared__<script_id>``
（共享阶段目录）计入跳过原因 ``shared_stage_dir``。单独给出的运行目录若上一层有
``_batch_meta.json``，就归入那个批次。

组件名的拆分：有 ``_batch_meta.json`` 时按其中的组件文件名匹配；没有时（旧版本或手工拼的批次可能没有）
在整个批次内求一致的三段切分，切分不唯一时各运行的组件名取运行配置里的 ``init_args.model``，导出阶段
必须由调用方指定。
"""
from __future__ import annotations

import json
import os
import re
import urllib.parse
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import yaml

BATCH_META = "_batch_meta.json"
RUN_CONFIG = ".temp_config.yaml"
SHARED_PREFIX = "_shared__"
COMPONENTS = ("llm", "image", "video")
STAGES = ("storyboard", "image", "video", "episode")
# 运行目录里记录的媒体路径可能是生成时的绝对路径、相对启动目录的路径或 Windows 路径，按这些目录名在
# 本运行目录里重新定位
REF_ANCHORS = ("character_portraits/", "key_elements/", "shots/", "script_reference_images/")

_META_LIST_KEYS = {"llm": "llm_list", "image": "image_list", "video": "video_list"}
_CONFIG_SECTIONS = {"llm": "chat_model", "image": "image_generator", "video": "video_generator"}
_EPISODE_SUFFIX = re.compile(r"^(?P<drama>.+?)_ep(?P<ep>\d+)$", re.IGNORECASE)
_URL_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]+:")      # 单个字母加冒号是盘符，不算协议头
_DRIVE = re.compile(r"^/?[A-Za-z]:/")
# 求组件切分时最多深搜这么多个有多种切法的分支名，再多按切分不唯一处理
_MAX_AMBIGUOUS_HEADS = 400


class ExportInputError(ValueError):
    """``--runs`` 里的路径不存在或不是目录。"""


class UndecodableText(ValueError):
    """文本文件不是 UTF-8 编码。"""


# ---------------------------------------------------------------- 文件读取


def read_json(path: str) -> Any:
    """读 JSON 文件（允许 UTF-8 BOM）；文件不存在或内容损坏时返回 None。"""
    try:
        with open(path, encoding="utf-8-sig") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_text(path: str) -> str:
    """读 UTF-8 文本（允许 BOM）；文件不存在或读不了时返回空串，不是 UTF-8 时抛 ``UndecodableText``。"""
    try:
        with open(path, encoding="utf-8-sig") as f:
            return f.read()
    except UnicodeDecodeError as e:
        raise UndecodableText(path) from e
    except OSError:
        return ""


def read_simple_yaml(path: str) -> Optional[Dict[str, Any]]:
    """读 YAML 映射（``yaml.safe_load``）；文件不存在、读不了、不是合法 YAML 或顶层不是映射时返回 None。"""
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = yaml.safe_load(f)
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    return data if isinstance(data, dict) else None


def load_run_config(run_dir: str) -> Optional[Dict[str, Any]]:
    """读运行配置；文件缺失、读不了或读出来没有任何组件段（chat_model / image_generator /
    video_generator）时返回 None，按没有配置处理。"""
    config = read_simple_yaml(os.path.join(run_dir, RUN_CONFIG))
    if not config or not any(isinstance(config.get(s), dict) for s in _CONFIG_SECTIONS.values()):
        return None
    return config


# ---------------------------------------------------------------- 媒体路径


def normalize_ref(ref: Any) -> Optional[str]:
    """把一个媒体引用规整成 ``/`` 分隔的路径串；远端引用（带协议头的 URL、data URI）返回 None。

    ``file://`` URI 还原成本地路径；反斜杠一律当作路径分隔符。
    """
    if not isinstance(ref, str) or not ref.strip():
        return None
    text = ref.strip()
    if text[:7].lower() == "file://":
        parts = urllib.parse.urlsplit(text)
        if parts.netloc.lower() not in ("", "localhost"):
            return None
        text = urllib.parse.unquote(parts.path)
    elif _URL_SCHEME.match(text):
        return None
    return text.replace("\\", "/")


def is_absolute_ref(norm: str) -> bool:
    """规整后的路径是否为绝对路径（含 ``C:/…`` 这样带盘符的 Windows 路径）。"""
    return norm.startswith("/") or bool(_DRIVE.match(norm))


def last_anchor(norm: str, anchor: str) -> int:
    """锚点在路径里最后一次作为完整目录名出现的位置（开头或紧跟 ``/``）；没有返回 -1。"""
    i = norm.rfind("/" + anchor)
    if i >= 0:
        return i + 1
    return 0 if norm.startswith(anchor) else -1


@dataclass(frozen=True)
class Ref:
    """解析到的本地媒体：``path`` 为绝对路径；``rel`` 为相对运行目录的 ``/`` 分隔路径，文件不在运行
    目录里时为 ``/`` 分隔的绝对路径。"""

    path: str
    rel: str


class RefResolver:
    """在一个运行目录里解析媒体引用。

    依次尝试：相对运行目录 → 按锚点（``REF_ANCHORS``，取最后一次出现）换算到本运行目录下的同名文件，
    对绝对路径、相对启动目录的路径与带盘符的 Windows 路径都适用 → 引用本身指向的文件。结果按原始
    引用缓存，每个引用只解析一次；解析不到的引用在 ``unresolved`` 里按不同引用计数。
    """

    def __init__(self, run_dir: str):
        self.run_dir = os.path.abspath(run_dir)
        self.unresolved = 0
        self._cache: Dict[str, Optional[Ref]] = {}

    def resolve(self, raw: Any) -> Optional[Ref]:
        key = raw if isinstance(raw, str) else repr(raw)
        if key not in self._cache:
            found = self._find(raw)
            if found is None:
                self.unresolved += 1
            self._cache[key] = found
        return self._cache[key]

    def local(self, path: str) -> Ref:
        """已知存在的本地文件对应的 ``Ref``。"""
        ap = os.path.abspath(path)
        rel = os.path.relpath(ap, self.run_dir)
        inside = rel != os.pardir and not rel.startswith(os.pardir + os.sep)
        return Ref(path=ap, rel=(rel if inside else ap).replace(os.sep, "/"))

    def _find(self, raw: Any) -> Optional[Ref]:
        norm = normalize_ref(raw)
        if norm is None:
            return None
        candidates = [] if is_absolute_ref(norm) else [os.path.join(self.run_dir, *norm.split("/"))]
        for anchor in REF_ANCHORS:
            i = last_anchor(norm, anchor)
            if i >= 0:
                candidates.append(os.path.join(self.run_dir, *norm[i:].split("/")))
        candidates.append(norm)
        for cand in candidates:
            if os.path.isfile(cand):
                return self.local(cand)
        return None


# ---------------------------------------------------------------- 运行目录内


def is_run_dir(path: str) -> bool:
    """是否为单个运行目录（有 ``shots/`` 或 ``storyboard.json``）。"""
    return os.path.isdir(os.path.join(path, "shots")) or os.path.isfile(os.path.join(path, "storyboard.json"))


def shot_indices(run_dir: str) -> List[str]:
    """``shots/`` 下名字为纯数字的镜头目录，按数值排序；其他目录（编辑缓存等）不是镜头。"""
    root = os.path.join(run_dir, "shots")
    try:
        names = [n for n in os.listdir(root) if n.isdigit() and os.path.isdir(os.path.join(root, n))]
    except OSError:
        return []
    return sorted(names, key=int)


def shot_dir(run_dir: str, sidx: str) -> str:
    return os.path.join(run_dir, "shots", str(sidx))


# ---------------------------------------------------------------- 批次与运行目录


@dataclass
class RunInfo:
    """一个运行目录：组件名、剧本 id、运行配置与所属批次的元信息。"""

    path: str
    name: str
    script_id: str
    llm: str = "unknown"
    image: str = "unknown"
    video: str = "unknown"
    meta: Optional[Dict[str, Any]] = field(default=None, repr=False)
    config: Optional[Dict[str, Any]] = field(default=None, repr=False)
    models_from_config: bool = False


@dataclass
class BatchInfo:
    """一个批次；``path`` 为 None 时是一组没有批次上下文、单独给出的运行目录。

    ``counts`` 是各组件在批次里有几种取值，用来推断导出阶段，``source`` 说明取自哪里；分支目录名切不出
    唯一的组件时 ``counts`` 为 None，原因写在 ``issue``。
    """

    path: Optional[str]
    meta: Optional[Dict[str, Any]]
    runs: List[RunInfo] = field(default_factory=list)
    counts: Optional[Dict[str, int]] = None
    source: str = ""
    issue: str = ""


def meta_stems(meta: Optional[Dict[str, Any]], component: str) -> List[str]:
    """``_batch_meta.json`` 里某个组件列表的文件名（去扩展名），与分支目录名里的写法一致。"""
    if not isinstance(meta, dict):
        return []
    vals = meta.get(_META_LIST_KEYS[component])
    if isinstance(vals, str):
        vals = [vals]
    if not isinstance(vals, list):
        return []
    return [os.path.splitext(os.path.basename(str(v).replace("\\", "/")))[0] for v in vals if v]


def split_script(name: str) -> Tuple[str, str]:
    """分支目录名在第一个 ``__`` 处切成 (组件段, 剧本 id)；没有 ``__`` 时组件段为空、整个名字是剧本 id。"""
    head, sep, script_id = name.partition("__")
    return (head, script_id) if sep and head and script_id else ("", name)


def three_way_splits(head: str) -> List[Tuple[str, str, str]]:
    """组件段在 ``-`` 处切成 (llm, image, video) 的全部切法，每段非空。"""
    parts = head.split("-")
    out = []
    for a in range(1, len(parts) - 1):
        for b in range(a + 1, len(parts)):
            triple = ("-".join(parts[:a]), "-".join(parts[a:b]), "-".join(parts[b:]))
            if all(triple):
                out.append(triple)
    return out


def parse_with_meta(name: str, meta: Optional[Dict[str, Any]]) -> Optional[Tuple[str, str, str, str]]:
    """按批次元信息里的组件文件名做最长前缀匹配，返回 (llm, image, video, script_id)；匹配不上返回 None。"""
    best: Optional[Tuple[str, str, str, str]] = None
    best_len = 0
    for llm in meta_stems(meta, "llm"):
        for image in meta_stems(meta, "image"):
            for video in meta_stems(meta, "video"):
                prefix = f"{llm}-{image}-{video}__"
                if best_len < len(prefix) < len(name) and name.startswith(prefix):
                    best, best_len = (llm, image, video, name[len(prefix):]), len(prefix)
    return best


def split_episode(script_id: str) -> Tuple[str, int]:
    """剧本 id 末尾的 ``_ep<N>`` 表示集号：返回 (剧 id, 集号)，没有这个后缀时集号为 1。"""
    m = _EPISODE_SUFFIX.match(script_id or "")
    if m:
        return m.group("drama"), int(m.group("ep"))
    return script_id, 1


def config_model(config: Optional[Mapping[str, Any]], component: str) -> str:
    """运行配置里某个组件的 ``init_args.model``；没有时返回空串。"""
    section = (config or {}).get(_CONFIG_SECTIONS[component])
    args = section.get("init_args") if isinstance(section, dict) else None
    model = args.get("model") if isinstance(args, dict) else None
    return str(model) if model not in (None, "") else ""


def config_fingerprint(config: Optional[Mapping[str, Any]]) -> Optional[Tuple[str, str, str]]:
    """三个组件配置段的规范化文本；同一个组件 YAML 在同一批次的各运行里写出的配置段相同。"""
    if config is None:
        return None
    return tuple(json.dumps(config.get(_CONFIG_SECTIONS[c]), sort_keys=True, ensure_ascii=False, default=str)
                 for c in COMPONENTS)  # type: ignore[return-value]


def solve_branch_names(heads: Iterable[str], fingerprints: Mapping[str, Tuple[str, str, str]]
                       ) -> Optional[List[Dict[str, Tuple[str, str, str]]]]:
    """为一个批次的全部组件段求整体一致的三段切分，最多返回两个解；搜索规模超限时返回 None。

    一致指：切出的三组组件名恰好组成笛卡尔积（批量运行对每个剧本跑全部组合），并且同一组件名在带运行
    配置的分支里对应同一份组件配置段。返回两个解说明切分不唯一。
    """
    options = {h: three_way_splits(h) for h in set(heads)}
    if any(not opts for opts in options.values()):
        return []
    total = len(options)
    used: List[Counter] = [Counter(), Counter(), Counter()]
    seen: List[Dict[str, List[Any]]] = [{}, {}, {}]        # 组件名 → [配置段, 引用次数]
    assign: Dict[str, Tuple[str, str, str]] = {}
    solutions: List[Dict[str, Tuple[str, str, str]]] = []

    def fits(triple: Tuple[str, str, str], fp: Optional[Tuple[str, str, str]]) -> bool:
        return fp is None or all(triple[c] not in seen[c] or seen[c][triple[c]][0] == fp[c] for c in range(3))

    def push(triple: Tuple[str, str, str], fp: Optional[Tuple[str, str, str]]) -> None:
        for c in range(3):
            used[c][triple[c]] += 1
            if fp is not None:
                seen[c].setdefault(triple[c], [fp[c], 0])[1] += 1

    def pop(triple: Tuple[str, str, str], fp: Optional[Tuple[str, str, str]]) -> None:
        for c in range(3):
            used[c][triple[c]] -= 1
            if not used[c][triple[c]]:
                del used[c][triple[c]]
            if fp is not None:
                seen[c][triple[c]][1] -= 1
                if not seen[c][triple[c]][1]:
                    del seen[c][triple[c]]

    def size() -> int:
        return len(used[0]) * len(used[1]) * len(used[2])

    for head in sorted(h for h, opts in options.items() if len(opts) == 1):
        triple, fp = options[head][0], fingerprints.get(head)
        if not fits(triple, fp):
            return []
        push(triple, fp)
        assign[head] = triple
    pending = sorted((h for h, opts in options.items() if len(opts) > 1), key=lambda h: (len(options[h]), h))
    if len(pending) > _MAX_AMBIGUOUS_HEADS:
        return None

    def search(k: int) -> None:
        if len(solutions) > 1 or size() > total:
            return
        if k == len(pending):
            if size() == total:
                solutions.append(dict(assign))
            return
        head = pending[k]
        fp = fingerprints.get(head)
        for triple in options[head]:
            if fits(triple, fp):
                push(triple, fp)
                assign[head] = triple
                search(k + 1)
                del assign[head]
                pop(triple, fp)

    search(0)
    return solutions


def _names_from_config(run: RunInfo, splits: List[Tuple[str, str, str]]) -> None:
    """组件名取运行配置的 ``init_args.model``；配置里没有的组件退回唯一的目录名切分，再不行记 unknown。"""
    single = splits[0] if len(splits) == 1 else ("", "", "")
    names = [config_model(run.config, c) or single[k] or "unknown" for k, c in enumerate(COMPONENTS)]
    run.llm, run.image, run.video = names
    run.models_from_config = True


def _branch_names(batch_dir: str) -> List[str]:
    try:
        names = os.listdir(batch_dir)
    except OSError:
        return []
    return sorted(n for n in names if "__" in n and not n.startswith(("_", "."))
                  and os.path.isdir(os.path.join(batch_dir, n)))


def assign_components(batch: BatchInfo) -> None:
    """给批次里的每个运行填组件名与剧本 id，并统计各组件的取值个数（见模块说明）。"""
    if batch.meta is not None:
        batch.counts = {c: len(set(meta_stems(batch.meta, c))) for c in COMPONENTS}
        batch.source = BATCH_META
        for run in batch.runs:
            parsed = parse_with_meta(run.name, batch.meta)
            if parsed:
                run.llm, run.image, run.video, run.script_id = parsed
            else:
                _assign_alone(run)
        return
    if batch.path is None:
        for run in batch.runs:
            _assign_alone(run)
        return
    heads = {name: split_script(name)[0] for name in _branch_names(batch.path)}
    heads = {name: head for name, head in heads.items() if head}
    by_name = {run.name: run for run in batch.runs}
    fingerprints: Dict[str, Tuple[str, str, str]] = {}
    for name, head in sorted(heads.items()):
        fp = config_fingerprint(by_name[name].config) if name in by_name else None
        if fp is not None:
            fingerprints.setdefault(head, fp)
    options = {head: three_way_splits(head) for head in heads.values()}
    solutions: Optional[List[Dict[str, Tuple[str, str, str]]]] = None
    if options and all(len(opts) == 1 for opts in options.values()):
        # 每个名字只有一种切法时不需要笛卡尔积核对（缺了个别分支目录也照样可用）
        solutions = [{head: opts[0] for head, opts in options.items()}]
    elif options:
        solutions = solve_branch_names(list(options), fingerprints)
    if solutions is not None and len(solutions) == 1:
        solution = solutions[0]
        batch.counts = {c: len({t[k] for t in solution.values()}) for k, c in enumerate(COMPONENTS)}
        batch.source = "branch directory names"
        for run in batch.runs:
            head, script_id = split_script(run.name)
            run.script_id = script_id
            if head in solution:
                run.llm, run.image, run.video = solution[head]
            else:
                _names_from_config(run, three_way_splits(head))
        return
    batch.counts = None
    if not heads:
        batch.issue = "branch directory names do not follow <llm>-<image>-<video>__<script_id>"
    elif solutions is None:
        batch.issue = "too many branch directory names to split into components"
    elif solutions:
        batch.issue = "branch directory names split into components in more than one way"
    else:
        batch.issue = "branch directory names do not split into a consistent set of components"
    for run in batch.runs:
        head, script_id = split_script(run.name)
        run.script_id = script_id
        _names_from_config(run, three_way_splits(head))
    if not heads and batch.runs and all(run.config is not None for run in batch.runs):
        batch.counts = {c: len({getattr(run, c) for run in batch.runs}) for c in COMPONENTS}
        batch.source, batch.issue = "run configurations", ""


def _assign_alone(run: RunInfo) -> None:
    """没有批次信息可依的运行：组件段只有一种切法时直接用，否则取运行配置里的模型名。"""
    head, script_id = split_script(run.name)
    run.script_id = script_id
    splits = three_way_splits(head)
    if len(splits) == 1:
        run.llm, run.image, run.video = splits[0]
    else:
        _names_from_config(run, splits)


def load_batch_meta(batch_dir: str) -> Optional[Dict[str, Any]]:
    meta = read_json(os.path.join(batch_dir, BATCH_META))
    return meta if isinstance(meta, dict) else None


def discover(paths: Iterable[str], skips: Counter) -> List[BatchInfo]:
    """把输入路径展开成批次列表（规则见模块说明）。同一运行目录只收一次，顺序按路径排序后确定。"""
    found: Dict[Optional[str], BatchInfo] = {}
    seen_runs: set = set()
    visited: set = set()

    def add_run(run_dir: str, batch_path: Optional[str], meta: Optional[Dict[str, Any]]) -> None:
        real = os.path.realpath(run_dir)
        if real in seen_runs:
            return
        seen_runs.add(real)
        batch = found.get(batch_path)
        if batch is None:
            batch = found[batch_path] = BatchInfo(path=batch_path, meta=meta)
        run_dir = os.path.abspath(run_dir)
        name = os.path.basename(run_dir)
        batch.runs.append(RunInfo(path=run_dir, name=name, script_id=name, meta=meta,
                                  config=load_run_config(run_dir)))

    def subdirs(path: str) -> List[str]:
        try:
            names = sorted(os.listdir(path))
        except OSError:
            return []
        return [n for n in names if os.path.isdir(os.path.join(path, n))]

    def visit_batch(batch_dir: str) -> None:
        meta = load_batch_meta(batch_dir)
        for name in subdirs(batch_dir):
            child = os.path.join(batch_dir, name)
            if name.startswith(SHARED_PREFIX):
                skips["shared_stage_dir"] += 1
            elif not name.startswith(("_", ".")) and is_run_dir(child):
                add_run(child, batch_dir, meta)

    def visit(path: str) -> None:
        real = os.path.realpath(path)
        if real in visited:
            return
        visited.add(real)
        if os.path.basename(path).startswith(SHARED_PREFIX):
            skips["shared_stage_dir"] += 1
            return
        if is_run_dir(path):
            parent = os.path.dirname(path)
            meta = load_batch_meta(parent)
            add_run(path, parent if meta is not None else None, meta)
            return
        children = subdirs(path)
        if os.path.isfile(os.path.join(path, BATCH_META)) or any(
                not n.startswith(("_", ".")) and is_run_dir(os.path.join(path, n)) for n in children):
            visit_batch(path)
            return
        for name in children:
            if not name.startswith("."):
                visit(os.path.join(path, name))

    for raw in paths:
        path = os.path.abspath(os.path.expanduser(str(raw)))
        if not os.path.isdir(path):
            raise ExportInputError(f"not a directory: {raw}")
        visit(path)

    batches = sorted(found.values(), key=lambda b: (b.path is None, b.path or ""))
    for batch in batches:
        batch.runs.sort(key=lambda r: r.path)
        assign_components(batch)
    return batches


def infer_stages(batch: BatchInfo) -> Tuple[Optional[Tuple[str, ...]], str]:
    """按批次里第一个可变的组件决定导出哪些阶段，返回 (阶段, 依据说明)；推断不了时阶段为 None。

    LLM 可变 → storyboard；否则图像可变 → image；否则视频可变 → video + episode；三者都固定或
    没有批次上下文 → 全部阶段。可变与否看 ``_batch_meta.json`` 的组件列表，没有元信息时看整批分支
    目录名切分出的组件取值；切分不唯一时推断不了。
    """
    if batch.path is None:
        return STAGES, "no batch context"
    if batch.counts is None:
        return None, batch.issue
    source = batch.source
    if batch.counts["llm"] > 1:
        return ("storyboard",), f"LLM varies ({source})"
    if batch.counts["image"] > 1:
        return ("image",), f"image model varies ({source})"
    if batch.counts["video"] > 1:
        return ("video", "episode"), f"video model varies ({source})"
    return STAGES, f"no component varies ({source})"
