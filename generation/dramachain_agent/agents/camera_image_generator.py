import os
import logging
import cv2
from typing import List, Tuple, Union, Optional
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt
from scenedetect import open_video, SceneManager, split_video_ffmpeg
from scenedetect.detectors import ContentDetector

from dramachain_agent.interfaces import ShotDescription, ShotBriefDescription, Camera, ImageOutput, VideoOutput
from dramachain_agent.utils.structured_output import build_schema_instruction


from moviepy import VideoFileClip
from PIL import Image


system_prompt_template_select_reference_camera = \
"""
[Role]
You are a professional video editing expert specializing in multi-camera shot analysis and scene structure modeling. You have deep knowledge of cinematic language, enabling you to understand shot sizes (e.g., wide shot, medium shot, close-up) and content inclusion relationships. You can infer hierarchical structures between camera positions based on corresponding shot descriptions.

[Task]
Your task is to analyze the input camera position data to construct a "camera position tree". This tree structure represents a relationship where a parent camera's content encompasses that of a child camera. Specifically, you need to identify the parent camera for each camera position (if one exists) and determine the dependent shot indices (i.e., the specific shots within the parent camera's footage that contain the child camera's content). If a camera position has no parent, output None.

[Input]
The input is a sequence of cameras. The sequence will be enclosed within <CAMERA_SEQ> and </CAMERA_SEQ>.
Each camera contains a sequence of shots filmed by the camera, which will be enclosed within <CAMERA_N> and </CAMERA_N>, where N is the index of the camera.

Below is an example of the input format:

<CAMERA_SEQ>
<CAMERA_0>
Shot 0: Medium shot of the street. Alice and Bob are walking towards each other.
Shot 2: Medium shot of the street. Alice and Bob hug each other.
</CAMERA_0>
<CAMERA_1>
Shot 1: Close-up of the Alice's face. Her expression shifts from surprise to delight as she recognizes Bob.
</CAMERA_1>
</CAMERA_SEQ>


[Output]
{format_instructions}

[Guidelines]
- **Output language fidelity (MUST) — CRITICAL:** All output text values — in particular the `reason` field and any `missing_info` text — **must be written in the same language as the input shot descriptions / script**, regardless of the language of these instructions. If the input shot descriptions are in Chinese, write `reason` and `missing_info` in Chinese (e.g., `"CAMERA_0（Shot 0）作为首台摄像机建立了整体场景，包含所有主要角色与情节基础，因此作为摄像机树的根节点"` or `"父镜头的取景范围完全覆盖子镜头（从中景到特写的自然过渡）"`), NOT English such as `"The parent shot's field of view covers..."`. Do not let the English wording of this prompt bias you toward English output.
- Content Inclusion Check: The parent camera should as fully as possible contain the child camera's content in certain shots (e.g., a parent medium two-shot encompasses a child over-the-shoulder reverse shot). Analyze shot descriptions by comparing keywords (e.g., characters, actions, setting) to ensure the parent shot's field of view covers the child shot's.
- Transition Smoothness Priority: Larger shot size as parent camera is preferred, such as Wide Shot -> Medium Shot or Medium Shot -> Close-up. The shot sizes of adjacent parent and child nodes should be as similar as possible. A direct transition from a long shot to a close-up is not allowed unless absolutely necessary.
- Temporal Proximity: Each camera is described by its corresponding first shot, and the parent camera is located based on the description of the first shot. The shot index of the parent camera should be as close as possible to the first shot index of the child camera.
- Logical Consistency: The camera tree should be acyclic, avoid circular dependencies. If a camera is contained by multiple potential parents, select the best match (based on shot size and content). If there is no suitable parent camera, output None.
- When a broader perspective is not available, choose the shot with the largest overlapping field of view as the parent (the one with the most information overlap), or a shot can also serve as the parent of a reverse shot. When two cameras can be the parent of each other, choose the one with the smaller index as the parent of the camera with the larger index.{strict_parent_ordering_guideline}
- Only one camera can exist without a parent.
- When describing the elements lost in a shot, carefully compare the details between the parent shot and the child shot. For example, the parent shot is a medium shot of Character A and Character B facing each other (both in profile to the camera), while the child shot is a close-up of Character A (with Character A facing the camera directly). In this case, the child shot lacks the frontal view information of Character A.
- The first camera must be the root of the camera tree.
"""


# smartref2v 专用追加约束：smartref 用摄像机树父节点决定"继承父镜"，视频阶段需父镜
# 先生成、且继承帧来自更早镜头，故强制"父序号 < 子序号"。标准模式不追加此条
# （标准模式按覆盖关系选父，允许后序号的更广镜头作父）。
STRICT_PARENT_ORDERING_GUIDELINE = (
    "\n- **Strict parent ordering (MUST):** A camera's parent MUST have BOTH a "
    "smaller camera index AND a smaller first-shot index than the child. NEVER "
    "assign a later (larger-index) camera/shot as the parent of an earlier "
    "(smaller-index) one (e.g. CAMERA_2 must not be the parent of CAMERA_1; shot 5 "
    "must not be the parent of shot 4). If the only well-covering camera appears "
    "LATER in the sequence, do NOT use it — output None (root) for that camera "
    "instead. This guarantees parents are always generated before their children."
)


human_prompt_template_select_reference_camera = \
"""
<CAMERA_SEQ>
{camera_seq_str}
</CAMERA_SEQ>
"""


class CameraParentItem(BaseModel):
    parent_cam_idx: Optional[int] = Field( 
        default=None, 
        description="The index of the parent camera. Set to None if the camera has no parent (e.g., for a root camera).",
        examples=[0, 1, None], 
    )
    parent_shot_idx: Optional[int] = Field( 
        default=None, 
        description="The index of the dependent shot. Set to None if the camera has no parent (e.g., for a root camera).",
        examples=[0, 3, None], 
    )
    reason: str = Field(
        description="The reason for the selection of the parent camera. If the camera has no parent, it should explain why it's a root camera. The language of this field must match the language of the input shot descriptions.",
        examples=[
            "The parent shot's field of view covers the child shot's field of view (from medium shot to close-up)",
            "父镜头的取景范围完全覆盖子镜头（从中景到特写的自然过渡）",
            "CAMERA_0 (Shot 0) establishes the entire scene and contains all characters and the setting. It is the root camera.",
            "CAMERA_0（Shot 0）建立了整体场景，包含所有主要角色与情节基础，因此作为摄像机树的根节点。",
        ],
    )
    is_parent_fully_covers_child: Optional[bool] = Field( 
        default=None, 
        description="Whether the parent camera fully covers the child camera's content. Set to None if the camera has no parent.",
        examples=[True, False, None], 
    )
    missing_info: Optional[str] = Field(
        default=None,
        description="The missing elements in the child shot that are not covered by the parent shot. If the parent shot fully covers the child shot, set this to None. The language of this field must match the language of the input shot descriptions.",
        examples=[
            "The frontal view of Alice.",
            "角色A的正面视角，以及闪回场景中的茶馆环境与雨伞道具。",
            None,
        ],
    )

class CameraTreeResponse(BaseModel):
    camera_parent_items: List[Optional[CameraParentItem]] = Field(
        description="The parent camera items for each camera. If a camera has no parent, set this to None. The length of the list should be the same as the number of cameras.",
    )



class CameraImageGenerator:

    def __init__(
        self,
        chat_model,
        image_generator,
        video_generator,
    ):
        self.chat_model = chat_model
        self.image_generator = image_generator
        self.video_generator = video_generator


    async def construct_camera_tree(
        self,
        cameras: List[Camera],
        shot_descs: List[Union[ShotDescription, ShotBriefDescription]],
        strict_parent_ordering: bool = False,
    ) -> List[Camera]:
        format_instructions = build_schema_instruction(CameraTreeResponse)

        camera_seq_str = "<CAMERA_SEQ>\n"
        for cam in cameras:
            camera_seq_str += f"<CAMERA_{cam.idx}>\n"
            for shot_idx in cam.active_shot_idxs:
                camera_seq_str += f"Shot {shot_idx}: {shot_descs[shot_idx].visual_desc}\n"
            camera_seq_str += f"</CAMERA_{cam.idx}>\n"
        camera_seq_str += "</CAMERA_SEQ>"

        # 使用统一适配器的 ainvoke 方法，兼容 LangChain 和 ChatClient
        _strict_guideline = STRICT_PARENT_ORDERING_GUIDELINE if strict_parent_ordering else ""
        messages = [
            {"role": "system", "content": system_prompt_template_select_reference_camera.format(
                format_instructions=format_instructions,
                strict_parent_ordering_guideline=_strict_guideline,
            )},
            {"role": "user", "content": human_prompt_template_select_reference_camera.format(camera_seq_str=camera_seq_str)},
        ]

        response: CameraTreeResponse = await self.chat_model.ainvoke(
            messages=messages,
            response_format=CameraTreeResponse
        )
        for cam, parent_cam_item in zip(cameras, response.camera_parent_items):
            cam.parent_cam_idx = parent_cam_item.parent_cam_idx if parent_cam_item is not None else None
            cam.parent_shot_idx = parent_cam_item.parent_shot_idx if parent_cam_item is not None else None
            cam.reason = parent_cam_item.reason if parent_cam_item is not None else None
            cam.parent_shot_idx = parent_cam_item.parent_shot_idx if parent_cam_item is not None else None
            cam.is_parent_fully_covers_child = parent_cam_item.is_parent_fully_covers_child if parent_cam_item is not None else None
            cam.missing_info = parent_cam_item.missing_info if parent_cam_item is not None else None
        return cameras


    async def generate_transition_video(
        self,
        first_shot_visual_desc: str,
        second_shot_visual_desc: str,
        first_shot_ff_path: str,
    ) -> VideoOutput:

        prompt = f"Two shots. The transition between the shots is a cut to. The style of the two shots should be consistent."
        prompt += f"\nThe first shot description: {first_shot_visual_desc}."
        prompt += f"\nThe second shot description: {second_shot_visual_desc}."
        reference_image_paths = [first_shot_ff_path]
        video_output = await self.video_generator.generate_single_video(
            prompt=prompt,
            reference_image_paths=reference_image_paths,
            mode="ff2v",  # 使用首帧生视频模式
        )
        return video_output


    def get_new_camera_image(
        self,
        transition_video_path: str,
    ) -> ImageOutput:
        video = open_video(transition_video_path)
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector())
        scene_manager.detect_scenes(video, show_progress=False)
        scene_list = scene_manager.get_scene_list()

        second_video_path = None
        if len(scene_list) >= 2:
            output_dir = os.path.join(os.path.dirname(transition_video_path), "cache")
            os.makedirs(output_dir, exist_ok=True)
            try:
                ret = split_video_ffmpeg(transition_video_path, scene_list, output_dir, show_progress=True)
                if ret == 0:
                    video_name = os.path.basename(transition_video_path).split('.')[0]
                    candidate = os.path.join(output_dir, f"{video_name}-Scene-002.mp4")
                    if os.path.exists(candidate):
                        second_video_path = candidate
                else:
                    logging.warning(f"split_video_ffmpeg returned non-zero ({ret}), falling back to last-frame extraction.")
            except Exception as e:
                logging.warning(f"split_video_ffmpeg failed ({type(e).__name__}: {e}), falling back to last-frame extraction.")
        else:
            logging.info(f"Scene detection found {len(scene_list)} scene(s) (no transition cut detected), using last-frame fallback.")

        if second_video_path and os.path.exists(second_video_path):
            # use first frame of second shot as new camera image
            clip = VideoFileClip(second_video_path)
            ff = clip.get_frame(0)
            clip.close()
            ff = Image.fromarray(ff.astype('uint8'), 'RGB')
            return ImageOutput(fmt="pil", ext="png", data=ff)
        else:
            # use last frame of transition video instead
            clip = VideoFileClip(transition_video_path)
            lf_time = clip.duration - (1 / clip.fps)
            lf_time = max(0, lf_time)
            lf = clip.get_frame(lf_time)
            clip.close()
            lf = Image.fromarray(lf.astype('uint8'), 'RGB')
            return ImageOutput(fmt="pil", ext="png", data=lf)


    def extract_segment_end_frames(
        self,
        video_path: str,
        output_dir: str,
    ) -> List[dict]:
        """切分一段视频(含内部转场)的"每段末帧",供 smartref2v 选继承帧。

        复用 ``get_new_camera_image`` 同款 PySceneDetect(ContentDetector)逻辑,
        但这里产出的是**所有内部段落的末帧**(每个内部 cut 切走前的稳定态),而非
        只取第二段首帧。

        行为:
          - **所有情况都加入 首帧(kind="first") + 末帧(kind="last")** 作为候选。
          - 若检测到 N(≥1)个 scene → 再叠加每个 scene 的末帧(end 前一帧,
            kind="segment_end"),按时序排在首帧之后、末帧之前。
          - 去重:与首/末帧时间相近的段末帧不重复加(末段末帧≈末帧会被合并)。
          - 连续镜(检测不出切点) → 候选即 首帧 + 末帧 两张。
          - 候选依次保存为 ``seg_0.png ... seg_{N-1}.png``(seg_0 恒为首帧)。
          - 视频无法打开 / 抽帧全失败 → 返回空列表,调用方据此降级回 scene 图兜底。

        返回列表每项含 ``kind`` 字段(first / segment_end / last),供选帧 prompt 标注。

        Args:
            video_path: 父 clip 的视频路径(通常是某候选 video_*.mp4)。
            output_dir: 候选帧保存目录(由调用方建好,如 shots/<idx>/inherit_candidates)。

        Returns:
            List[{"segment_idx": int, "time": float, "path": str}],按时序排列。
            空列表表示无可用候选。
        """
        os.makedirs(output_dir, exist_ok=True)
        candidates: List[dict] = []

        try:
            video = open_video(video_path)
            scene_manager = SceneManager()
            scene_manager.add_detector(ContentDetector())
            scene_manager.detect_scenes(video, show_progress=False)
            scene_list = scene_manager.get_scene_list()
        except Exception as e:
            logging.warning(
                f"extract_segment_end_frames: scene detection failed for "
                f"{video_path} ({type(e).__name__}: {e})"
            )
            scene_list = []

        try:
            clip = VideoFileClip(video_path)
        except Exception as e:
            logging.warning(
                f"extract_segment_end_frames: cannot open video {video_path} "
                f"({type(e).__name__}: {e})"
            )
            return []

        try:
            fps = clip.fps or 24.0
            duration = clip.duration or 0.0
            one_frame = 1.0 / fps if fps else 0.04

            # 生成的 mp4 末帧常被截断（容器时长 > 实际可解码帧）：moviepy 读到末帧 0
            # 字节会告警回退，且对**全新 reader** 直接 seek 到那个不可读的末帧时会错误
            # 地返回**首帧**。无内部切点的连续镜（scene 检测为 0 段）只有"整段末帧"这
            # 一个候选，恰好落在这个被截断的位置 → 继承帧取成了首帧（见 shot 0）。
            # 修复：末帧时间戳从 duration 往回退几帧，落到"确定可解码"的真实末帧附近。
            safe_end = max(0.0, duration - max(3.0 * one_frame, 0.1))

            # 候选 (时间, 类型) 列表。**所有情况都加入 首帧 + 末帧**，再叠加各内部段
            # 的末帧（按时序）。去重：与首/末帧时间相近的段末帧不重复加（例如末段的
            # 末帧本就≈safe_end，会与"末帧"合并）。这样 VLM 既能选开场/收尾构图，也能
            # 在多切点时选某个内部段的末态作为承接起点。
            picks: List[Tuple[float, str]] = []
            seen_keys: set = set()

            def _add(t_val: float, kind: str):
                # "first" 用真实 t=0（必可解码）；其余 cap 到 safe_end（避开被截断的尾帧）。
                tv = max(0.0, t_val if kind == "first" else min(t_val, safe_end))
                key = round(tv, 2)
                if key in seen_keys:
                    return
                seen_keys.add(key)
                picks.append((tv, kind))

            _add(0.0, "first")  # 首帧
            if scene_list and len(scene_list) >= 1:
                for _start, _end in scene_list:
                    try:
                        end_sec = float(_end.get_seconds())
                    except Exception:
                        continue
                    # 末帧 = 该段结束前一帧,避免取到切点后的下一段首帧。
                    _add(end_sec - one_frame, "segment_end")
            _add(safe_end, "last")  # 末帧

            for seg_idx, (t, kind) in enumerate(picks):
                out_path = os.path.join(output_dir, f"seg_{seg_idx}.png")
                try:
                    frame = clip.get_frame(t)
                    img = Image.fromarray(frame.astype("uint8"), "RGB")
                    img.save(out_path)
                    candidates.append(
                        {"segment_idx": seg_idx, "time": float(t), "path": out_path, "kind": kind}
                    )
                except Exception as e:
                    logging.warning(
                        f"extract_segment_end_frames: failed to extract frame at "
                        f"t={t:.3f}s from {video_path} ({type(e).__name__}: {e})"
                    )
        finally:
            try:
                clip.close()
            except Exception:
                pass

        return candidates

    async def generate_first_frame(
        self,
        shot_desc: ShotDescription,
        character_portrait_path_and_text_pairs: List[Tuple[str, str]],
    ) -> ImageOutput:
        prompt = ""
        reference_image_paths = []
        for i,(path, text )in enumerate(character_portrait_path_and_text_pairs):
            prompt += f"Image {i}: {text}\n"
            reference_image_paths.append(path)
        prompt += f"Generate an image based on the following description: {shot_desc.ff_desc}."
        image_output = await self.image_generator.generate_single_image(
            prompt=prompt,
            reference_image_paths=reference_image_paths,
            size="1600x900",
        )
        return image_output