from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .internal_cut import InternalCut
    from .composite_grid_image import CompositeGridImageConfig


class ShotBriefDescription(BaseModel):
    idx: int = Field(
        description="The index of the shot in the sequence, starting from 0.",
        examples=[0, 1, 2],
    )
    is_last: bool = Field(
        description="Whether this is the last shot. If True, the story of the script has ended and no more shots will be planned after this one.",
        examples=[False, True],
    )

    # visual
    cam_idx: int = Field(
        description="The index of the camera in the scene.",
        examples=[0, 1, 2],
    )
    visual_desc: str = Field(
        description='''A vivid and detailed visual description of the shot that convey rich visual information through text. The character identifiers in the description must match those in the character list and be enclosed in angle brackets (e.g., <Alice>, <Bob>). All visible characters should be described.
        If there is a conversation, please write down the content of the conversation), when you meet some dialogue, you should write into the visual content description with :" " symbols and the character's features (eg. <SLING> (male, late 20s, Texan accent softened by military precision, confident and energetic.) says: "Gear retracted. Flaps transitioning. Flight path stable. You are clear to climb."). 
        ''',
        examples=[
            "An over-the-shoulder shot at eye level, positioned behind <Alice>. The foreground, including <Alice>'s shoulder and head, is softly blurred, directing focus onto <Bob>'s face. <Bob>'s subtle reactions—shifting from surprise to delight—are clearly visible. The supermarket background is gently blurred with cool fluorescent lighting.",
        ]
    )


    # audio
    audio_desc: str = Field(
        description="A detailed description of the audio in the shot. For shots with multiple dialogue lines, list each line sequentially using the [Speaker] format.",
        examples=[
            "[Sound Effect] Ambient sound (supermarket background noise, shopping cart wheels rolling)",
            "[Speaker] Alice (Happy): Hello, how are you?",
            "[Speaker] Alice (Angry): How could you do this?\n[Speaker] Bob (Defensive): I had no choice!\n[Speaker] Alice (Sad): I trusted you...",
            None,
        ],
    )

    # sound_effect: Optional[str] = Field(
    #     default=None,
    #     description="The sound effects used in the shot.",
    #     examples=[
    #         "Ambient sound (supermarket background noise, shopping cart wheels rolling)",
    #         None,
    #     ],
    # )
    # speaker: Optional[str] = Field(
    #     default=None,
    #     description="The speaker in the shot, if applicable. If there is no speaker, this field should be set to None.",
    #     examples=[
    #         "Alice",
    #         None,
    #     ],
    # )
    # is_speaker_lip_visible: Optional[bool] = Field(
    #     default=None,
    #     description="Indicates whether the speaker's lips are visible in the shot. If there is no speaker, this field should be set to None.",
    #     examples=[
    #         True,
    #         False,
    #         None,
    #     ],
    # )
    # line: Optional[str] = Field(
    #     default=None,
    #     description="The dialogue or monologue in the shot, if applicable. If there is a speaker, there must be a line. If there is no speaker, this field should be set to None.",
    #     examples=[
    #         "Hello, how are you?",
    #         None,
    #     ],
    # )
    # emotion: Optional[str] = Field(
    #     default=None,
    #     description="The emotion of the speaker when delivering the line, if applicable. If there is a speaker, there must be an emotion. If there is no speaker, this field should be set to None.",
    #     examples=[
    #         "Happy",
    #         None,
    #     ],
    # )

    def __str__(self):
        s = f"Shot {self.idx}:\n"
        s += f"Camera Index: {self.cam_idx}\n"
        s += f"Visual: {self.visual_desc}\n"
        if self.sound_effect is not None or self.speaker is not None:
            s += f"Audio:"
            if self.sound_effect is not None:
                s += f"[Sound Effect] {self.sound_effect}"
            if self.speaker is not None:
                s += f"[Speaker] {self.speaker} ({self.emotion}): {self.line}"
        return s


class ShotDescription(BaseModel):
    idx: int = Field(
        description="The index of the shot in the sequence, starting from 0."
    )
    is_last: bool = Field(
        description="Whether this is the last shot in the sequence. If True, no more shots will be planned after this one."
    )

    # visual
    cam_idx: int = Field(
        description="The index of the camera in the scene.",
        examples=[0, 1, 2],
    )
    visual_desc: str = Field(
        description='''A vivid and detailed visual description of the shot that convey rich visual information through text. The character identifiers in the description must match those in the character list and be enclosed in angle brackets (e.g., <Alice>, <Bob>).
        If there is a conversation, please write down the content of the conversation), when you meet some dialogue, you should write into the visual content description with :" " symbols and the character's features (eg. <SLING> (male, late 20s, Texan accent softened by military precision, confident and energetic.) says: "Gear retracted. Flaps transitioning. Flight path stable. You are clear to climb."). ''',
        examples=[
            "An over-the-shoulder shot at eye level, positioned behind <Alice>. The foreground, including <Alice>'s shoulder and head, is softly blurred, directing focus onto <Bob>'s face. <Bob>'s subtle reactions—shifting from surprise to delight—are clearly visible. The supermarket background is gently blurred with cool fluorescent lighting.",
        ]
    )
    variation_type: Literal["large", "medium", "small"] = Field(
        description="Indicates the degree of change in the shot's content.",
        examples=["large", "medium", "small"],
    )
    variation_reason: str = Field(
        description="The reason for the variation type of the shot.",
        examples=[
            "This is a transition shot where the content of the first frame and the last frame differs dramatically. So the variation type is large.",
            "Compared to the first frame, a new character appears in the last frame, and there are no significant changes in the composition. So the variation type is medium.",
            "Compared to the first frame, there are only minor changes in the composition. So the variation type is small.",
            "This shot only shows Alice speaking and the changes in her facial expressions, thus the variation type is small.",
        ],
    )

    ff_desc: Optional[str] = Field(
        default=None,
        description=(
            "The first frame description of the shot. "
            "Required (non-None) only for STANDARD mode (which generates ff2v / flf2v images). "
            "None for grid2v / keyframe2v / multiref2v modes — those advanced modes do NOT "
            "produce first-frame / last-frame images, so the LLM is no longer asked to fill it."
        ),
        examples=[
            "Medium shot of a supermarket aisle at eye level. Bob(a tall man wearing a blue shirt and jeans) is positioned on the right side of the frame, captured in profile and facing right, while Alice(a young woman with short hair, wearing a green dress) is on the left, shown pushing a shopping cart with her gaze lowered toward the ground. They are arranged in a front-to-back spatial relationship. Shelves line both sides of the frame, and cool-toned fluorescent lighting from above washes over the scene. The vibrant colors of product packaging contrast with the metallic gray of the shopping cart, all contained within a stable, horizontally balanced composition.",
            "Extreme long shot. Aerial view from hundreds of meters above the ground. The boundless golden desert resembles undulating frozen waves, occupying the vast majority of the frame. At the very center of the image, a tiny, solitary explorer appears only as a faint dark speck, dragging a long, lonely trail of footprints behind him, stretching all the way to the edge of the frame.",
            None,
        ]
    )
    ff_vis_char_idxs: List[int] = Field(
        default=[],
        description=(
            "STANDARD mode: indices of characters visible in the first frame. "
            "ADVANCED modes (grid2v / keyframe2v / multiref2v): no first frame exists, so this "
            "field is REPURPOSED as 'indices of every character visible anywhere in this shot' — "
            "the pipeline reads it to bundle character portrait reference images."
        ),
        examples=[
            [0, 1],
            [0],
            [],
        ],
    )
    lf_desc: Optional[str] = Field(
        default=None,
        description=(
            "The last frame description of the shot. "
            "Required (non-None) only for STANDARD mode (which generates ff2v / flf2v images). "
            "None for grid2v / keyframe2v / multiref2v modes."
        ),
    )
    lf_vis_char_idxs: List[int] = Field(
        default=[],
        description=(
            "The indices of the characters in the last frame. "
            "Empty list `[]` for grid2v / keyframe2v / multiref2v modes."
        ),
    )
    motion_desc: str = Field(
        description='''The motion description of the shot.
        If there is a conversation, please write down the content of the conversation), when you meet some dialogue, you should write into the visual content description with :" " symbols and the character's features (eg. SLING (male, late 20s, Texan accent softened by military precision, confident and energetic.) says: "Gear retracted. Flaps transitioning. Flight path stable. You are clear to climb."). If there is a narration, you should write into the visual content description with :" " symbols and the narration's features (eg. Narration: "Everything is looking good. "). ''',
    )

    # audio
    audio_desc: str = Field(
        description="A detailed description of the audio in the shot. For shots with multiple dialogue lines, list each line sequentially using the [Speaker] format.",
        examples=[
            "[Sound Effect] Ambient sound (supermarket background noise, shopping cart wheels rolling)",
            "[Speaker] Alice (Happy): Hello, how are you?",
            "[Speaker] Alice (Angry): How could you do this?\n[Speaker] Bob (Defensive): I had no choice!\n[Speaker] Alice (Sad): I trusted you...",
            None,
        ],
    )
    
    # Multi-panel grid configuration（路线 B keyframe2v 自动模式由 pipeline
    # generate_panel_frames_for_shot() 写入；不再支持用户手工提供）
    grid_config: Optional[dict] = Field(
        default=None,
        description="""Optional multi-panel grid configuration for this shot (route B / keyframe2v).

        路线 B 自动模式：当 ``internal_cuts`` 被 storyboard agent 强制 + pipeline
        生成 N 张独立关键帧后，pipeline 会在该字段写入：
        - grid_rows, grid_cols（仅作展示元数据，2 / 3 由 N 自动决定）
        - panels: 每格的 grid_row / grid_col / shot_idx / frame_type / panel_path / panel_prompt
        - panel_paths: N 个关键帧图相对路径
        - _strategy: "keyframe2v"

        视频阶段会读取该字段并打包为 CompositeGridImageConfig（路线 B 模式：
        composite_image_path=None + cropped_panel_paths=N 张关键帧）传给视频
        生成器
        （底层 video_mode=refimg2v：N 张独立 reference_image；pipeline 在
        prompt 中注入 Cut N → grid 位置的时序元数据）。

        NOTE: 若同一 shot 同时具备 internal_cuts + composite_grid_config，路线 A
        (grid2v 业务策略 / 单张合成图 + video_mode=refimg2v) 优先；若是路线 B
        keyframe2v 自动模式则走该字段。
        """
    )

    # ── 宫格合成图模式 ─────────────────────────────────────────────────────────
    internal_cuts: Optional[List[dict]] = Field(
        default=None,
        description="""Optional list of internal cuts (内部节拍) for composite grid image mode.

        When this field has ≥ 2 entries, the shot enters "composite grid" mode:
        1. Frame stage: GPT Image 2 generates a single composite contact-sheet image
           containing all cuts arranged in a grid (instead of generating first/last frames)
        2. Video stage: the composite image is used as refimg2v reference image

        Each entry is a serialized InternalCut dict with fields:
        - cut_idx: int         — 0-based index (displayed as 1-based in the composite image)
        - visual_desc: str     — visual description of this cut, used in image gen prompt
        - vis_char_idxs: list  — character indices visible in this cut
        - duration_hint: float — optional suggested duration in the final video
        - motion_desc: str     — optional motion description for video gen prompt
        - audio_desc: str      — optional audio description for video gen prompt

        Takes precedence over grid_config when both are present.
        Backward compatible: shots without this field use the existing ff2v/flf2v path.
        """,
    )

    composite_grid_config: Optional[dict] = Field(
        default=None,
        description="""Pipeline-populated composite grid metadata (do not set manually).

        After the frame stage generates the composite image, this field is filled with
        a serialized CompositeGridImageConfig dict, including:
        - composite_image_path: str  — path to the generated composite PNG
        - cropped_panel_paths: list  — paths to individually cropped panel PNGs
        - grid_rows / grid_cols     — actual grid dimensions used
        - cuts                      — the InternalCut list (same as internal_cuts but validated)

        Used by the video stage to locate the composite image for refimg2v generation.
        """,
    )

    # ── 多参考生视频 / 场景锚定（grid2v / keyframe2v）────────────────────────
    key_element_ids: List[str] = Field(
        default_factory=list,
        description="""Optional list of key-element identifiers referenced by this shot.

        Populated by the storyboard agent. Default `[]` when no scene/prop applies.

        - **multiref2v 路线**：可包含多个 element_ids（scenes + props）。Each entry
          must match an ``element_id`` in the task-level ``key_elements_registry.json``.
          Characters do NOT appear here — they are still tracked via
          ``ff_vis_char_idxs`` / ``lf_vis_char_idxs`` and the
          ``character_portraits_registry``. At video time, scenes-first then props,
          bundled with character portraits as the refimg2v reference set.

        - **grid2v / keyframe2v 路线**：仅含场景 (type='scene')。每个 shot 通常引用
          1 个 scene_id（最多 1 个，对应关键帧 prompt 顶部的
          ``Image1 is the scene where the story happens``）。pipeline 在关键帧 / 合成图
          生成时把对应场景图作为 ``reference_image_paths`` 的首位喂入，角色 portraits
          排在场景之后。

        - **standard 路线**：不使用此字段，固定为 `[]`。
        """,
    )
    # sound_effect: Optional[str] = Field(
    #     default=None,
    #     description="The sound effects used in the shot. For example, a door creaking or footsteps approaching.",
    # )
    # speaker: Optional[str] = Field(
    #     default=None,
    #     description="The speaker in the shot, if applicable. If there is no speaker, this field should be set to None.",
    # )
    # is_speaker_lip_visible: Optional[bool] = Field(
    #     default=None,
    #     description="Indicates whether the speaker's lips are visible in the shot. If there is no speaker, this field should be set to None.",
    # )
    # line: Optional[str] = Field(
    #     default=None,
    #     description="The dialogue or monologue in the shot, if applicable. If there is a speaker, there must be a line. If there is no speaker, this field should be set to None.",
    # )
    # emotion: Optional[str] = Field(
    #     default=None,
    #     description="The emotion of the speaker when delivering the line, if applicable. If there is a speaker, there must be an emotion. If there is no speaker, this field should be set to None.",
    # )
