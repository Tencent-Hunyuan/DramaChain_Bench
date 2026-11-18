"""Pydantic schemas + dataclasses for cross-task asset inheritance (multi-episode series).

This module defines:

1. **Manifest** (`InheritedAssetsManifest`): the declarative document that the web
   form serializes and writes to ``<new_task>/inherited_assets.json``. It is the
   single source of truth for the materialization layer.

2. **Materialization report** (`InheritedAssetsReport`): the structured runtime
   report written to ``inherit_report.json`` by ``materialize_inherited_assets``.

3. **Recommender I/O** (`AssetReuseRecommendRequest` / `AssetReuseRecommendation`):
   schemas for ``agents/asset_reuse_recommender.py``. The web form's step 2
   posts a request to ``/api/asset-pool/recommend``; the LLM returns a
   recommendation draft that the user reviews in step 3.

4. **Recap I/O** (`RecapRequest` / `RecapResponse`): schemas for
   ``agents/episode_recap_writer.py``.

"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# ─────────────────────────────────────────────────────────────────────
# 1. Manifest schema  →  inherited_assets.json
# ─────────────────────────────────────────────────────────────────────


class SourceTaskRef(BaseModel):
    """Reference to a historical task that this episode inherits from."""

    task_id: str = Field(description="Unique task identifier (e.g. ep01_a3f2b8c1)")
    task_name: str = Field(default="", description="Human-readable task name for UI display")
    working_dir: str = Field(
        description="Absolute or relative working_dir of the source task — used as fallback when task_id index lookup fails"
    )


class CharacterInherit(BaseModel):
    """One row in the manifest's characters[] list — describes how to inherit
    a single character from one of the source tasks.

    Two ``*_source_task_id`` fields are split apart because in multi-episode
    scenarios the user may want to keep ep01's portrait but use ep02's
    revised static-features text. Web defaults to binding them in lock-step.
    """

    source_name: str = Field(description="Original character name in the source task")
    rename_to: str | None = Field(
        default=None,
        description="If non-null, the character is renamed in the new task. Used to resolve same-name conflicts across multiple sources.",
    )

    portrait_source_task_id: str = Field(
        description="Which source task to take the character_portraits/ directory from"
    )
    static_features_source_task_id: str = Field(
        description="Which source task to take the static_features text from"
    )

    carry_static_features: bool = Field(
        default=True, description="Whether to inherit static_features text"
    )
    carry_portraits: bool = Field(
        default=True, description="Whether to inherit the character_portraits/<idx>_<name>/ directory"
    )

    static_features_override: str | None = Field(
        default=None,
        description='If non-null, this text is appended to the inherited static_features under a "本集修订" marker.',
    )
    regenerate_portrait: bool = Field(
        default=False,
        description="If true, do NOT hardlink the source portrait. Instead, dispatch to portrait_regenerator with the source portrait as a reference image and the merged static_features as the prompt. Used for static-feature evolution (新发型, 留胡子, etc.).",
    )

    @field_validator("rename_to", "static_features_override", mode="before")
    @classmethod
    def _empty_to_none(cls, v: Any) -> Any:
        # Web sometimes posts "" — coerce to None so downstream "if x is not None" checks behave correctly.
        if v == "":
            return None
        return v


class KeyElementInherit(BaseModel):
    source_task_id: str
    source_name: str = Field(description="Original key_element name (e.g. Element_TaiheHall_Banquet)")
    rename_to: str | None = Field(default=None)
    description_override: str | None = Field(
        default=None,
        description='场景/道具的「本集修订」：非空时追加到继承描述下的「本集修订」标记，并触发基于继承底图的重生成（仅状态/光照变化，保持几何身份）。对齐角色的 static_features_override。',
    )
    regenerate_scene: bool = Field(
        default=False,
        description="若 true：不直接复用继承图，而是以继承图为锚 + 合并后的描述重生成该场景/道具（状态/光照演变）。description_override 非空时自动视为 true。",
    )

    @field_validator("rename_to", "description_override", mode="before")
    @classmethod
    def _ke_empty_to_none(cls, v: Any) -> Any:
        if v == "":
            return None
        return v


class RefImageInherit(BaseModel):
    source_task_id: str
    source_index: int = Field(description="Which 0/1/2... slot in the source's script_reference_images/ directory")
    label_override: str | None = Field(
        default=None,
        description="Optional human-readable label that surfaces in the recap / form UI",
    )


class StyleInherit(BaseModel):
    source_task_id: str = Field(description="Which source task's .temp_config.yaml to copy the style block from")


class PreviousEpisodeRef(BaseModel):
    """Drives the recap writer.

    Note: ``source_task_id`` MUST appear in the manifest's top-level
    ``source_tasks`` list. This is enforced at materialization time.
    """

    source_task_id: str
    auto_recap_enabled: bool = Field(
        default=True,
        description="If false, materialization skips the recap agent — the user is expected to write recap manually in Tab A.",
    )
    user_override_recap: str | None = Field(
        default=None,
        description="Non-null bypasses the LLM entirely; this string is written verbatim to episode_recap.txt.",
    )


class InheritedAssetsManifest(BaseModel):
    """Top-level manifest. Lives at ``<task_working_dir>/inherited_assets.json``.

    This is the immutable declaration of "how this episode inherits from prior
    episodes". The materialization layer reads this once and produces the
    physical inheritance via hardlinks + JSON merging.

    Mutability rule: the manifest is treated as **immutable**
    after task creation, except for ``previous_episodes[*].user_override_recap``
    which can be edited via the recap Tab. Tampering detection (see
    pipelines/inherited_assets.py) compares the manifest's mtime to the
    ``.inherited_materialized`` marker.

    Multi-previous-episode support: the recap pipeline accepts multiple
    upstream episodes (``previous_episodes``) and concatenates their scripts /
    recaps / storyboards chronologically when building the new episode's
    recap. Most often used when the new episode's plot draws from several
    earlier arcs that didn't propagate through a single linear recap chain.
    """

    version: int = Field(default=1)

    source_tasks: list[SourceTaskRef] = Field(
        default_factory=list,
        description="All source tasks that any inherited asset references. Used for audit, broken-source detection.",
    )
    characters: list[CharacterInherit] = Field(default_factory=list)
    key_elements: list[KeyElementInherit] = Field(default_factory=list)
    script_reference_images: list[RefImageInherit] = Field(default_factory=list)
    style: StyleInherit | None = Field(default=None)

    # Legacy singular form — kept for backward compatibility with already-persisted
    # manifests. New code should write to ``previous_episodes`` (plural). The
    # ``_migrate_singular_previous_episode`` validator below ensures both fields
    # stay in sync after model_validate so downstream consumers can read either.
    previous_episode: PreviousEpisodeRef | None = Field(
        default=None,
        description="DEPRECATED — use ``previous_episodes`` (plural). Kept for "
                    "backward-compatibility with pre-multi-recap manifests. On "
                    "load, this field's value (if non-null) is migrated into "
                    "``previous_episodes[0]`` automatically.",
    )
    previous_episodes: list[PreviousEpisodeRef] = Field(
        default_factory=list,
        description="Ordered list of upstream episodes whose script + recap + "
                    "storyboard feed into THIS episode's recap LLM. Multi-select "
                    "is supported so the new episode can pull continuity from "
                    "several earlier arcs (e.g. a main-plot ep N-1 plus a "
                    "subplot ep N-3 whose foreshadowing pays off here). The "
                    "pipeline concatenates their content in list order. Each "
                    "entry's ``source_task_id`` MUST appear in the top-level "
                    "``source_tasks`` list — enforced at materialize time.",
    )

    @model_validator(mode="after")
    def _migrate_singular_previous_episode(self) -> "InheritedAssetsManifest":
        # Backward-compat shim: when an old manifest (only the singular field
        # populated) is loaded, mirror it into ``previous_episodes`` so the
        # rest of the pipeline can read just the plural field. If both are
        # set (newer manifests written by both old and new writers), the
        # plural form is authoritative; the singular is then re-synced to
        # the plural's first entry so any legacy reader still sees something.
        if self.previous_episodes:
            if self.previous_episode is None:
                self.previous_episode = self.previous_episodes[0]
        elif self.previous_episode is not None:
            self.previous_episodes = [self.previous_episode]
        return self


# ─────────────────────────────────────────────────────────────────────
# 2. Materialization report  →  inherit_report.json
# ─────────────────────────────────────────────────────────────────────


@dataclass
class MaterializedCharacter:
    name: str  # rename_to if set, else source_name
    source: str  # source task_id
    method: Literal["hardlink", "regenerate", "skipped"]
    regenerate_seconds: float = 0.0
    static_features_override: str | None = None
    reference_portrait_path: str | None = None
    error: str | None = None


@dataclass
class BrokenAssetRecord:
    type: str  # "portrait" | "static_features" | "key_element" | "ref_image" | "style"
    name: str
    reason: str


@dataclass
class RecapStatus:
    status: Literal["success", "failed", "user_override", "disabled", "pending"] = "pending"
    # Legacy single-source field — kept for backward-compatible display. When
    # multiple previous episodes feed into the recap, this is a comma-joined
    # human-readable string of their candidate_ids (first entry up front for
    # quick scanning). New code should prefer ``source_tasks`` (plural).
    source_task: str | None = None
    # Ordered list of source candidate_ids that contributed to this recap.
    # Length = number of ``previous_episodes`` selected at manifest write time.
    source_tasks: list[str] = field(default_factory=list)
    generated_at: str | None = None
    char_count: int = 0
    llm_tokens: dict[str, int] = field(default_factory=dict)
    covered_characters: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class InheritedAssetsReport:
    """Result of a single materialize_inherited_assets() invocation.

    When ``skipped=True``, no inherited_assets.json was found and the report
    is otherwise empty — the pipeline should treat the task as a normal
    independent episode.
    """

    skipped: bool = False
    materialize_seconds: float = 0.0
    portrait_regenerate_seconds: float = 0.0
    materialized_at: str = ""

    materialized_characters: list[MaterializedCharacter] = field(default_factory=list)
    regenerated_portrait_characters: list[str] = field(default_factory=list)
    materialized_key_elements: list[str] = field(default_factory=list)
    materialized_ref_images: int = 0
    style_inherited_from: str | None = None

    source_tasks: list[str] = field(default_factory=list)
    broken_sources: list[str] = field(default_factory=list)
    broken_assets: list[BrokenAssetRecord] = field(default_factory=list)

    recap: RecapStatus = field(default_factory=RecapStatus)


# ─────────────────────────────────────────────────────────────────────
# 3. Recommender I/O  (agents/asset_reuse_recommender.py)
# ─────────────────────────────────────────────────────────────────────


class CharacterInventoryItem(BaseModel):
    """Compact character description fed to the recommender."""

    name: str
    static_features: str = ""
    portrait_thumbnail_path: str | None = None  # Optional: path to a small thumbnail for VLM grounding


class KeyElementInventoryItem(BaseModel):
    name: str  # Element_TaiheHall_Banquet
    type: str = ""  # "scene" | "prop"
    description: str = ""
    slugline: str = ""


class RefImageInventoryItem(BaseModel):
    index: int
    label: str = ""


class SourceTaskInventory(BaseModel):
    """Inventory of one source task — what's available for inheritance.

    Built by the web layer from the source task's working_dir before calling
    the recommender agent.
    """

    task_id: str
    task_name: str = ""
    characters: list[CharacterInventoryItem] = Field(default_factory=list)
    key_elements: list[KeyElementInventoryItem] = Field(default_factory=list)
    script_reference_images: list[RefImageInventoryItem] = Field(default_factory=list)
    style_summary: str = ""
    language_summary: str = Field(
        default="",
        description="Source task's 台词语言 (config ``language``). Empty = 跟随剧本原文. "
                    "Surfaced so the new-episode form can lock 台词语言 to the inherited source.",
    )


class AssetReuseRecommendRequest(BaseModel):
    source_tasks_inventory: list[SourceTaskInventory]
    current_episode_script: str = Field(description="The new episode's screenplay text — primary basis for recommendations")
    previous_episode_recap: str | None = Field(default=None, description="If user has selected a previous_episode, its recap text helps the recommender judge continuity.")


class CharacterRec(BaseModel):
    source_name: str
    source_task_id: str
    recommended_carry: bool
    recommended_rename_to: str | None = None
    recommended_static_features_override: str | None = None
    recommended_regenerate_portrait: bool = False
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    reason: str = ""


class KeyElementRec(BaseModel):
    source_name: str
    source_task_id: str
    recommended_carry: bool
    recommended_rename_to: str | None = None
    recommended_description_override: str | None = None
    recommended_regenerate_scene: bool = False
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    reason: str = ""


class RefImageRec(BaseModel):
    source_task_id: str
    source_index: int
    recommended_carry: bool
    recommended_label_override: str | None = None
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    reason: str = ""


class StyleRec(BaseModel):
    recommended_source_task_id: str | None = None
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    reason: str = ""


class AssetReuseRecommendation(BaseModel):
    """The LLM's recommendation draft.

    The web frontend renders these per-item with their reasons; user edits
    them into the final ``InheritedAssetsManifest`` before submitting.
    """

    characters: list[CharacterRec] = Field(default_factory=list)
    key_elements: list[KeyElementRec] = Field(default_factory=list)
    script_reference_images: list[RefImageRec] = Field(default_factory=list)
    style: StyleRec = Field(default_factory=StyleRec)
    overall_reasoning: str = ""


# ─────────────────────────────────────────────────────────────────────
# 4. Recap I/O  (agents/episode_recap_writer.py)
# ─────────────────────────────────────────────────────────────────────


class RecapRequest(BaseModel):
    previous_storyboard_compressed: str = Field(description="Concatenated shots[*].{idx, visual_desc, audio_desc} from the previous episode's storyboard.json — keep tight.")
    previous_script_canonical: str = Field(description="The previous episode's screenplay text")
    previous_recap: str | None = Field(default=None, description="The previous episode's own episode_recap.txt — drives the chained accumulation across many episodes.")
    inherited_character_names: list[str] = Field(default_factory=list, description="Characters carried into this new episode — recap should highlight them.")
    target_length_chars: int = Field(default=300)


class RecapResponse(BaseModel):
    recap_text: str = Field(description="Tightly-written 200-400 character recap. No preamble, no metadata, just prose.")
    covered_characters: list[str] = Field(default_factory=list, description="Names of characters that appear in the recap text — used for downstream verification.")


__all__ = [
    "SourceTaskRef",
    "CharacterInherit",
    "KeyElementInherit",
    "RefImageInherit",
    "StyleInherit",
    "PreviousEpisodeRef",
    "InheritedAssetsManifest",
    "MaterializedCharacter",
    "BrokenAssetRecord",
    "RecapStatus",
    "InheritedAssetsReport",
    "CharacterInventoryItem",
    "KeyElementInventoryItem",
    "RefImageInventoryItem",
    "SourceTaskInventory",
    "AssetReuseRecommendRequest",
    "CharacterRec",
    "KeyElementRec",
    "RefImageRec",
    "StyleRec",
    "AssetReuseRecommendation",
    "RecapRequest",
    "RecapResponse",
]
