from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Union, Dict
from PIL import Image




class CharacterInScene(BaseModel):
    idx: int = Field(
        description="The index of the character in the scene, starting from 0",
    )
    identifier_in_scene: str = Field(
        description="The identifier for the character in this specific scene, which may differ from the base identifier",
        examples=["Alice", "Bob the Builder"],
    )
    is_visible: bool = Field(
        description="Indicates whether the character is visible in this scene",
        examples=[True, False],
    )
    static_features: Optional[str] = Field(
        default="",
        description="The static features of the character in this specific scene, including facial features, body shape, AND clothing/accessories — i.e. all visual attributes that are treated as relatively stable across scenes. If the character is not visible, this field should be an empty string.",
        examples=[
            "Alice has long blonde hair and blue eyes, slender build, wearing a red scarf and a black leather jacket.",
            "Bob the Builder is a middle-aged man with a sturdy build, dressed in a yellow hard hat and blue work overalls.",
        ]
    )
    dynamic_features: Optional[str] = Field(
        default="",
        description="The dynamic features of the character in this specific scene — limited to actions, posture, and items the character is actively holding or interacting with (anything that genuinely changes from scene to scene). Clothing and accessories DO NOT belong here; they are part of static_features. If not mentioned or the character is not visible, this field should be an empty string.",
        examples=[
            "Standing with hands in pockets, head slightly lowered in thought.",
            "Holding a steaming coffee mug, leaning against the window.",
        ]
    )
    speaker_alias: Optional[str] = Field(
        default="",
        description=(
            "A SHORT, stable Chinese/native visual reference phrase (代称) for "
            "this character, used VERBATIM as the speaker reference in every "
            "`[Speaker]` line and as the voicestyle `character` field across ALL "
            "shots. Compose it ONLY from this character's PERMANENT visual "
            "attributes (signature clothing / silhouette / build / age band) — "
            "e.g. '身着深色锦袍、头戴冠冕的高大男子' or '穿浅灰T恤的年轻女子'. "
            "It MUST be identity-distinguishing yet completely STABLE: NEVER "
            "include any transient / scene-specific state such as injuries, "
            "scratches, blood, dirt, tears, sweat, posture, facial expression, "
            "or items the character is momentarily holding. Keep it to a single "
            "concise noun phrase (≤ 30 characters preferred). Same language as "
            "the script. Empty string only when the character never speaks."
        ),
        examples=[
            "身着深色锦袍、头戴冠冕的高大男子",
            "穿浅灰T恤、扎马尾的年轻女子",
            "the middle-aged man in a yellow hard hat and blue overalls",
        ],
    )
    voice_style: Optional[str] = Field(
        default="",
        description=(
            "A compact, comma-separated English descriptor of the character's "
            "speaking VOICE timbre (NOT what they say), inferred from the "
            "character's age / gender / build / temperament implied by the "
            "script. Used downstream to condition audio-capable video models. "
            "Compose it from these axes, in this order, omitting any axis that "
            "does not apply: gender (e.g. 'male voice' / 'female voice'), age "
            "band (e.g. 'child voice' / 'young adult voice' / 'middle-aged "
            "voice' / 'elderly voice'), pitch (e.g. 'low pitch' / 'medium-low "
            "pitch' / 'high pitch'), timbre (e.g. 'warm timbre' / 'bright "
            "timbre' / 'cold timbre'), weight (e.g. 'thin voice' / 'medium "
            "voice' / 'heavy voice'), breathiness ('breathy voice' / 'clear "
            "voice'), raspiness ('slightly raspy voice' / 'smooth voice'), "
            "nasality ('nasal' / 'no nasal'), and articulation ('relaxed "
            "articulation' / 'crisp articulation'). Keep it to one line. "
            "Empty string only when the character is not visible / never speaks."
        ),
        examples=[
            "male voice, young adult voice, medium-low pitch, warm timbre, medium voice, breathy voice, slightly raspy voice, no nasal, relaxed articulation",
            "female voice, middle-aged voice, medium pitch, cold timbre, medium voice, clear voice, smooth voice, no nasal, crisp articulation",
        ],
    )

    @field_validator("static_features", "dynamic_features", "voice_style", "speaker_alias", mode="before")
    @classmethod
    def coerce_none_to_empty_string(cls, v):
        """Ensure None values from LLM responses are converted to empty strings."""
        if v is None:
            return ""
        return v

    def __str__(self):
        # Alice[visible]
        # static features: Alice has long blonde hair and blue eyes, and is of slender build.
        # dynamic features: Wearing a red scarf and a black leather jacket

        s = f"{self.identifier_in_scene}"
        s += "[visible]" if self.is_visible else "[not visible]"
        s += "\n"
        s += f"static features: {self.static_features}\n"
        s += f"dynamic features: {self.dynamic_features}\n"
        if self.speaker_alias:
            s += f"speaker alias (代称 — use VERBATIM in [Speaker] lines): {self.speaker_alias}\n"
        if self.voice_style:
            s += f"voice style: {self.voice_style}\n"

        return s



class CharacterInEvent(BaseModel):
    index: int = Field(
        description="The index of the character in the event, starting from 0",
    )
    identifier_in_event: str = Field(
        description="The unique identifier for the character in the event",
        examples=["Alice", "Bob the Builder"],
    )

    active_scenes: Dict[int, str] = Field(
        description="A dictionary mapping scene indices to their identifiers in specific scenes.",
        examples=[
            {0: "Alice", 2: "Alice in Wonderland", 5: "Alice"},
            {1: "Bob the Builder", 3: "Bob", 4: "Bob"},
        ]
    )

    static_features: str = Field(
        description="The static features of the character in the event, including facial features, body shape, AND clothing/accessories — all visual attributes treated as relatively stable across scenes.",
        examples=[
            "Alice has long blonde hair and blue eyes, slender build, often wearing casual comfortable clothing in soft colors.",
            "Bob the Builder is a middle-aged man with a sturdy build, dressed in a yellow hard hat and blue work overalls.",
        ]
    )



class CharacterInNovel(BaseModel):
    index: int = Field(
        description="The index of the character in the novel, starting from 0",
    )
    identifier_in_novel: str = Field(
        description="The unique identifier for the character in the novel",
        examples=["Alice", "Bob the Builder"],
    )

    active_events: Dict[int, str] = Field(
        description="A dictionary mapping event indices to their identifiers in specific events.",
        examples=[
            {0: "Alice", 2: "Alice in Wonderland", 5: "Alice"},
            {1: "Bob the Builder", 3: "Bob", 4: "Bob"},
        ]
    )

    static_features: str = Field(
        description="The static features of the character in the novel, including facial features, body shape, AND clothing/accessories — all visual attributes treated as relatively stable across scenes.",
        examples=[
            "Alice has long blonde hair and blue eyes, slender build, often wearing casual comfortable clothing in soft colors.",
            "Bob the Builder is a middle-aged man with a sturdy build, dressed in a yellow hard hat and blue work overalls.",
        ]
    )

