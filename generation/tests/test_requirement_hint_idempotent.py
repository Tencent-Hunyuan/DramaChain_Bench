"""首帧约束提示只拼接一次：续跑读回已增强的 user_requirement.txt 时不再重复拼接（不调用任何 API）。"""
import asyncio

from dramachain_agent import batch
from dramachain_agent.utils.requirement_hint import FF2V_ONLY_REQUIREMENT_HINT, compute_effective_user_requirement

HINT_HEADER = FF2V_ONLY_REQUIREMENT_HINT.splitlines()[0]


def test_compute_is_idempotent():
    for original in ("用户原始需求", "", None):
        once = compute_effective_user_requirement(original, force_ff2v_only=True)
        twice = compute_effective_user_requirement(once, force_ff2v_only=True)
        assert twice == once.strip() and twice.count(HINT_HEADER) == 1
    assert compute_effective_user_requirement("  需求  ", force_ff2v_only=False) == "需求"


def test_resume_does_not_append_the_hint_again(tmp_path, monkeypatch):
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline

    def refuse(config_path):
        raise RuntimeError("pipeline is not built in this test")

    monkeypatch.setattr(Script2VideoPipeline, "init_from_config", staticmethod(refuse))
    work = tmp_path / "batch" / "a-b-c__s1"

    def run(requirement, resume):
        config = batch.assemble_config("gpt_5_5.yaml", "gpt_image_2.yaml", "veo_3_1.yaml")
        config["force_ff2v_only"] = True
        return asyncio.run(batch.run_single_task(
            config=config, config_label="t", script="剧本", style="", requirement=requirement,
            working_dir=str(work), semaphore=asyncio.Semaphore(1), task_label="t",
            generate_report=False, resume=resume))

    assert run("用户原始需求", resume=False)["status"] == "error"
    first = (work / "user_requirement.txt").read_text(encoding="utf-8")
    for _ in range(2):
        [pending] = batch.scan_incomplete_tasks(str(tmp_path / "batch"))
        run(pending["requirement"], resume=True)
    again = (work / "user_requirement.txt").read_text(encoding="utf-8")
    assert again == first and again.count(HINT_HEADER) == 1 and again.endswith("用户原始需求")
