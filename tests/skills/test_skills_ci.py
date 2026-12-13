"""Skills 准出测试：好 Skill 通过；缺用例 / schema 错 / 回归失败三类坏 Skill 全部被拦下。"""
from __future__ import annotations

import pathlib

from helmsman.skills.registry import (SkillRegistry, build_known_tools, ci_check_skill,
                                      parse_skill)

ROOT = pathlib.Path(__file__).resolve().parents[2]
GOOD = ROOT / "examples" / "skills" / "refund_policy"
BAD = ROOT / "examples" / "bad_skills"


def test_good_skill_passes_ci() -> None:
    out = ci_check_skill(GOOD / "SKILL.md", known_tools=build_known_tools())
    assert out["ok"], out["reasons"]
    assert out["details"]["n_cases"] >= 3


def test_bad_skill_missing_tests_rejected() -> None:
    out = ci_check_skill(BAD / "bad_1_missing_tests" / "SKILL.md", known_tools=build_known_tools())
    assert not out["ok"]
    assert any("用例不足" in r for r in out["reasons"]), out["reasons"]


def test_bad_skill_schema_rejected() -> None:
    out = ci_check_skill(BAD / "bad_2_schema" / "SKILL.md", known_tools=build_known_tools())
    assert not out["ok"]
    assert any("schema" in r or "缺少" in r for r in out["reasons"]), out["reasons"]


def test_bad_skill_regression_rejected() -> None:
    out = ci_check_skill(BAD / "bad_3_regression" / "SKILL.md", known_tools=build_known_tools())
    assert not out["ok"]
    assert any("回归用例失败" in r for r in out["reasons"]), out["reasons"]


def test_index_mode_saves_tokens() -> None:
    reg = SkillRegistry(ROOT / "examples" / "skills")
    index = reg.index_text()
    full = "\n".join(s.body for s in reg.skills.values())
    assert len(index) < len(full)
    from helmsman.llm.tokenizer import count_tokens

    assert count_tokens(index) * 3 < count_tokens(full), "索引模式应显著节省 token"


def test_parse_skill_exposes_meta() -> None:
    s = parse_skill(GOOD / "SKILL.md")
    assert s.name == "refund_policy" and s.version == "1.1.0"
    assert s.meta_for_state().summary
