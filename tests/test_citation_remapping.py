"""Regression tests for single-pass global citation remapping."""

from src.schemas import Citation
from src.workflow import remap_citations_single_pass


def test_single_pass_prevents_marker_collision_overwrite() -> None:
    """When [1] maps to [2] and [2] maps to [5], [1] MUST NOT be clobbered into [5]."""
    global_map = {
        "prior_a.pdf": 1,
        "paper_x.pdf": 2,
        "prior_b.pdf": 3,
        "prior_c.pdf": 4,
    }
    global_refs = [
        Citation(number=i, marker=f"[{i}]", source=src, title=src)
        for src, i in global_map.items()
    ]

    # In this section, local [1] -> paper_x.pdf (global [2]) and local [2] -> paper_y.pdf (new global [5])
    section_citations = [
        Citation(number=1, marker="[1]", source="paper_x.pdf", title="Paper X"),
        Citation(number=2, marker="[2]", source="paper_y.pdf", title="Paper Y"),
    ]
    text = "GraphRAG improves recall [1], while NLI detects contradictions [2]. Reconfirming [1]."

    remapped_text, remapped_cites = remap_citations_single_pass(
        text, section_citations, global_map, global_refs
    )

    assert remapped_text == (
        "GraphRAG improves recall [2], while NLI detects contradictions [5]. Reconfirming [2]."
    )
    assert len(global_refs) == 5
    assert global_refs[4].source == "paper_y.pdf"
    assert [c.number for c in remapped_cites] == [2, 5]


def test_deduplicates_sources_across_sections() -> None:
    global_map: dict[str, int] = {}
    global_refs: list[Citation] = []

    t1, _ = remap_citations_single_pass(
        "Claim A [1].",
        [Citation(number=1, marker="[1]", source="shared.pdf", title="Shared")],
        global_map,
        global_refs,
    )
    t2, _ = remap_citations_single_pass(
        "Claim B [1] and Claim C [2].",
        [
            Citation(number=1, marker="[1]", source="other.pdf", title="Other"),
            Citation(number=2, marker="[2]", source="shared.pdf", title="Shared"),
        ],
        global_map,
        global_refs,
    )

    assert t1 == "Claim A [1]."
    assert t2 == "Claim B [2] and Claim C [1]."
    assert len(global_refs) == 2
