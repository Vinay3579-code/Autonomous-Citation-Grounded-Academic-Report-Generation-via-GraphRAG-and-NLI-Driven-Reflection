"""End-to-end mocked workflow tests including reflection loop and persistent storage."""

from pathlib import Path

from src.evaluator import Evaluator
from src.input_processor import UploadedPayload
from src.schemas import RunConfig
from src.workflow import ReportWorkflow
from tests.conftest import FakeLLMClient


def test_end_to_end_workflow_with_reflection_and_persistence(tmp_path: Path, temp_storage) -> None:
    llm = FakeLLMClient(low_quality_first_call=True)
    eval_inst = Evaluator(enable_nli_model=False)

    txt_payload = UploadedPayload(
        name="graphrag_notes.txt",
        content=(
            b"Hybrid GraphRAG combines dense BGE vector retrieval with NetworkX entity-relationship "
            b"traversal to improve multi-hop academic evidence retrieval. Sentence-level DeBERTa NLI "
            b"verification checks generated claims against source excerpts to eliminate hallucinations."
        ),
    )
    csv_payload = UploadedPayload(
        name="metrics.csv",
        content=b"epoch,loss,nli_accuracy\n1,0.62,0.74\n2,0.41,0.84\n3,0.28,0.91\n",
    )

    run_cfg = RunConfig(
        template="ieee_paper",
        selected_sections=["Introduction", "Methodology", "Experimental Setup & Results"],
        enable_web_search=False,
        confidence_threshold=0.65,
        max_retries=2,
        generate_diagrams=True,
    )

    wf = ReportWorkflow(
        topic="GraphRAG and NLI Reflection",
        uploaded_files=[txt_payload, csv_payload],
        run_config=run_cfg,
        llm=llm,
        evaluator_instance=eval_inst,
        storage=temp_storage,
        use_dense_embeddings=False,
        use_cross_encoder=False,
    )
    bundle = wf.run(persist=True)

    # First call returned "Too short." -> triggered reflection retry!
    assert bundle.metadata.reflection_count >= 1
    assert len(bundle.sections) == 3
    assert bundle.metadata.total_chunks_indexed >= 2
    assert bundle.metadata.graph_stats.nodes >= 4
    assert bundle.metadata.total_unique_sources >= 1
    assert "## References" in bundle.markdown

    # Diagrams saved persistently inside report directory
    assert any(bundle.diagrams.values())
    for paths in bundle.diagrams.values():
        for p in paths:
            assert Path(p).exists()

    # Reload from ReportStorage
    reloaded = temp_storage.load_bundle(bundle.metadata.report_id)
    assert reloaded is not None
    assert reloaded.metadata.topic == "GraphRAG and NLI Reflection"
    assert len(temp_storage.list_reports()) == 1
