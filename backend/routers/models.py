"""
Sanjeevani AI - Models Inventory Router
Provides honest, verified metadata about active serving modules and trained ML artifacts.
"""

from pathlib import Path
from fastapi import APIRouter, status
from backend.schemas.common import ModelListResponse, ModelItem
from sanjeevani.inference.live_engine import get_live_engine

router = APIRouter(prefix="/v1", tags=["Models Inventory"])

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


@router.get("/models", response_model=ModelListResponse, status_code=status.HTTP_200_OK)
def list_models():
    """Lists verified runtime modules and trained artifacts with live loaded status."""
    eng_status = get_live_engine().status_summary()
    has_colab_eval = (ROOT_DIR / "artifacts_colab" / "eval_summary.json").exists()
    has_stage1 = (ROOT_DIR / "artifacts_stage1" / "stage1_summary.json").exists()

    models = [
        ModelItem(
            model_id="sanjeevani-gated-cross-attn-local",
            task="live_multimodal_fusion",
            framework="PyTorch GatedCrossAttentionFusionNet (768-d Text + 38-d Prosody)",
            input_format="Text embedding + Librosa 38-d prosody (masks handle missing streams)",
            output_format="7-class MELD probabilities + learned text/audio gates",
            is_active=eng_status["gated_cross_attn_loaded"],
            version_or_path=f"artifacts/gated_cross_attn.pt (backbone: {eng_status['text_backbone_id']})",
            calibration_status="Wired live into /v1/analyze/{text,audio,consultation,stream} (Test Acc=0.492, MF1=0.374, ECE=0.033)",
        ),
        ModelItem(
            model_id="sanjeevani-text-expert-meld",
            task="live_unimodal_text_emotion",
            framework="PyTorch TextExpertNet (768-d Text -> 7 classes)",
            input_format="Cached text backbone embedding (768-d)",
            output_format="Temperature-scaled 7-class MELD probabilities",
            is_active=eng_status["text_expert_loaded"],
            version_or_path="artifacts_stage1/text_expert_meld.pt",
            calibration_status="Wired live into API (3-seed mean Acc=0.495, MF1=0.380)",
        ),
        ModelItem(
            model_id="sanjeevani-audio-expert-scratch",
            task="live_unimodal_audio_emotion",
            framework="PyTorch AudioExpertNet (38-d Librosa Prosody -> 7 classes)",
            input_format="38-dim acoustic prosody/spectral/MFCC vector",
            output_format="Temperature-scaled 7-class MELD probabilities",
            is_active=eng_status["audio_scratch_loaded"],
            version_or_path="artifacts_stage1/audio_expert_meld_scratch.pt",
            calibration_status="Wired live into API (3-seed mean Acc=0.259, MF1=0.200)",
        ),
        ModelItem(
            model_id="sanjeevani-audio-expert-cremad",
            task="live_audio_transfer_comparison",
            framework="PyTorch AudioExpertNet (CREMA-D pretrained -> MELD)",
            input_format="38-dim acoustic prosody/spectral/MFCC vector",
            output_format="Temperature-scaled 7-class MELD probabilities",
            is_active=eng_status["audio_cremad_loaded"],
            version_or_path="artifacts_stage1/audio_expert_meld_cremad.pt",
            calibration_status="Wired live for comparison (negative transfer on MF1: 0.1945 vs 0.1997)",
        ),
        ModelItem(
            model_id="sanjeevani-whisper-and-wav2vec2",
            task="live_asr_and_dimensional_vad",
            framework="openai/whisper-base + audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
            input_format="16 kHz mono audio segments",
            output_format="Timestamped English transcript + Arousal/Dominance/Valence",
            is_active=eng_status["enable_neural_backbones"],
            version_or_path=f"ASR: {eng_status['asr_model']} | VAD: {eng_status['vad_model']}",
            calibration_status="Cached locally; live per-turn streaming enabled when SANJEEVANI_LIGHTWEIGHT=0",
        ),
        ModelItem(
            model_id="sanjeevani-colab-roberta-hubert",
            task="offline_transformer_multimodal_benchmark",
            framework="PyTorch RoBERTa-base + HuBERT-base-superb-er + Residual Cross-Attention",
            input_format="Dialogue-context text + 16 kHz audio",
            output_format="7-class MELD predictions + downstream PANAS-20 projection",
            is_active=eng_status["colab_roberta_hubert_weights_present"],
            version_or_path="artifacts_colab/eval_summary.json (weights NOT on local disk — Colab only)",
            calibration_status="Benchmark metrics saved (Late Fusion WF1=0.647, ResXAttn WF1=0.635, ECE=0.026)" if has_colab_eval else "Not found",
        ),
        ModelItem(
            model_id="sanjeevani-panas20-lexical",
            task="lexical_affect_projection",
            framework="Python Rule Lexicon + Optional Text Backbone Probs",
            input_format="Transcript / raw text (English)",
            output_format="PANAS-20 ratings [1.0, 5.0]",
            is_active=True,
            version_or_path="src/sanjeevani/clinical/triage.py (DOMAIN_LEXICON)",
            calibration_status="Heuristic rules (NOT validated against human PANAS-20 surveys)",
        ),
        ModelItem(
            model_id="sanjeevani-eds-triage",
            task="emotional_distress_scoring",
            framework="Section 8 SRS Decision Engine",
            input_format="PA/NA sums + Escalation phrases + Prosody + VAD",
            output_format="EDS Score [0.0, 100.0] + Priority Level (1-4)",
            is_active=True,
            version_or_path="src/sanjeevani/clinical/triage.py",
            calibration_status="Heuristic clinical triage thresholds (0-30 / 31-60 / 61-80 / 81-100)",
        ),
        ModelItem(
            model_id="sanjeevani-rag-retriever",
            task="standalone_book_hybrid_rag",
            framework="BM25Okapi + SentenceTransformers Dense Vector + Reciprocal Rank Fusion (book/ PDFs)",
            input_format="Natural language question + mode ('hybrid'|'bm25'|'vector') + optional history",
            output_format="Extractive grounded answer with exact document/page citations (no TF-IDF/EDS/LLM)",
            is_active=(ROOT_DIR / "knowledge_base" / "book_chunks.jsonl").exists(),
            version_or_path="knowledge_base/book_chunks.jsonl + book_vectors.npy",
            calibration_status="Standalone RAG over 8 non-internal PDFs; excludes draft/SRS files",
        ),
    ]
    return ModelListResponse(total_models=len(models), models=models)
