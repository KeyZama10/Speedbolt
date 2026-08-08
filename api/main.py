"""
api/main.py — FastAPI Production Backend Server for AdaptWeld
Exposes /predict, /recommend, /explain, /metrics, /export, and /health endpoints.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, List, Any
import datetime

# Import AdaptWeld core package modules
from core.config import FEATURE_ORDER, calculate_heat_input, detect_variations, check_domain_out_of_bounds, TRAINING_DOMAIN_RANGES
from core.features import generate_weld_qa_record_csv, generate_weld_qa_record_text, format_feature_dataframe
import core.model_service as ms
import utils.model_contract as mc
import utils.explainability as exp
import utils.optimizer as opt
import utils.adaptation_engine as adapt
import utils.learning_system as ls
import utils.ROI_estimator as roi

# Initialize FastAPI App
app = FastAPI(
    title="AdaptWeld Cobot Intelligence REST API",
    description="Production REST API exposing quality prediction, SHAP explainability, WPS parameter optimization, and safety gating.",
    version="1.0.0"
)

# Enable CORS for React Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Pydantic Input/Output Schemas matching physical domain
# ---------------------------------------------------------
class WeldInput(BaseModel):
    material_thickness_mm: float = Field(6.0, ge=2.0, le=12.0, description="Material thickness in mm [2 - 12]")
    current_A: float = Field(220.0, ge=80.0, le=320.0, description="Welding current in Amperes [80 - 320]")
    voltage_V: float = Field(24.0, ge=16.0, le=32.0, description="Arc voltage in Volts [16 - 32]")
    travel_speed_mm_min: float = Field(400.0, ge=200.0, le=600.0, description="Travel speed in mm/min [200 - 600]")
    wire_feed_speed_m_min: float = Field(8.8, ge=2.5, le=13.0, description="Wire feed speed in m/min [2.5 - 13]")
    ctwd_mm: float = Field(15.0, ge=8.0, le=20.0, description="Contact Tip to Work Distance in mm [8 - 20]")
    torch_angle_deg: float = Field(10.0, ge=5.0, le=20.0, description="Torch angle in degrees [5 - 20]")
    joint_gap_mm: float = Field(1.0, ge=0.0, le=4.0, description="Joint gap size in mm [0 - 4]")
    fixture_misalign_mm: float = Field(0.0, ge=0.0, le=3.0, description="Fixture misalignment in mm [0 - 3]")
    surface_condition: int = Field(0, ge=0, le=2, description="Surface condition: 0=Clean, 1=Mill Scale, 2=Contaminated")
    fail_threshold: Optional[float] = Field(0.50, description="Sensitivity threshold for defect safety")


class RecommendInput(BaseModel):
    material_thickness_mm: float = Field(6.0, ge=2.0, le=12.0)
    joint_gap_mm: float = Field(1.0, ge=0.0, le=4.0)
    fixture_misalign_mm: float = Field(0.0, ge=0.0, le=3.0)
    surface_condition: int = Field(0, ge=0, le=2)
    current_A: Optional[float] = Field(220.0, ge=80.0, le=320.0)
    voltage_V: Optional[float] = Field(24.0, ge=16.0, le=32.0)
    travel_speed_mm_min: Optional[float] = Field(400.0, ge=200.0, le=600.0)
    productivity_weight: float = Field(0.5, description="0.0=Energy Savings, 1.0=Speed Productivity")
    wps_profile: str = Field("Structural Steel (AWS D1.1 / ASME IX)")


# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------
@app.get("/health")
def health_check():
    """System health check endpoint."""
    return {
        "status": "healthy",
        "system": "AdaptWeld Cobot Welding Intelligence API",
        "version": "1.0.0",
        "timestamp": datetime.datetime.now().isoformat()
    }


@app.post("/predict")
def predict_weld_quality(payload: WeldInput):
    """
    POST /predict — Predicts weld quality (Pass/Fail), pass probability, defect risk, arc heat input, variation detection, and safety gating.
    """
    try:
        conditions = payload.dict()
        fail_thresh = conditions.pop('fail_threshold', 0.50)
        
        domain_chk = check_domain_out_of_bounds(conditions)
        pred = ms.predict(conditions, fail_threshold=fail_thresh)
        var_res = detect_variations(conditions)
        gating = adapt.evaluate_confidence_gating(pred['prob_pass'], conditions)
        
        if domain_chk['is_out_of_domain']:
            pred['label'] = "UNRELIABLE / OUT OF DOMAIN"
            pred['is_pass'] = False
            
        hi = calculate_heat_input(payload.voltage_V, payload.current_A, payload.travel_speed_mm_min)
        
        return {
            "prediction": pred,
            "heat_input_kJ_mm": round(hi, 3),
            "variations": var_res,
            "gating": gating,
            "domain_guard": domain_chk,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recommend")
def recommend_parameters(payload: RecommendInput):
    """
    POST /recommend — Calculates optimal controllable setpoints (Current, Voltage, Speed) maximizing pass probability & travel speed within WPS limits.
    Calculates real energy delta percentage & honest trade-off rationale.
    """
    try:
        fixed_conditions = {
            'material_thickness_mm': payload.material_thickness_mm,
            'joint_gap_mm': payload.joint_gap_mm,
            'fixture_misalign_mm': payload.fixture_misalign_mm,
            'surface_condition': payload.surface_condition,
            'current_A': payload.current_A or 220.0,
            'voltage_V': payload.voltage_V or 24.0,
            'travel_speed_mm_min': payload.travel_speed_mm_min or 400.0
        }
        baseline_params = {
            'current_A': payload.current_A or 220.0,
            'voltage_V': payload.voltage_V or 24.0,
            'travel_speed_mm_min': payload.travel_speed_mm_min or 400.0
        }
        
        model = ms.load_model()
        rec_outcome = opt.optimize_welding_parameters(
            model,
            fixed_conditions,
            baseline_params=baseline_params,
            productivity_weight=payload.productivity_weight,
            wps_profile=payload.wps_profile
        )
        
        return {
            "recommendation": rec_outcome,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/explain")
def explain_prediction(payload: WeldInput):
    """
    POST /explain — SHAP feature attribution explainability returning top 5 factors and plain-English sentences.
    """
    try:
        conditions = payload.dict()
        conditions.pop('fail_threshold', None)
        
        model = ms.load_model()
        df_input = format_feature_dataframe(conditions)
        
        vals, base_val, contrib_df = exp.compute_shap_explanation(model, df_input)
        sentences = exp.generate_top5_plain_english(contrib_df)
        
        top5_list = contrib_df.head(5).to_dict(orient="records")
        
        return {
            "top5_factors": top5_list,
            "plain_english_sentences": sentences,
            "base_value": float(base_val),
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
def get_model_metrics():
    """
    GET /metrics — Returns holdout evaluation metrics (Accuracy, FAIL recall, ROC-AUC, Confusion Matrix) & data quality audit stats.
    """
    try:
        model = ms.load_model()
        eval_metrics = mc.evaluate_model_performance(model)
        audit_info = mc.evaluate_dataset_quality_audit()
        
        if 'confusion_matrix' in eval_metrics and hasattr(eval_metrics['confusion_matrix'], 'tolist'):
            eval_metrics['confusion_matrix'] = eval_metrics['confusion_matrix'].tolist()
        if 'fpr' in eval_metrics and hasattr(eval_metrics['fpr'], 'tolist'):
            eval_metrics['fpr'] = eval_metrics['fpr'].tolist()
        if 'tpr' in eval_metrics and hasattr(eval_metrics['tpr'], 'tolist'):
            eval_metrics['tpr'] = eval_metrics['tpr'].tolist()
            
        if 'physics_correlations' in audit_info and hasattr(audit_info['physics_correlations'], 'to_dict'):
            audit_info['physics_correlations'] = audit_info['physics_correlations'].to_dict(orient="records")
            
        return {
            "evaluation_metrics": eval_metrics,
            "data_quality_audit": audit_info,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class ChatInput(BaseModel):
    user_query: str = Field(..., description="User query question for AI Assistant")
    weld_context: Optional[Dict[str, Any]] = Field(default=None, description="Current active weld inputs & prediction context")


@app.post("/chat")
def chat_ai_assistant(payload: ChatInput):
    """
    POST /chat — RAG grounded AI assistant endpoint retrieving chunks, injecting weld context, and returning answers with source citations.
    """
    try:
        import utils.rag_engine as rag
        res = rag.generate_grounded_answer(payload.user_query, payload.weld_context)
        return {
            "answer": res["answer"],
            "citations": res["citations"],
            "retrieved_chunks": res["retrieved_chunks"],
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))




@app.post("/batch")
def process_batch_welds(batch_items: List[WeldInput]):
    """
    POST /batch — Processes a list of weld inputs, calculates heat inputs, predicts quality, evaluates gating, and compiles summary metrics.
    """
    try:
        results = []
        pass_count = 0
        fail_count = 0
        human_review_count = 0
        
        for idx, item in enumerate(batch_items):
            conditions = item.dict()
            fail_thresh = conditions.pop('fail_threshold', 0.50)
            
            domain_chk = check_domain_out_of_bounds(conditions)
            pred = ms.predict(conditions, fail_threshold=fail_thresh)
            gating = adapt.evaluate_confidence_gating(pred['prob_pass'], conditions)
            hi = calculate_heat_input(item.voltage_V, item.current_A, item.travel_speed_mm_min)
            
            label = pred['label']
            if domain_chk['is_out_of_domain']:
                label = "UNRELIABLE / OUT OF DOMAIN"
                
            if label == "PASS":
                pass_count += 1
            else:
                fail_count += 1
                
            if gating['routing'] == "🔒 HUMAN REVIEW REQUIRED":
                human_review_count += 1
                
            results.append({
                "job_id": f"WELD-{idx+1:03d}",
                "inputs": conditions,
                "label": label,
                "prob_pass": round(pred['prob_pass'], 4),
                "heat_input_kJ_mm": round(hi, 3),
                "routing": gating['routing']
            })
            
        total = len(batch_items)
        pass_rate = round((pass_count / total * 100.0), 1) if total > 0 else 0.0
        
        return {
            "summary": {
                "total_jobs": total,
                "pass_count": pass_count,
                "fail_count": fail_count,
                "pass_rate_pct": pass_rate,
                "human_review_count": human_review_count,
                "top_defect_drivers": [
                    "Joint Gap Size (> 2.5 mm)",
                    "Fixture Misalignment (> 1.2 mm)",
                    "Excessive Heat Input (> 1.2 kJ/mm)"
                ]
            },
            "results": results,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class PrecedentInput(BaseModel):
    material_thickness_mm: float = Field(6.0, ge=2.0, le=12.0)
    current_A: float = Field(220.0, ge=80.0, le=320.0)
    voltage_V: float = Field(24.0, ge=16.0, le=32.0)
    travel_speed_mm_min: float = Field(400.0, ge=200.0, le=600.0)
    wire_feed_speed_m_min: float = Field(8.8, ge=2.5, le=13.0)
    ctwd_mm: float = Field(15.0, ge=8.0, le=20.0)
    torch_angle_deg: float = Field(10.0, ge=5.0, le=20.0)
    joint_gap_mm: float = Field(1.0, ge=0.0, le=4.0)
    fixture_misalign_mm: float = Field(0.0, ge=0.0, le=3.0)
    surface_condition: int = Field(0, ge=0, le=2)


class AdaptInput(BaseModel):
    fixed_conditions: Dict[str, Any]
    baseline_params: Dict[str, Any]
    productivity_weight: float = Field(0.5)
    wps_profile: str = Field("Structural Steel (AWS D1.1 / ASME IX)")


class ExportQAInput(BaseModel):
    conditions: Dict[str, Any]
    prediction_outcome: Dict[str, Any]
    optimization_outcome: Dict[str, Any]
    gating_outcome: Dict[str, Any]
    shap_sentences: List[str]
    wps_profile: str = Field("Structural Steel (AWS D1.1 / ASME IX)")
    precedents: Optional[List[Dict[str, Any]]] = None


@app.get("/analytics")
def get_analytics():
    """
    GET /analytics — Dynamic analytics dashboard data (F6 learning curves, F8 ROI benchmark, dataset audits).
    """
    try:
        model = ms.load_model()
        eval_metrics = mc.evaluate_model_performance(model)
        audit_info = mc.evaluate_dataset_quality_audit()
        roi_info = roi.evaluate_10_job_benchmark()
        learning_info = ls.compute_learning_curve_data()
        
        # Serialize numpy arrays if present
        if 'confusion_matrix' in eval_metrics and hasattr(eval_metrics['confusion_matrix'], 'tolist'):
            eval_metrics['confusion_matrix'] = eval_metrics['confusion_matrix'].tolist()
        if 'fpr' in eval_metrics and hasattr(eval_metrics['fpr'], 'tolist'):
            eval_metrics['fpr'] = eval_metrics['fpr'].tolist()
        if 'tpr' in eval_metrics and hasattr(eval_metrics['tpr'], 'tolist'):
            eval_metrics['tpr'] = eval_metrics['tpr'].tolist()
        if 'physics_correlations' in audit_info and hasattr(audit_info['physics_correlations'], 'to_dict'):
            audit_info['physics_correlations'] = audit_info['physics_correlations'].to_dict(orient="records")
            
        # Serialize roi benchmark tables
        if 'results_table' in roi_info and hasattr(roi_info['results_table'], 'to_dict'):
            roi_info['results_table'] = roi_info['results_table'].to_dict(orient="records")
            
        return {
            "model_performance": eval_metrics,
            "data_quality_audit": audit_info,
            "roi_benchmark": roi_info,
            "learning_curve": learning_info,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/precedents")
def get_historical_precedents(payload: PrecedentInput):
    """
    POST /precedents — Retrieves top 3 KNN historical precedents from production memory (F9).
    """
    try:
        conditions = payload.dict()
        precedents = ls.get_knn_precedents(conditions, k=3)
        return {
            "precedents": precedents,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/adapt")
def run_adaptation(payload: AdaptInput):
    """
    POST /adapt — Runs the 5-Stage Closed-Loop adaptation control loop (F5).
    """
    try:
        model = ms.load_model()
        res = adapt.run_5_stage_closed_loop_adaptation(
            fixed_conditions=payload.fixed_conditions,
            baseline_params=payload.baseline_params,
            model=model,
            productivity_weight=payload.productivity_weight,
            wps_profile=payload.wps_profile
        )
        return {
            "adaptation": res,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/export-qa")
def export_qa_report(payload: ExportQAInput):
    """
    POST /export-qa — Generates a downloadable CSV string and text report for QA Traceability (F14).
    """
    try:
        csv_str = generate_weld_qa_record_csv(
            conditions=payload.conditions,
            pred_outcome=payload.prediction_outcome,
            opt_outcome=payload.optimization_outcome,
            gating_outcome=payload.gating_outcome,
            shap_sentences=payload.shap_sentences,
            wps_profile=payload.wps_profile,
            precedents=payload.precedents
        )
        report_text = generate_weld_qa_record_text(
            conditions=payload.conditions,
            pred_outcome=payload.prediction_outcome,
            opt_outcome=payload.optimization_outcome,
            gating_outcome=payload.gating_outcome,
            shap_sentences=payload.shap_sentences,
            wps_profile=payload.wps_profile,
            precedents=payload.precedents
        )
        return {
            "csv_content": csv_str,
            "text_report": report_text,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


