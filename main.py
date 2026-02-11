from fastapi import FastAPI, UploadFile, File
import os
import shutil
import uuid
import pandas as pd

from modules import (
    state_manager,
    llm_orchestrator,
    research_question,
    data_preparation,
    missingness,
    model_selector,
    dag_engine,
    code_generator,
    audit,
    flowchart,
    sandbox_runner
)

app = FastAPI()

BASE_PATH = "storage/projects"
os.makedirs(BASE_PATH, exist_ok=True)

# ---------------------------
# PROJECT CREATION
# ---------------------------

@app.post("/create_project")
def create_project():
    project_id = str(uuid.uuid4())
    os.makedirs(f"{BASE_PATH}/{project_id}")
    state_manager.set_state(project_id, "research_design")
    return {"project_id": project_id}

# ---------------------------
# LLM CONVERSATION
# ---------------------------

@app.post("/chat/{project_id}")
def chat(project_id: str, message: str):
    context = state_manager.build_context(project_id)
    response = llm_orchestrator.generate_response(context, message)
    return {"response": response}

# ---------------------------
# RESEARCH QUESTION
# ---------------------------

@app.post("/define_research/{project_id}")
def define_research(project_id: str, payload: dict):
    research_question.save(project_id, payload)
    audit.log_decision(project_id, "research_design",
                       "Define research question", payload, "Initial definition")
    state_manager.set_state(project_id, "data_preparation")
    return {"status": "saved"}

# ---------------------------
# DATA UPLOAD
# ---------------------------

@app.post("/upload_data/{project_id}")
def upload_data(project_id: str, file: UploadFile = File(...)):
    file_path = f"{BASE_PATH}/{project_id}/raw_data.xlsx"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    report = data_preparation.inspect(project_id, file_path)
    return report

@app.post("/apply_data_decisions/{project_id}")
def apply_data_decisions(project_id: str, decisions: dict):
    result = data_preparation.apply_decisions(project_id, decisions)
    audit.log_decision(project_id, "data_preparation",
                       "Structural cleaning decisions", decisions, "Clinician confirmed")
    state_manager.set_state(project_id, "missingness_dialogue")
    return result

# ---------------------------
# MISSINGNESS ANALYSIS
# ---------------------------

@app.get("/analyze_missingness/{project_id}")
def analyze_missing(project_id: str):
    df = pd.read_csv(f"{BASE_PATH}/{project_id}/cleaned_data.csv")
    report = missingness.analyze_missingness(df)
    return report

@app.post("/confirm_missingness/{project_id}")
def confirm_missing(project_id: str, decisions: dict):
    audit.log_decision(project_id, "missingness",
                       "Missingness classification", decisions, "User defined")
    state_manager.set_state(project_id, "model_selection")
    return {"status": "logged"}

# ---------------------------
# MODEL SELECTION
# ---------------------------

@app.get("/select_model/{project_id}")
def select_model(project_id: str):
    df = pd.read_csv(f"{BASE_PATH}/{project_id}/cleaned_data.csv")
    rq = research_question.load(project_id)

    outcome_type = model_selector.detect_outcome_type(df, rq["primary_outcome"])
    model = model_selector.suggest_model(outcome_type, rq.get("study_type", "cohort"))

    explanation = model_selector.explain_model(model)

    return {"model": model, "explanation": explanation}

# ---------------------------
# DAG ENGINE
# ---------------------------

@app.post("/build_dag/{project_id}")
def build_dag(project_id: str, dag_payload: dict):
    nodes = dag_payload["nodes"]
    edges = dag_payload["edges"]
    exposure = dag_payload["exposure"]
    outcome = dag_payload["outcome"]

    G = dag_engine.build_dag(nodes, edges)
    confounders = dag_engine.identify_confounders(G, exposure, outcome)

    audit.log_decision(project_id, "dag",
                       "DAG confounder identification",
                       confounders,
                       "Auto-detected minimal adjustment set")

    return {"confounders": confounders}

# ---------------------------
# CODE GENERATION
# ---------------------------

@app.post("/generate_code/{project_id}")
def generate_code(project_id: str, config: dict):
    script = code_generator.generate(project_id, config)
    state_manager.set_state(project_id, "execution")
    return {"script": script}

# ---------------------------
# SAFE EXECUTION
# ---------------------------

@app.post("/run_code/{project_id}")
def run_code(project_id: str):
    output = sandbox_runner.run(project_id)
    return {"execution_output": output}

# ---------------------------
# FLOWCHART
# ---------------------------

@app.get("/flowchart/{project_id}")
def generate_flowchart(project_id: str):
    return flowchart.generate()
