import os
import json
from typing import TypedDict, List, Dict, Any, Literal
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv


env_path = os.path.join(os.path.dirname(__file__), '.env')
load_dotenv(dotenv_path=env_path, override=True)

from tools import deep_research_tool, analyze_sentiment_classical
from ml_pipeline import fetch_and_train_xgboost

# Define the State for Reflexion
class GraphState(TypedDict):
    country: str
    gathered_info: str
    sentiment_score: dict
    xgboost_forecast: dict
    knowledge_graph: List[Dict[str, str]]
    draft_prediction: str
    critic_feedback: str
    confidence_score: int
    iterations: int
    history: List[str]
    risk_stats: dict
    risk_color: str

# Define Output Schemas
class KGRelation(BaseModel):
    source: str = Field(...)
    relation: str = Field(...)
    target: str = Field(...)

class KGExtraction(BaseModel):
    relations: List[KGRelation] = Field(...)

class CriticEvaluation(BaseModel):
    feedback: str = Field(description="Constructive harsh feedback on the errors or gaps in the prediction.")
    confidence: int = Field(description="An integer from 0 to 100 representing confidence in the accuracy.")

def get_llm(temperature=0.2):
    if os.environ.get("GROQ_API_KEY"):
        return ChatGroq(model_name="llama-3.3-70b-versatile", temperature=temperature)
    return None

def gather_data_node(state: GraphState):
    country = state.get("country")
    iterations = state.get("iterations", 0)
    history = state.get("history", [])
    
    info = state.get("gathered_info", "")
    if not info:
        history.append(f"[{iterations+1}] Deep Web Research Executed")
        info = deep_research_tool(country)
        
    return {"gathered_info": info, "history": history}

def ml_forecast_node(state: GraphState):
    country = state.get("country")
    history = state.get("history", [])
    
    xgb_res = state.get("xgboost_forecast", {})
    if not xgb_res:
        history.append("XGBoost Chronological Forecasting Executed")
        xgb_res = fetch_and_train_xgboost(country)
        
    score = analyze_sentiment_classical(state.get("gathered_info", ""))
    return {"xgboost_forecast": xgb_res, "sentiment_score": score, "history": history}

def extract_kg_node(state: GraphState):
    """Only extract KG once to save tokens if we are looping."""
    if state.get("knowledge_graph"):
        return {}
        
    info = state.get("gathered_info", "")
    country = state.get("country")
    llm = get_llm()
    if not llm: return {"knowledge_graph": []}
    
    parser = JsonOutputParser(pydantic_object=KGExtraction)
    prompt = PromptTemplate(
        template="""Extract a high-density intelligence network for {country} from the text. 
        You MUST extract AT LEAST 15 distinct complex relationships (socio-economic, political, alliances, kinetic conflicts). 
        Format as node edge node.
        Text: {info}
        
        {format_instructions}""",
        input_variables=["country", "info"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    try:
        res = (prompt | llm | parser).invoke({"country": country, "info": info})
        return {"knowledge_graph": res.get("relations", [])}
    except Exception:
        return {"knowledge_graph": []}

def draft_prediction_node(state: GraphState):
    country = state["country"]
    history = state.get("history", [])
    history.append("Drafting Prediction...")
    
    llm = get_llm(temperature=0.4)
    if not llm: return {"draft_prediction": "Error: LLM not setup."}
    
    prompt = PromptTemplate(
        template="""You are an elite geopolitical and market forecaster.
        Task: Draft a highly rigorous 1-Day and 1-Week prediction for {country}.
        
        Recent Web Data: {info}
        Classical ML Sentiment: {score}
        XGBoost Statistical Trend: {xgb}
        
        System Risk Color Code: {color}
        Raw Baseline Mechanics: {stats}
        
        Previous Critic Feedback (if any, ADDRESS THIS): {feedback}
        
        Write your best forecast. Make sure it aligns with the XGBoost data perfectly.
        For your output, you MUST explicitly create the following distinct SECTIONS (do not combine them):
        
        1. COLOR CODE JUSTIFICATION
        Analyze the "Raw Baseline Mechanics" and explain definitively why this country was assigned the {color} risk zone today. Highlight the highest vectors (e.g., War, Disaster, Health).
        
        2. MARKET TRAJECTORY (1-DAY & 1-WEEK)
        Financial and Stock proxy impact.
        
        3. CRITICAL SCENARIO FORECAST (1-WEEK TIMELINE)
        Geopolitical, Societal, and Conflict-level predictions for the country itself over the next 1 week. What is the most critical scenario that could unfold?
        
        FORMAT EXACTLY AS:
        COLOR CODE JUSTIFICATION: ...
        MARKET TRAJECTORY: ...
        CRITICAL SCENARIO FORECAST (1 WEEK): ...
        """,
        input_variables=["country", "info", "score", "xgb", "feedback", "color", "stats"]
    )
    
    res = (prompt | llm).invoke({
        "country": country, "info": state.get("gathered_info", "None"),
        "score": str(state.get("sentiment_score", {})),
        "xgb": str(state.get("xgboost_forecast", {})),
        "feedback": state.get("critic_feedback", "None. First attempt."),
        "color": state.get("risk_color", "Unknown Region"),
        "stats": str(state.get("risk_stats", {}))
    })
    
    return {"draft_prediction": res.content, "history": history}

def critic_evaluator_node(state: GraphState):
    country = state["country"]
    history = state.get("history", [])
    history.append("Critic Reviewing Draft...")
    
    llm = get_llm(temperature=0.0)
    if not llm: return {"confidence_score": 0, "critic_feedback": "LLM Failure", "iterations": state.get("iterations", 0) + 1}
    
    parser = JsonOutputParser(pydantic_object=CriticEvaluation)
    prompt = PromptTemplate(
        template="""You are a harsh but logical evaluator checking a prediction for {country}.
        Draft Prediction: {draft}
        
        XGBoost Hard Data: {xgb}
        
        Is the draft grounded in the XGBoost data? Is it realistic given the web data?
        If it's flawed, give harsh feedback and a confidence < 80%.
        If it is exceptionally accurate, logical and aligned with data, give confidence >= 80%.
        
        {format_instructions}
        """,
        input_variables=["country", "draft", "xgb"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    
    try:
        res = (prompt | llm | parser).invoke({
            "country": country,
            "draft": state.get("draft_prediction", ""),
            "xgb": str(state.get("xgboost_forecast", {}))
        })
        conf = res.get("confidence", 50)
        feedback = res.get("feedback", "")
        history.append(f"Critic Confidence: {conf}%")
        return {"confidence_score": conf, "critic_feedback": feedback, "history": history, "iterations": state.get("iterations", 0) + 1}
    except Exception as e:
        return {"confidence_score": 50, "critic_feedback": str(e), "iterations": state.get("iterations", 0) + 1}

def should_continue(state: GraphState) -> Literal["draft_prediction", "END"]:
    # Loop Condition
    if state.get("confidence_score", 0) >= 80 or state.get("iterations", 0) >= 3:
        return "END" # Goal achieved or max loops
    return "draft_prediction" # Try again!

def build_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("gather_data", gather_data_node)
    workflow.add_node("ml_forecast", ml_forecast_node)
    workflow.add_node("extract_kg", extract_kg_node)
    workflow.add_node("draft_prediction", draft_prediction_node)
    workflow.add_node("critic_evaluator", critic_evaluator_node)

    workflow.set_entry_point("gather_data")
    workflow.add_edge("gather_data", "ml_forecast")
    workflow.add_edge("ml_forecast", "extract_kg")
    workflow.add_edge("extract_kg", "draft_prediction")
    workflow.add_edge("draft_prediction", "critic_evaluator")
    
    workflow.add_conditional_edges("critic_evaluator", should_continue, {
        "draft_prediction": "draft_prediction",
        "END": END
    })

    return workflow.compile()
