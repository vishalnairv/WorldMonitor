import time
import os
import random
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from typing import List


from tools import search_tool, news_tool
from world_data import load_all_stats, save_all_stats

env_path = os.path.join(os.path.dirname(__file__), '.env')
load_dotenv(dotenv_path=env_path, override=True)

class CountryUpdate(BaseModel):
    country: str = Field(...)
    disaster_prob: int = Field(description="0 to 100")
    war_prob: int = Field(description="0 to 100")
    health_risk: int = Field(description="0 to 100")
    air_quality_risk: int = Field(description="0 to 100")

class GlobalUpdate(BaseModel):
    updates: List[CountryUpdate] = Field(...)

def run_global_agent_scan():
    """Runs a quick global update using LangGraph / LLM for recent breaking news."""
    print("Initiating 10-second Global Agent Scan...")
    
    # Simple query for global events
    try:
        news = news_tool.run("global breaking news world disasters war today")
    except Exception as e:
        print(f"Search failed: {str(e)}")
        news = "No recent data available."
        
    llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.2) if os.environ.get("GROQ_API_KEY") else None
    
    if llm and len(news) > 10:
        parser = JsonOutputParser(pydantic_object=GlobalUpdate)
        prompt = PromptTemplate(
            template="""You are a global monitoring AI. 
            Based on the following recent news snippet, identify up to 3 countries mentioned and estimate their current risk levels (0-100, where 100 is severe risk).
            News: {news}
            
            {format_instructions}""",
            input_variables=["news"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )
        
        try:
            res = (prompt | llm | parser).invoke({"news": news})
            updates = res.get("updates", [])
            if updates:
                data = load_all_stats()
                for update in updates:
                    cname = update.get("country", "")
                    for key in data.keys():
                        if cname.lower() in key.lower():
                            data[key]['disaster_prob'] = update.get("disaster_prob", data[key]['disaster_prob'])
                            data[key]['war_prob'] = update.get("war_prob", data[key]['war_prob'])
                            data[key]['health_risk'] = update.get("health_risk", data[key]['health_risk'])
                            data[key]['air_quality_risk'] = update.get("air_quality_risk", data[key]['air_quality_risk'])
                            break
                            
                save_all_stats(data)
                print(f"Updated global stats for {len(updates)} inferred countries.")
        except Exception as e:
            if "429" in str(e) or "rate limit" in str(e).lower():
                print("LLM Rate Limit Hit! Simulating updates instead to maintain 10s cycle...")
                _simulate_updates()
            else:
                print(f"LLM extraction failed: {str(e)}")
            
    else:
        # Fallback simulation if no API key or search fails
        _simulate_updates()

def _simulate_updates():
    print("Simulating global agent scan updates...")
    data = load_all_stats()
    if data:
        cname = random.choice(list(data.keys()))
        data[cname]['disaster_prob'] = min(100, data[cname]['disaster_prob'] + random.randint(-5, 10))
        data[cname]['war_prob'] = min(100, data[cname]['war_prob'] + random.randint(-2, 5))
        save_all_stats(data)

if __name__ == "__main__":
    print("Starting Global Updater Background Service (10-Sec Cycle)...")
    while True:
        run_global_agent_scan()
        print("Sleeping for 10 seconds...")
        time.sleep(10)
