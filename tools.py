import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from langchain_community.tools import DuckDuckGoSearchRun

# Ensure VADER lexicon is downloaded
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

search_tool = DuckDuckGoSearchRun()

def deep_research_tool(country: str) -> str:
    """
    Executes multiple distinct queries to build a robust context of the country.
    """
    search_queries = [
        f"{country} breaking political news today",
        f"{country} stock market economy performance recent",
        f"{country} calamities disease outbreak natural disaster emergency"
    ]
    
    results = []
    for query in search_queries:
        try:
            res = search_tool.run(query)
            if res:
                results.append(f"Query: {query}\nResult: {res}\n")
        except Exception as e:
            results.append(f"Failed to query '{query}': {str(e)}")
            
    return "\n".join(results)

def analyze_sentiment_classical(text: str) -> dict:
    """
    Uses NLTK VADER (Classical ML) to analyze the sentiment of the gathered text.
    """
    sia = SentimentIntensityAnalyzer()
    score = sia.polarity_scores(text)
    
    if score['compound'] >= 0.05:
        score['interpretation'] = "Positive / Stable"
    elif score['compound'] <= -0.05:
        score['interpretation'] = "Negative / Unstable Risk"
    else:
        score['interpretation'] = "Neutral"
        
    return score
