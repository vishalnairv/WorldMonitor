import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from langchain_community.tools import DuckDuckGoSearchRun

# Ensure VADER lexicon is downloaded
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

from langchain_community.utilities import DuckDuckGoSearchAPIWrapper

search_tool = DuckDuckGoSearchRun()

news_wrapper = DuckDuckGoSearchAPIWrapper(backend="news")
news_tool = DuckDuckGoSearchRun(api_wrapper=news_wrapper)


def deep_research_tool(country: str) -> str:
    """
    Executes multiple distinct queries to build a robust context of the country.
    """
    news_queries = [
        f"{country} breaking political news today",
        f"{country} calamities disease outbreak natural disaster emergency"
    ]
    
    general_queries = [
        f"{country} stock market economy performance recent"
    ]
    
    results = []
    for query in news_queries:
        try:
            res = news_tool.run(query)
            if res:
                results.append(f"News Query: {query}\nResult: {res}\n")
        except Exception as e:
            results.append(f"Failed to query news '{query}': {str(e)}")
            
    for query in general_queries:
        try:
            res = search_tool.run(query)
            if res:
                results.append(f"General Query: {query}\nResult: {res}\n")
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
