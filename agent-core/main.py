"""Tweet agent, packaged for Amazon Bedrock AgentCore Runtime.

What this file does:
1. Builds the same LangGraph tweet graph as the notebook (generate -> check length -> retry or finish).
2. Wraps it with BedrockAgentCoreApp so AgentCore can call it over HTTP (HyperText Transfer Protocol).

Call it with a payload like: {"prompt": "Agent output evaluation and correctness"}
"""

import logging
from typing import TypedDict

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from dotenv import load_dotenv
from langchain.messages import HumanMessage, SystemMessage
from langchain_anthropic import ChatAnthropic
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from twitter_text import parse_tweet

# Logs show up in the terminal locally, so we can follow what the graph does.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tweet-agent")

# Locally this reads ANTHROPIC_API_KEY from a .env file. In the cloud there is no .env file,
# so the key must come from an environment variable (how to set it there is still to be decided).
load_dotenv()

# Haiku keeps test cost low.
llm = ChatAnthropic(model="claude-haiku-4-5-20251001", max_tokens=300)

# The rules the model must follow on every call (the system prompt).
SYSTEM_PROMPT = """You write tweets for X.
Rules:
- Output ONLY the tweet text. No intro like "Here's a tweet", no quotes.
- Keep it under 250 characters.
- No hashtags. No emojis.
"""

# Each graph step reads this shared state and returns the fields it changes.
class TweetState(TypedDict):
    topic: str
    tweet: str
    valid: bool


def generate_tweets(state: TweetState) -> dict:
    """Node 1: ask the model for a tweet about the topic."""
    messages = [
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage(f"Write a tweet about: {state['topic']}"),
    ]
    response = llm.invoke(messages)
    log.info("generated tweet: %r", response.text)
    return {"tweet": response.text}


def check_length_of_the_tweet(state: TweetState) -> dict:
    """Node 2: check the tweet with X's official counting rules (emoji count as 2, URLs as 23)."""
    parsed = parse_tweet(state["tweet"])
    log.info(
        "check -> X weightedLength=%s, python len=%s, valid=%s",
        parsed.weightedLength, len(state["tweet"]), parsed.valid,
    )
    return {"valid": parsed.valid}


def conditional_routing(state: TweetState) -> str:
    """Decide the next step: finish if the tweet is valid, otherwise generate again."""
    return "done" if state["valid"] else "retry"


# Build the graph: START -> generate -> check -> (done -> END | retry -> generate)
builder = StateGraph(TweetState)
builder.add_node("generate_tweets", generate_tweets)
builder.add_node("check_length_of_the_tweet", check_length_of_the_tweet)
builder.add_edge(START, "generate_tweets")
builder.add_edge("generate_tweets", "check_length_of_the_tweet")
builder.add_conditional_edges(
    "check_length_of_the_tweet",
    conditional_routing,
    {"retry": "generate_tweets", "done": END},
)
graph = builder.compile()

# AgentCore wrapper: the app receives HTTP calls and passes each one to the entrypoint below.
app = BedrockAgentCoreApp()


@app.entrypoint
def agent_invocation(payload, context):
    """Handle one call. payload is the JSON body, for example {"prompt": "my topic"}."""
    topic = payload.get("prompt", "")
    if not isinstance(topic, str) or not topic.strip():
        return {"error": "Invalid input: 'prompt' must be a non-empty string"}

    log.info("received topic: %r", topic)
    try:
        # recursion_limit=5 caps the retries (about 2 steps per attempt), same as the notebook.
        result = graph.invoke(
            {"topic": topic, "tweet": "", "valid": False},
            config={"recursion_limit": 5},
        )
    except GraphRecursionError:
        log.warning("no tweet within the X limit after the allowed retries")
        return {"error": "No tweet within the X character limit after the allowed retries"}

    return {"tweet": result["tweet"], "valid": result["valid"]}


if __name__ == "__main__":
    app.run()
