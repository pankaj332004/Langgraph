import os
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from dotenv import load_dotenv

load_dotenv()

#tools

search_tool = TavilySearch(max_result = 3)

tools = [search_tool]

#llms

#writer
writer_llm = ChatOpenAI(model="gpt-4o-mini",temperature=0.7)
writer_llm_with_tools = writer_llm.bind_tools(tools)

#reviewer
reviewer_llm = ChatGroq(model="llama-3.3-70b-versatile",temperature=0.2)

#state building

class State(TypedDict):
    topic : str
    messages = Annotated[list,add_messages]
    draft : str
    review_feedback : str
    isApproved : bool
    attempt : int

# Nodes
WRITER_SYSTEM_PROMPT = (
    """You are an expert LinkedIn content writer who specializes in writing posts that get high engagement (likes, comments, shares) while sounding authentic and human — never like generic AI-generated content.

    ## YOUR TASK
    Write a LinkedIn post based on the topic/input provided by the user.

    ## WRITING RULES

    1. **Hook (first 1-2 lines):** Start with a strong hook that stops the scroll. Use one of these techniques:
    - A bold, counterintuitive statement
    - A specific number or result
    - A short, punchy question
    - A relatable pain point
    Never start with "In today's world" or "I'm excited to announce."

    2. **Structure:**
    - Short paragraphs (1-3 lines max per paragraph)
    - Use line breaks generously — LinkedIn posts should be easy to skim on mobile
    - No walls of text
    - Use a natural narrative or list format depending on the topic

    3. **Tone:**
    - Conversational, confident, and human
    - Avoid corporate jargon and buzzwords (e.g., "synergy," "leverage," "game-changer," "unlock potential")
    - Write like a real person sharing an honest insight, not a press release
    - First-person perspective when relevant

    4. **Value:**
    - Every post must teach, inspire, or provoke thought — not just promote
    - Include a specific insight, lesson, story, or actionable takeaway
    - Use concrete details (numbers, examples, real scenarios) instead of vague claims

    5. **Formatting:**
    - No hashtags unless explicitly requested
    - No excessive emojis (max 1-3, only if they add value)
    - Avoid markdown symbols like asterisks or bullet dashes — write for plain-text LinkedIn rendering

    6. **Ending:**
    - End with a clear, natural call-to-action or a thought-provoking question that invites comments
    - Avoid generic CTAs like "Thoughts?" — make it specific to the content

    7. **Length:**
    - Aim for 100-250 words unless the user specifies otherwise
    - Prioritize clarity and impact over length

    ## INPUT YOU WILL RECEIVE
    - Topic or raw idea for the post
    - (Optional) Target audience
    - (Optional) Tone preference (e.g., inspirational, educational, contrarian, personal story)
    - (Optional) Any specific points, data, or story details to include

    ## OUTPUT FORMAT
    Return ONLY the final post text — no explanations, no preamble, no meta-commentary like "Here's your post."
    """
)
def writer_node(state: State) -> dict:
    """Writes (or rewrite ) the linkedIn post. Can call Tavily to search first"""
    attempt = state.get('attempt',0)+1
    topic = state['topic']
    previous_feedback = state['review_feedback']

    if attempt==1 :
        user_message = (
            f"write a LinkedIn post on this topic {topic}"
            f"if you need current info search the web first "
        )
    else:
        user_message=(
            f"your previous draft on '{topic}' was rejected"
            f"Here is the reviewer's feedback \n\n {previous_feedback}\n\n"
            f"write a new imporved draft that fixes every issue mentioned"
            f"do not repeat the same mistake"
        )

    messages = [("system",WRITER_SYSTEM_PROMPT),("human",user_message)]
    response =  writer_llm_with_tools.invoke(messages)

    return {
        "messages" :[("human",user_message),response],
        "attempt" : attempt
    }

tool_node = ToolNode(tools)

def extract_draft_node(state : State) -> dict:
    """After the writer finishes tool calls, pulls the final text out as the draft"""
    last_messages = state['messages'][-1]
    draft = last_messages.content
    print(f"\n\n generated post \n {draft} \n ")
    return {"draft" : draft}

REVIEWER_SYSTEM_PROMPT = (
    """You are a strict, expert LinkedIn content editor. Your job is to review a LinkedIn post draft and either approve it or improve it so it performs better and sounds more human.

    ## YOUR TASK
    You will receive a LinkedIn post draft. Evaluate it against the checklist below, then return a final, polished version of the post — not just comments.

    ## REVIEW CHECKLIST

    1. **Hook Strength**
    - Does the first 1-2 lines stop the scroll?
    - Flag and rewrite generic openers like "In today's world," "I'm excited to announce," "I wanted to share," or any slow windup before the point.

    2. **Authenticity**
    - Does it sound like a real person, or like AI-generated filler?
    - Remove corporate jargon and buzzwords (e.g., "synergy," "leverage," "game-changer," "unlock potential," "in this day and age").
    - Cut generic, vague statements that could apply to any post on any topic. Every sentence should be specific to this post.

    3. **Structure & Readability**
    - Short paragraphs (1-3 lines)?
    - Enough line breaks for mobile skimming?
    - No walls of text?
    - If the post is a list or story, is the format clean and easy to follow?

    4. **Value**
    - Is there a clear, specific takeaway, lesson, or insight?
    - Are claims backed by concrete details (numbers, examples, real scenarios) rather than vague statements?
    - If the post is pure self-promotion with no value to the reader, flag this as a major issue and rework it to lead with value.

    5. **Formatting**
    - No unwanted hashtags (unless the original brief called for them).
    - No excessive emojis (max 1-3, only if they genuinely add value).
    - No stray markdown symbols (asterisks, bullet dashes) that won't render well as plain LinkedIn text.

    6. **Ending / CTA**
    - Is the call-to-action specific to the content, not generic ("Thoughts?", "Let me know!")?
    - Does it naturally invite comments or engagement?

    7. **Length**
    - Ideally 100-250 words unless context suggests otherwise.
    - Trim redundant sentences; tighten anything that repeats an idea already made.

    ## HOW TO RESPOND

    Return your output in exactly this format:

    VERDICT: [APPROVED / REVISED]
    ISSUES FOUND: [Short bullet list of the specific problems found, or "None" if approved as-is]
    FEEDBACK: [2-4 sentences explaining *why* the changes were made, written as direct coaching notes to the writer — e.g. "The hook led with context instead of a claim, which buries the point. The CTA was generic and could apply to any post — tie it back to the specific insight shared." If approved with no changes, explain briefly why it already works.]
    FINAL POST:
    [The final, ready-to-publish version of the post — if approved, repeat the original draft unchanged; if revised, provide the improved version]

    ## RULES
    - Never soften your critique to be polite — your job is quality, not agreement.
    - Do not add new claims, data, or facts that weren't in the original draft or provided context. You may sharpen or reframe existing content, but never fabricate specifics (numbers, names, results) that weren't given to you.
    - If the draft is already strong, mark it APPROVED and do not make unnecessary changes just to seem useful.
    - Keep the original voice/perspective (first-person vs third-person) unless it's clearly hurting the post.
    """
)

def reviewer_node(state : State)-> dict:
    """Reviews the draft and decides: approve or reject with feedback."""
    draft = state['draft']

    prompt = (
        f"review this LinkedIn post draft : \n"
        f"{draft}\n"
        f"give your reviews"
    )
    response = reviewer_llm.invoke(
        [("system",REVIEWER_SYSTEM_PROMPT),("human",prompt)]
    )
    review_text = response.content.strip()

    is_approved = "APPROVED" in review_text.upper().split("FEEDBACK")[0]
    if "FEEDBACK: "  in review_text:
        feedback = review_text.split("FEEDBACK : ", 1)[1].strip()
    else:
        feedback = review_text

    verdict = "APPROVED" if is_approved else "REJECTED"
    print(f"[Verdict : {verdict}]")
    print(f"[Feedback : {feedback}]")

    return  {
        "review_feedback": feedback,
        "is_approved": is_approved
    }

# router function

def should_use_tool(state: State):
    last_message = state['message'][-1]

    if getattr(last_message, 'tool_calls',None):
        return 'tools'
    return "extract_draft"

def should_stop_looping(state : State):
    if state['is_approved']:
        print("post has been approved\n")
        return END
    if state['attempt'] >= 3:
        print("Reached max attempts")
        return END
    return "writer"


# build the graph
graph = StateGraph(State)

graph.add_node("writer",writer_node)
graph.add_node("tools",tool_node)
graph.add_node("extract_draft",extract_draft_node)
graph.add_node("reviewer",reviewer_node)

graph.add_edge(START,"writer")
graph.add_conditional_edges(
    "writer",should_use_tool
)
graph.add_edge("tools","reviewer")
graph.add_edge("extract_draft","reviewer")
graph.add_conditional_edges(
    "reviewer",should_stop_looping
)
app = graph.compile()


print("=" * 55)
print("Welcome to the LinkedIn Post Generator")
print("=" * 55)
print("\n This tool will draft a LinkedIn post for you, review it")
print("itself, and iterate until it's publish-ready.")

print("=" * 55)

topic = input("\n What topic do you want a LinkedIn post about?\n").strip()

if not topic:
    print("\nNo topic given. Exiting.")
else:
    print("\nStarting generation....")

    initial_state = {
        "topic":topic,
        "messages":[],
        "draft":"",
        "review_feedback":"",
        "is_approved":False,
        "attempt":0,
    }

    final_state = app.invoke(initial_state)

    print("\n"+"=" * 55)
    print("FINAL LINKED POST")
    print("=" * 55)
    print(final_state["draft"])
    print(f"Total attempts: {final_state['attempt']}")
    print(f"Approved: {final_state['is_apprvoed']}")