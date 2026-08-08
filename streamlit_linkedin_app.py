import os
from typing import TypedDict, Annotated

import streamlit as st
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------------------------
# Streamlit page config (must be the first Streamlit call)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="LinkedIn Post Generator",
    page_icon="📝",
    layout="centered",
)

# tools
search_tool = TavilySearch(max_results=3)  # FIX: was "max_result" (wrong kwarg name)

tools = [search_tool]

# llms

# writer
writer_llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0.7)
writer_llm_with_tools = writer_llm.bind_tools(tools)

# reviewer
reviewer_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)

# state building

class State(TypedDict):
    topic: str
    messages: Annotated[list, add_messages]  # FIX: was "=" instead of ":" — this was the crash
    draft: str
    review_feedback: str
    is_approved: bool   # FIX: renamed from "isApproved" to match usage everywhere
    attempt: int

# Nodes
WRITER_SYSTEM_PROMPT = """You are an expert LinkedIn content writer who specializes in writing posts that get high engagement (likes, comments, shares) while sounding authentic and human — never like generic AI-generated content.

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


def writer_node(state: State) -> dict:
    """Writes (or rewrites) the LinkedIn post. Can call Tavily to search first."""
    existing_messages = state.get("messages", [])

    # FIX: if we're coming back from a tool call, continue the SAME conversation
    # instead of starting a brand new one — otherwise the model loses the
    # search results it just asked for.
    if existing_messages and getattr(existing_messages[-1], "type", None) == "tool":
        response = writer_llm_with_tools.invoke(
            [("system", WRITER_SYSTEM_PROMPT)] + existing_messages
        )
        return {"messages": [response]}

    attempt = state.get('attempt', 0) + 1
    topic = state['topic']
    previous_feedback = state.get('review_feedback', "")

    if attempt == 1:
        user_message = (
            f"Write a LinkedIn post on this topic: {topic}. "
            f"If you need current info, search the web first."
        )
    else:
        user_message = (
            f"Your previous draft on '{topic}' was rejected. "
            f"Here is the reviewer's feedback:\n\n{previous_feedback}\n\n"
            f"Write a new, improved draft that fixes every issue mentioned. "
            f"Do not repeat the same mistakes."
        )

    response = writer_llm_with_tools.invoke(
        [("system", WRITER_SYSTEM_PROMPT), ("human", user_message)]
    )

    return {
        "messages": [HumanMessage(content=user_message), response],
        "attempt": attempt
    }


tool_node = ToolNode(tools)


def extract_text(content) -> str:
    """Normalizes an LLM message's .content into a plain string.

    Groq/OpenAI-style models return content as a plain string.
    Gemini 3.x returns content as a list of parts, e.g.
    [{'type': 'text', 'text': '...', 'extras': {'signature': '...'}}]
    This pulls out just the text and ignores everything else (like signatures).
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content)


def extract_draft_node(state: State) -> dict:
    """After the writer finishes tool calls, pulls the final text out as the draft."""
    if not state.get("messages"):
        return {"draft": ""}
    last_message = state["messages"][-1]
    draft = extract_text(getattr(last_message, "content", ""))
    print(f"\n\n generated post \n {draft} \n ")
    return {"draft": draft}


REVIEWER_SYSTEM_PROMPT = """You are a strict, expert LinkedIn content editor. Your job is to review a LinkedIn post draft and either approve it or improve it so it performs better and sounds more human.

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


def _extract_section(text: str, start_marker: str, end_markers: list) -> str:
    """Pulls out the text between start_marker and the nearest end_marker (or end of text)."""
    if start_marker not in text:
        return ""
    start = text.index(start_marker) + len(start_marker)
    rest = text[start:]
    end = len(rest)
    for marker in end_markers:
        idx = rest.find(marker)
        if idx != -1:
            end = min(end, idx)
    return rest[:end].strip()


def reviewer_node(state: State) -> dict:
    """Reviews the draft and decides: approve or reject with feedback."""
    draft = extract_text(state['draft'])  # in case draft ever ends up non-string

    prompt = (
        f"Review this LinkedIn post draft:\n"
        f"{draft}\n"
        f"Give your review."
    )
    response = reviewer_llm.invoke(
        [("system", REVIEWER_SYSTEM_PROMPT), ("human", prompt)]
    )
    review_text = response.content.strip()

    is_approved = "APPROVED" in review_text.upper().split("ISSUES FOUND")[0]

    # FIX: pull FEEDBACK and FINAL POST out as separate, clean sections instead
    # of one blob that mixed both together.
    feedback = _extract_section(review_text, "FEEDBACK:", ["FINAL POST:"])
    final_post = _extract_section(review_text, "FINAL POST:", [])

    if not feedback:
        feedback = review_text
    # FIX: carry the reviewer's cleaned-up FINAL POST forward as the new draft,
    # so both the next loop iteration and the final printout use the polished
    # version instead of the writer's original (possibly messy) draft.
    updated_draft = final_post if final_post else draft

    verdict = "APPROVED" if is_approved else "REJECTED"
    print(f"[Verdict : {verdict}]")
    print(f"[Feedback : {feedback}]")

    return {
        "review_feedback": feedback,
        "is_approved": is_approved,
        "draft": updated_draft,
    }


# router functions

def should_use_tool(state: State):
    """Router: decide whether to call tools or extract draft."""
    if not state.get("messages"):
        return "extract_draft"
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "extract_draft"


def should_stop_looping(state: State):
    if state['is_approved']:
        print("post has been approved\n")
        return END
    if state['attempt'] >= 3:
        print("Reached max attempts")
        return END
    return "writer"


# build the graph
@st.cache_resource(show_spinner=False)
def build_graph():
    graph = StateGraph(State)

    graph.add_node("writer", writer_node)
    graph.add_node("tools", tool_node)
    graph.add_node("extract_draft", extract_draft_node)
    graph.add_node("reviewer", reviewer_node)

    graph.add_edge(START, "writer")
    graph.add_conditional_edges("writer", should_use_tool)
    graph.add_edge("tools", "writer")          # FIX: was "tools" -> "reviewer" (skipped synthesis step)
    graph.add_edge("extract_draft", "reviewer")
    graph.add_conditional_edges("reviewer", should_stop_looping)

    return graph.compile()


app = build_graph()

# ------------------------------------------------------------------
# Streamlit UI
# ------------------------------------------------------------------

st.markdown(
    """
    <style>
    .post-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.5rem;
        white-space: pre-wrap;
        font-size: 1rem;
        line-height: 1.55;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .verdict-approved {
        display: inline-block;
        padding: 3px 12px;
        border-radius: 999px;
        background-color: #dcfce7;
        color: #15803d;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .verdict-revised {
        display: inline-block;
        padding: 3px 12px;
        border-radius: 999px;
        background-color: #ffedd5;
        color: #c2410c;
        font-weight: 600;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📝 LinkedIn Post Generator")
st.caption("A writer agent drafts the post, a reviewer agent critiques it, and they iterate until it's publish-ready (max 3 attempts).")

topic = st.text_input(
    "What topic do you want a LinkedIn post about?",
    placeholder="e.g. why most machine learning projects fail",
)

generate_clicked = st.button("🚀 Generate Post", type="primary", use_container_width=True)

if generate_clicked:
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        initial_state = {
            "topic": topic.strip(),
            "messages": [],
            "draft": "",
            "review_feedback": "",
            "is_approved": False,
            "attempt": 0,
        }

        st.divider()
        progress_container = st.container()
        final_state = None

        with st.spinner("Writing and reviewing your post..."):
            for step in app.stream(initial_state, stream_mode="values"):
                final_state = step

                attempt = step.get("attempt", 0)
                draft = step.get("draft", "")
                feedback = step.get("review_feedback", "")
                is_approved = step.get("is_approved", False)

                with progress_container:
                    if draft:
                        with st.expander(f"✍️ Attempt {attempt} — Draft", expanded=False):
                            st.markdown(f'<div class="post-card">{draft}</div>', unsafe_allow_html=True)

                    if feedback:
                        badge_class = "verdict-approved" if is_approved else "verdict-revised"
                        badge_text = "APPROVED" if is_approved else "NEEDS REVISION"
                        with st.expander(f"🔎 Attempt {attempt} — Review", expanded=False):
                            st.markdown(
                                f'<span class="{badge_class}">{badge_text}</span>',
                                unsafe_allow_html=True,
                            )
                            st.write(feedback)

        st.divider()
        st.subheader("Final Post")

        if final_state:
            final_draft = final_state.get("draft", "")
            approved = final_state.get("is_approved", False)
            total_attempts = final_state.get("attempt", 0)

            badge_class = "verdict-approved" if approved else "verdict-revised"
            badge_text = "APPROVED ✅" if approved else "MAX ATTEMPTS REACHED ⚠️"

            st.markdown(
                f'<span class="{badge_class}">{badge_text}</span> &nbsp; '
                f'<span style="color:#64748b;">Total attempts: {total_attempts}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f'<div class="post-card">{final_draft}</div>', unsafe_allow_html=True)

            st.download_button(
                "📋 Download post as .txt",
                data=final_draft,
                file_name="linkedin_post.txt",
                mime="text/plain",
                use_container_width=True,
            )
