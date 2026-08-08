# sequential workflow
import os
from typing  import TypedDict

# Lets create the state first
class pipelinestate(TypedDict):
    raw_input : str
    edited_text : str
    script_text : str
    final_output : str

from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile" , temperature=0.7) 

def editor_node(state : pipelinestate) -> dict:
    """Stage 1: Cleans up grammer , removes typos, and refines the tone."""

    prompt = (
        "You are an expert copyeditor, Clean up the following raw text."
        "Fix any grammatical errors, spelling mistakes, and smooth out the transition flow"
        "while keeping the core message intact. Return only the edited text.\n\n"
        f"Text:\n{state['raw_input']}"
    )
    response = llm.invoke(prompt)

    return {"edited_text" : response.content.strip()}

def scriptwriter_node(state : pipelinestate) -> dict:
    """Stage 2: Formates the clean text into an engaging video script style."""
    print("\n--- [stage 2] Executing Scriptwriter Node ---")

    prompt = (
        "You are a charismatic You Tube content creator. Take this edited text and transform "
        "it into a highly engaging, punchy, conversational video script hook. Make it sound "
        "like a real person speaking passionately. Return only the script content.\n\n"
        f"Edited_text:\n{state['edited_text']}"
    )

    response = llm.invoke(prompt)
    return {"script_text":response.content.strip()}

def translated_node(state: pipelinestate) -> dict:
    """Stage 3: Translates the script into natural flowing Hinglish."""
    print("\n--- [Stage 3] Executing Hinglish Translator Node ---")

    prompt = (
        "You are an expert content localizer for the the Indian market. Take the following script"
        "and convert it into natural, flowing 'Hinglish'. Do not simply translate it sentences - by - sentence"
        "or repeat information. Alternating comfortably between Hindi and English phrases just like "
        "an intellectual tech educator would speak naturally on a live stream. keep the enrgy high"
        f"Script:\n{state['script_text']}"
    )

    response = llm.invoke(prompt)
    return {"final_output":response.content.strip()}

# now your state and nodes are ready and it is time to create the graph
# and for creating the graph you have to connect these nodes and for that you have
# to use the edges
# edges are very important to create the workflows

from langgraph.graph import StateGraph , START , END

#create the graph
graph = StateGraph(pipelinestate)

#and the nodes in our graph

graph.add_node("editor",editor_node)
graph.add_node("scriptwriter",scriptwriter_node)
graph.add_node("translator",translated_node)

#Add edges (sequential - one after another)
graph.add_edge(START,"editor")
graph.add_edge("editor","scriptwriter")
graph.add_edge("scriptwriter","translator")
graph.add_edge("translator",END)

# Compile the graph
app = graph.compile()
result = app.invoke({
    "raw_input" : "AI Agents are the future of the tech. They can think, plan, and act on their own. Langgraph helps you build these agents with proper control and memory."
})


# output
print("your result are :- \n\n")
print(result['final_output'])