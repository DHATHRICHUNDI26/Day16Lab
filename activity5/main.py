import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

class AgentState(TypedDict):
    messages: list
    selected_worker: str
    worker_result: str
    worker_log: list
def supervisor(state: AgentState):
    question = state["messages"][-1].content

    response = llm.invoke([
        ("system", """
        You are a supervisor agent.
        Route the request to exactly one worker.

        Choose researcher for research and information-based questions.
        Choose math for calculations and numerical problems.

        Reply with only one word:
        researcher or math.
        """),
        ("human", question)
    ])

    content = response.content

    if isinstance(content, list):
        content = "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        )

    worker = content.strip().lower()

    if worker not in ["researcher", "math"]:
        worker = "researcher"

    return {"selected_worker": worker}
def researcher(state: AgentState):
    question = state["messages"][-1].content

    response = llm.invoke([
        ("system", """
        You are a research specialist.
        Answer research and knowledge-based questions
        clearly and accurately.
        Do not invent facts or sources.
        """),
        ("human", question)
    ])

    return {
        "worker_result": response.content,
        "worker_log": ["researcher"]
    }
def math_worker(state: AgentState):
    question = state["messages"][-1].content

    response = llm.invoke([
        ("system", """
        You are a mathematics specialist.
        Solve numerical problems accurately.
        Show the calculation steps where appropriate.
        """),
        ("human", question)
    ])

    return {
        "worker_result": response.content,
        "worker_log": ["math"]
    }
def route_worker(state: AgentState):
    return state["selected_worker"]
from langchain_core.messages import AIMessage

def combine_results(state: AgentState):
    return {
        "messages": [
            AIMessage(content=state["worker_result"])
        ]
    }


builder = StateGraph(AgentState)

builder.add_node("supervisor", supervisor)
builder.add_node("researcher", researcher)
builder.add_node("math", math_worker)
builder.add_node("combine", combine_results)

builder.add_edge(START, "supervisor")

builder.add_conditional_edges(
    "supervisor",
    route_worker,
    {
        "researcher": "researcher",
        "math": "math"
    }
)

builder.add_edge("researcher", "combine")
builder.add_edge("math", "combine")
builder.add_edge("combine", END)

app = builder.compile()


test_prompts = [
    "Explain the importance of artificial intelligence.",
    "Calculate 125 multiplied by 48.",
    "What are the major applications of machine learning?"
]

for i, prompt in enumerate(test_prompts, 1):

    result = app.invoke({
        "messages": [HumanMessage(content=prompt)],
        "selected_worker": "",
        "worker_result": "",
        "worker_log": []
    })

    print(f"\nTest {i}: {prompt}")
    print("Worker:", result["selected_worker"])
    print("Worker Log:", result["worker_log"])
    print("Response:", result["messages"][-1].content)