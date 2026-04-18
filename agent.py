import os
import re
from typing import TypedDict, List
from dotenv import load_dotenv

import chromadb
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# State
class CapstoneState(TypedDict):
    question:      str
    messages:      List[dict]
    route:         str
    retrieved:     str
    sources:       List[str]
    tool_result:   str
    answer:        str
    faithfulness:  float
    eval_retries:  int
    plant_type:    str
    system_type:   str

# RAG Setup
DOCUMENTS = [
    { "id": "doc_001", "topic": "Hydroponics Basics", "text": "Hydroponics is a method of growing plants without soil, using water-based mineral nutrient solutions. For urban apartment dwellers, it offers a space-efficient way to grow herbs and vegetables indoors or on balconies without the mess of soil. It uses up to 90% less water than traditional farming." },
    { "id": "doc_002", "topic": "Nutrient Ratios Overview", "text": "Plants need macronutrients like Nitrogen (N), Phosphorus (P), and Potassium (K) to thrive. In hydroponics, nutrients are delivered directly to the roots. PPM (Parts Per Million) measures the concentration of these nutrients in the water. Maintaining precise nutrient ratios is crucial for avoiding deficiencies." },
    { "id": "doc_003", "topic": "Managing pH in Hydroponics", "text": "The ideal pH range for most hydroponically grown plants is between 5.5 and 6.5. If the pH is too high or too low, plants experience nutrient lockout and cannot absorb essential minerals, leading to stunting and mortality. Use pH UP or pH DOWN solutions to adjust the water acidity." },
    { "id": "doc_004", "topic": "Temperature Control & Heatwaves", "text": "During extreme heat events, such as the Hyderabad heatwaves, hydroponic reservoir temperatures can spike, reducing dissolved oxygen in the water. This leads to root rot. To mitigate this, indoor growers should use shading set-ups for balcony plants, add ice packs to the reservoir, or use chillers." },
    { "id": "doc_005", "topic": "Lighting Requirements", "text": "High-rise apartments often suffer from inconsistent natural lighting. For successful urban micro-farming, supplement natural light with full-spectrum LED grow lights. Most fruiting plants need 12-16 hours of light per day, whereas leafy greens can thrive on 10-12 hours." },
    { "id": "doc_006", "topic": "System Types: Kratky vs DWC", "text": "The Kratky method is passive and doesn't require electricity, making it ideal for beginners. Deep Water Culture (DWC) uses an air pump to oxygenate the nutrient solution, resulting in faster growth but requires a power source. Both are suitable for high-rise balconies." },
    { "id": "doc_007", "topic": "Common Plant Diseases", "text": "Root rot is the most common disease in urban hydroponics, characterized by brown, slimy roots and a foul smell. It's caused by a lack of oxygen in the water, often due to high temperatures. Powdery mildew is another issue caused by poor air circulation in enclosed apartments." },
    { "id": "doc_008", "topic": "Seedling Care and Transplanting", "text": "Start seeds in Rockwool cubes or coco coir plugs. Wait until the roots are visible outside the starter plug before transferring them to your main hydroponic system. Keep the nutrient concentration at half strength for the first week after transplanting to avoid burning the young roots." },
    { "id": "doc_009", "topic": "Troubleshooting Nutrient Lockout", "text": "Nutrient lockout occurs when the EC (Electrical Conductivity) is too high or the pH is out of balance. Symptoms include yellowing leaves and stunted growth despite adequate nutrients in the tank. The solution is to completely flush the system with plain, pH-balanced water for 24 hours." },
    { "id": "doc_010", "topic": "Water Quality and Filtering", "text": "Urban tap water often contains high levels of chlorine and chloramine, which can harm plant roots and beneficial microbes. Always let tap water sit for 24 hours to off-gas chlorine, or use an RO (Reverse Osmosis) filter to obtain a pure baseline before adding any hydroponic nutrients." }
]

def make_agent():
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    
    client = chromadb.Client()
    try: client.delete_collection("capstone_kb")
    except: pass
    collection = client.create_collection("capstone_kb")

    texts = [d["text"] for d in DOCUMENTS]
    collection.add(
        documents=texts,
        embeddings=embedder.encode(texts).tolist(),
        ids=[d["id"] for d in DOCUMENTS],
        metadatas=[{"topic": d["topic"]} for d in DOCUMENTS]
    )

    FAITHFULNESS_THRESHOLD = 0.7
    MAX_EVAL_RETRIES       = 2

    # Graph Nodes
    def memory_node(state: CapstoneState) -> dict:
        msgs = state.get("messages", [])
        msgs = msgs + [{"role": "user", "content": state["question"]}]
        if len(msgs) > 6:
            msgs = msgs[-6:]
        return {"messages": msgs}

    def router_node(state: CapstoneState) -> dict:
        question = state["question"]
        
        # Guarantee calculator execution when volumes are mentioned
        import re
        if re.search(r'\d+\.?\d*\s*l(iters?)?', question.lower()):
            return {"route": "tool"}
            
        messages = state.get("messages", [])
        recent   = "; ".join(f"{m['role']}: {m['content'][:60]}" for m in messages[-3:-1]) or "none"
        prompt = f"""You are a router. Options:
- retrieve: search the KB
- memory_only: answer from conversation history
- tool: use calculator for nutrient calculations containing phrases like 'liters'

Recent: {recent}
Question: {question}

Reply with ONLY one word: retrieve / memory_only / tool"""
        decision = llm.invoke(prompt).content.strip().lower()
        if "memory" in decision: decision = "memory_only"
        elif "tool" in decision: decision = "tool"
        else: decision = "retrieve"
        return {"route": decision}

    def retrieval_node(state: CapstoneState) -> dict:
        q_emb   = embedder.encode([state["question"]]).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=3)
        chunks  = results["documents"][0]
        topics  = [m["topic"] for m in results["metadatas"][0]]
        context = "\\n\\n---\\n\\n".join(f"[{topics[i]}]\\n{chunks[i]}" for i in range(len(chunks)))
        return {"retrieved": context, "sources": topics}

    def skip_retrieval_node(state: CapstoneState) -> dict:
        return {"retrieved": "", "sources": []}

    def tool_node(state: CapstoneState) -> dict:
        question = state["question"].lower()
        tool_result = ""
        try:
            liter_match = re.search(r'(\d+(\.\d+)?)\s*l(iters?)?', question)
            if "nutrient" in question and liter_match:
                liters = float(liter_match.group(1))
                tool_result = f"Nutrient Calculator: For {liters} liters of water, add {liters * 2.0}ml of Part A and {liters * 2.0}ml of Part B."
            elif "ph" in question and "down" in question and liter_match:
                liters = float(liter_match.group(1))
                tool_result = f"pH Calculator: For {liters} liters of water, add {liters * 0.5}ml of pH Down."
            else:
                calc_match = re.search(r'(\d+\.?\d*\s*[\+\-\*\/]\s*\d+\.?\d*)', question)
                if calc_match:
                    res = eval(calc_match.group(1))
                    tool_result = f"Calculator result: {calc_match.group(1)} = {res}"
                else:
                    tool_result = "Calculator tool could not interpret. Specify liters."
        except Exception:
            tool_result = "Error avoided."
        return {"tool_result": tool_result}

    def answer_node(state: CapstoneState) -> dict:
        question    = state["question"]
        retrieved   = state.get("retrieved", "")
        tool_result = state.get("tool_result", "")
        messages    = state.get("messages", [])
        eval_retries= state.get("eval_retries", 0)

        context_parts = []
        if retrieved: context_parts.append(f"KNOWLEDGE BASE:\\n{retrieved}")
        if tool_result: context_parts.append(f"TOOL RESULT:\\n{tool_result}")
        context = "\\n\\n".join(context_parts)

        if context:
            system_content = f"""You are Sky-Farmer, an Urban Hydroponics assistant.
The context below contains outputs directly fetched from your custom internal tools and calculators or knowledge sets. 

RULES:
1. Accept the tool's calculation output completely and repeat its exact answer back to the user without attempting to redo the math yourself. If the context says "For X liters, add Y ml", just tell the user "You should add Y ml".
2. If the user asks a question and the answer is NOT strictly contained within the context provided below, you MUST reply with exactly this sentence and nothing else: "I don't have that information. Call 1-800-SKY-FARM."

Context:
{context}"""
        else:
            system_content = "You are Sky-Farmer. Use conversation history."
            
        if eval_retries > 0:
            system_content += "\n\nIMPORTANT: Use the provided context (Tool math or KB facts) exactly as provided. If the information isn't there, say ONLY: \"I don't have that information. Call 1-800-SKY-FARM.\""

        lc_msgs = [SystemMessage(content=system_content)]
        for msg in messages[:-1]:
            lc_msgs.append(HumanMessage(content=msg["content"]) if msg["role"] == "user" else AIMessage(content=msg["content"]))
        lc_msgs.append(HumanMessage(content=question))

        response = llm.invoke(lc_msgs)
        return {"answer": response.content}

    def eval_node(state: CapstoneState) -> dict:
        answer   = state.get("answer", "")
        context  = state.get("retrieved", "")[:500]
        retries  = state.get("eval_retries", 0)
        if not context: return {"faithfulness": 1.0, "eval_retries": retries + 1}
        prompt = f"Rate faithfulness 0.0 to 1.0.\\nContext: {context}\\nAnswer: {answer[:300]}"
        try:
            score = float(llm.invoke(prompt).content.strip().split()[0].replace(",", "."))
            score = max(0.0, min(1.0, score))
        except: score = 0.5
        return {"faithfulness": score, "eval_retries": retries + 1}

    def save_node(state: CapstoneState) -> dict:
        messages = state.get("messages", [])
        messages = messages + [{"role": "assistant", "content": state["answer"]}]
        return {"messages": messages}

    def route_decision(state: CapstoneState) -> str:
        route = state.get("route", "retrieve")
        if route == "tool": return "tool"
        if route == "memory_only": return "skip"
        return "retrieve"

    def eval_decision(state: CapstoneState) -> str:
        score   = state.get("faithfulness", 1.0)
        retries = state.get("eval_retries", 0)
        if score >= FAITHFULNESS_THRESHOLD or retries >= MAX_EVAL_RETRIES: return "save"
        return "answer"

    graph = StateGraph(CapstoneState)
    graph.add_node("memory", memory_node)
    graph.add_node("router", router_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("skip", skip_retrieval_node)
    graph.add_node("tool", tool_node)
    graph.add_node("answer", answer_node)
    graph.add_node("eval", eval_node)
    graph.add_node("save", save_node)

    graph.set_entry_point("memory")
    graph.add_edge("memory", "router")
    graph.add_conditional_edges("router", route_decision, {"retrieve": "retrieve", "skip": "skip", "tool": "tool"})
    graph.add_edge("retrieve", "answer")
    graph.add_edge("skip", "answer")
    graph.add_edge("tool", "answer")
    graph.add_edge("answer", "eval")
    graph.add_conditional_edges("eval", eval_decision, {"answer": "answer", "save": "save"})
    graph.add_edge("save", END)

    app = graph.compile(checkpointer=MemorySaver())
    return app, embedder, collection
