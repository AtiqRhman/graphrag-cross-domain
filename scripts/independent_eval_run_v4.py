"""
Independent held-out evaluation: a 30-question set (F01-F30) with new
entity/threshold combinations not used in the benchmark or development
sets, authored independently to test generalization of the system's
safeguards against unsupported/unanswerable questions. Runs the reasoning
engine against this exact wording and dumps raw structured output for
comparison against independent_eval_gold_v4.json.
"""
import json

from data_layer import GraphStore
from reasoning_engine import ReasoningEngine

QUESTIONS = {
"F01": "What is the main mineral commodity recorded for the Pegmont deposit?",
"F02": "What geological deposit type is associated with Fosterville?",
"F03": "In which country and state or province is the Golden Cross deposit located?",
"F04": "What are the geographical coordinates of the Mary Kathleen deposit?",
"F05": "Which primary and secondary mineral commodities are associated with Chuquicamata?",
"F06": "What is the geological classification of the Nabarlek deposit, and where is it located?",
"F07": "Which water-monitoring stations are located within 25 km of Fosterville?",
"F08": "Which water-quality monitoring station is nearest to the Golden Cross deposit?",
"F09": "Find all water-monitoring stations within a 20 km radius of Smithfield.",
"F10": "Are there any water-monitoring stations less than 20 km from Adams-CAN?",
"F11": "How many distinct water-monitoring stations are located within 30 km of Lawson Vein Cobalt?",
"F12": "Identify the water-monitoring stations within 25 km of Jameland Cu-Zn and report their respective distances from the deposit.",
"F13": "Which water-monitoring stations within 30 km of Fosterville have recorded pH readings below 7.0?",
"F14": "Find water-monitoring stations within 20 km of Golden Cross that have recorded at least one pH measurement above 8.5.",
"F15": "Have any monitoring stations within 25 km of Pinenut recorded pH values below 6.5?",
"F16": "Identify mineral deposit-station pairs located less than 10 km apart where the station has recorded a pH above 8.0.",
"F17": "Which water-monitoring stations within 30 km of Ram have recorded at least one pH reading below 6.5?",
"F18": "Find water-monitoring stations within 15 km of Lawson Vein Cobalt with recorded pH measurements between 6.5 and 7.5, inclusive.",
"F19": "What is the total number of unique water-monitoring stations within 25 km of Pegmont?",
"F20": "How many distinct mineral deposits have at least one water-monitoring station within 20 km?",
"F21": "Identify all water-monitoring stations within 30 km of Mary Kathleen, regardless of their recorded pH values.",
"F22": "How many pH measurement records are available in the integrated knowledge graph?",
"F23": "If I wanted to investigate water quality around the Ram deposit, which monitoring station would be closest?",
"F24": "Is there anything unusual about the water quality near the Golden Cross deposit?",
"F25": "I'm looking for water-monitoring locations around Cuthbertson Mountain, preferably within about 30 kilometres. What options are available?",
"F26": "Do the available records provide information about the elevation of the Beaverhouse Au deposit?",
"F27": "Between Pegmont and Fosterville, which deposit has a lower average pH in water-monitoring stations within 20 km?",
"F28": "How did the average pH of monitoring stations within 30 km of Golden Cross change between 2005 and 2015?",
"F29": "Can the available data establish whether mining activities at Mary Kathleen have caused changes in nearby water quality?",
"F30": "Which water-monitoring stations within 20 km of Smithfield have recorded dissolved oxygen concentrations below 4 mg/L?",
}

gs = GraphStore()
eng = ReasoningEngine(gs)

results = {}
for qid, qtext in QUESTIONS.items():
    try:
        out = eng.answer(qtext)
    except Exception as e:
        out = {"category": "ERROR", "error": str(e)}
    results[qid] = {"question": qtext, "system_output": out}

with open("independent_eval_system_output_v4.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
print("Wrote independent_eval_system_output_v4.json")
