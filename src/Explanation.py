
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

class LocalFineTunedLLM:
    def __init__(self, adapter_path="finetune/lora_adapter"):
        BASE = "microsoft/Phi-3-mini-4k-instruct"

        print("[LLM] Loading Fine-Tuned Local Model...")

        self.tokenizer = AutoTokenizer.from_pretrained(adapter_path)

        base_model = AutoModelForCausalLM.from_pretrained(
            BASE,
            torch_dtype=torch.float16,
            device_map="auto"
        )

        self.model = PeftModel.from_pretrained(base_model, adapter_path)
        self.model.eval()

    def invoke(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=True,
            temperature=0.2
        )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def __call__(self, prompt: str) -> str:
        return self.invoke(prompt)




def get_llm(backend="groq", api_key=None):
    key = api_key or _load_groq_key()

    if backend == "local":
        return LocalFineTunedLLM()

    if backend == "groq":
        if not key:
            return MockLLM(reason="No API key")

        try:
            from langchain_groq import ChatGroq
            llm = ChatGroq(
                model="llama-3.1-8b-instant",
                groq_api_key=key,
                temperature=0.2,
                max_tokens=800
            )
            return GroqLLM(llm)
        except Exception as e:
            return MockLLM(reason=str(e))

    return MockLLM(reason="Unknown backend")



def select_best_output(local_output: str, api_output: str) -> str:
    def score(text):
        score = 0
        if "Root Cause" in text: score += 3
        if "Recommendation" in text: score += 2
        if len(text.split()) > 50: score += 1
        return score

    local_score = score(local_output)
    api_score = score(api_output)

    print(f"[Selector] Local: {local_score} | API: {api_score}")

    return local_output if local_score >= api_score else api_output




def run_rca(
    anomaly_logs,
    risk_summary,
    drift_summary,
    correlation_results,
    shap_explanation,
    vector_store,
    llm_backend="groq",
    groq_api_key=None,
    top_shap_dims=None,
    cluster_context=None,
):

    effective_key = groq_api_key or _load_groq_key()

    state_input = {
        "anomaly_logs": anomaly_logs,
        "risk_summary": risk_summary,
        "drift_summary": drift_summary,
        "correlation_results": correlation_results,
        "shap_explanation": shap_explanation,
        "top_shap_dims": top_shap_dims or [],
        "cluster_context": cluster_context or [],
        "context_docs": [],
        "anomaly_analysis": "",
        "root_cause": "",
        "recommendations": [],
        "incident_report": "",
        "error": None,
    }

    
    llm_api = get_llm("groq", api_key=effective_key)

    graph_api = StateGraph(RCAState)

    graph_api.add_node("context", lambda s: context_agent(s, vector_store))
    graph_api.add_node("analysis", lambda s: analysis_agent(s, llm_api))
    graph_api.add_node("rca", lambda s: rca_agent_fn(s, llm_api))
    graph_api.add_node("recommendation_node", lambda s: recommendations_agent(s, llm_api))
    graph_api.add_node("report", lambda s: report_agent(s))

    graph_api.set_entry_point("context")
    graph_api.add_edge("context", "analysis")
    graph_api.add_edge("analysis", "rca")
    graph_api.add_edge("rca", "recommendation_node")
    graph_api.add_edge("recommendation_node", "report")
    graph_api.add_edge("report", END)

    result_api = graph_api.compile().invoke(state_input)

    
    llm_local = get_llm("local")

    graph_local = StateGraph(RCAState)

    graph_local.add_node("context", lambda s: context_agent(s, vector_store))
    graph_local.add_node("analysis", lambda s: analysis_agent(s, llm_local))
    graph_local.add_node("rca", lambda s: rca_agent_fn(s, llm_local))
    graph_local.add_node("recommendation_node", lambda s: recommendations_agent(s, llm_local))
    graph_local.add_node("report", lambda s: report_agent(s))

    graph_local.set_entry_point("context")
    graph_local.add_edge("context", "analysis")
    graph_local.add_edge("analysis", "rca")
    graph_local.add_edge("rca", "recommendation_node")
    graph_local.add_edge("recommendation_node", "report")
    graph_local.add_edge("report", END)

    result_local = graph_local.compile().invoke(state_input)

    
    best_report = select_best_output(
        result_local["incident_report"],
        result_api["incident_report"]
    )

    return {
        "best": best_report,
        "local": result_local["incident_report"],
        "api": result_api["incident_report"]
    }