import json
import random


def generate_diagnostic_report(student_id, predicted_prob):
    """
    Simulates a White-box pedagogical diagnostic report by bridging 
    the numerical prediction probabilities with interpretable semantic priors 
    extracted from the RAG knowledge base. (Demonstrates HITL integration).
    """
    print(f"[{'='*50}]")
    print(f"[Diagnostic Report] AI Pedagogical Evaluation | Student ID: {student_id}")
    print(f"[{'='*50}]")
    
    print(f"[Baseline DKT Output] Next-step prediction probability: {predicted_prob:.2f}")
    print(f"[{'-'*50}]")
    
    print("[Proposed RAG-DKT Engine] Interpretable Semantic Tracing:")
    
    try:
        with open("math_knowledge_base.json", encoding="utf-8") as f:
            kb = json.load(f)
            
        # Filter arbitrary tags to extract meaningful domain concepts for demonstration
        valid_skills = [item for item in kb if len(str(item["skill_name"])) > 5 and "Knowledge_Point" not in str(item["skill_name"])]
        
        # Stochastically sample an authentic test concept
        skill_info = random.choice(valid_skills)
        skill_name = skill_info["skill_name"]
        text = skill_info["pedagogical_text"]
        
        print(f"  => [Target Concept Examined]: {skill_name}")
        
        if predicted_prob < 0.5:
            print("  => [Alert] High risk of failure detected on this concept.")
            print("  => [Semantic Attribution] Trace retrieved from prior vector store:")
            print(f"      \"{text}\"")
            print(f"  => [Intervention Policy] Recommend freezing advanced problem sets and deploying foundational remedial modules for [{skill_name}].")
        else:
            print("  => [Status] Concept Mastery Confirmed.")
            print("  => [Intervention Policy] Recommend advancing the curriculum to cross-disciplinary challenge sets.")
            
    except Exception:
        print("[Error] Knowledge Base unavailable. Ensure build_knowledge_base.py has been executed successfully.")

    print(f"[{'='*50}]")

if __name__ == "__main__":
    # Simulate a high-risk scenario for Student 'Stu_10086' with a 28% success probability
    generate_diagnostic_report(student_id="Stu_10086", predicted_prob=0.28)