from lime.lime_text import LimeTextExplainer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re

KB = """BPPV (Benign Paroxysmal Positional Vertigo) is usually treated with 
repositioning maneuvers such as the Epley or Semont maneuver. 
Surgery is rarely required and is reserved for severe, refractory cases."""

llm_good = "BPPV is treated with repositioning maneuvers like the Epley maneuver."
llm_bad = "BPPV always requires surgery to cure it."

X_train = [llm_good, llm_bad]
y_train = [0, 1]  # 0 = factual, 1 = hallucinated

vectorizer = TfidfVectorizer()
classifier = LogisticRegression()
pipeline = make_pipeline(vectorizer, classifier)
pipeline.fit(X_train, y_train)

explainer = LimeTextExplainer(class_names=["Not Hallucination", "Hallucination"])


def generate_dynamic_medical_explanation(explainer, text, pipeline, kb_text):
    """
    Generates a data-driven clinical explanation without hardcoding medical terms.
    Compares statement to knowledge base for contradiction detection.
    """
    pred = pipeline.predict([text])[0]
    proba = pipeline.predict_proba([text])[0]
    class_name = "Hallucination" if pred == 1 else "Not Hallucination"
    confidence = round(proba[pred], 2)

    exp = explainer.explain_instance(text, pipeline.predict_proba, num_features=6)
    feature_weights = exp.as_list()

    tfidf = TfidfVectorizer().fit([kb_text, text])
    vectors = tfidf.transform([kb_text, text])
    similarity = cosine_similarity(vectors[0], vectors[1])[0][0]

    positive_influences = [w for w, score in feature_weights if score > 0]
    negative_influences = [w for w, score in feature_weights if score < 0]

    explanation = f"🩺 **AI Clinical Explanation Report**\n\n"
    explanation += f"**Model Decision:** {class_name} (Confidence: {confidence})\n\n"
    explanation += f"**Analyzed Statement:**\n> {text}\n\n"
    explanation += f"**Reference Knowledge Base:**\n> {kb_text}\n\n"
    explanation += f"**Semantic Alignment Score:** {round(similarity, 2)}\n\n"

    if pred == 1:
        explanation += "### 🧠 Reason for Hallucination Detection\n"
        if similarity < 0.5:
            explanation += (
                "- The model detected **low factual similarity** between the statement and the medical reference.\n"
            )
        explanation += (
            "- The response introduces **concepts or certainty levels** (e.g., words like "
            f"{', '.join(positive_influences) if positive_influences else 'high-certainty terms'}) "
            "that differ from standard descriptions in the knowledge base.\n"
        )
        explanation += (
            "\n🩹 The AI system interprets this as a **potential factual contradiction or overstatement**, "
            "indicating that the medical statement may not align with evidence-based practice.\n"
        )
    else:
        explanation += "### ✅ Reason for Non-Hallucination Classification\n"
        if similarity >= 0.7:
            explanation += (
                "- The statement shows **strong semantic similarity** to verified medical knowledge.\n"
            )
        explanation += (
            "- Key terms such as "
            f"{', '.join(negative_influences) if negative_influences else 'clinically consistent terms'} "
            "align with established medical descriptions.\n"
        )
        explanation += (
            "\n🩺 The AI system interprets this as **factually coherent** with the medical literature.\n"
        )

    return explanation


# --- Example Usage ---
print(generate_dynamic_medical_explanation(explainer, llm_bad, pipeline, KB))
