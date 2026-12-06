
import gradio as gr
import pandas as pd
import numpy as np
import joblib

# Load trained model and feature names
model = joblib.load("wine_quality_model.pkl")
feature_names = joblib.load("feature_names.pkl")

# Prediction function
def predict_wine_quality(
    fixed_acidity, volatile_acidity, citric_acid,
    residual_sugar, chlorides, free_sulfur_dioxide,
    total_sulfur_dioxide, density, pH, sulphates, alcohol
):
    input_data = pd.DataFrame([[
        fixed_acidity, volatile_acidity, citric_acid,
        residual_sugar, chlorides, free_sulfur_dioxide,
        total_sulfur_dioxide, density, pH, sulphates, alcohol
    ]], columns=feature_names)

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    confidence = np.max(probabilities) * 100

    if prediction <= 4:
        category = "Poor Quality"
    elif prediction == 5:
        category = "Average Quality"
    elif prediction == 6:
        category = "Good Quality"
    else:
        category = "Excellent Quality"

    return (
        f"🍷 Predicted Wine Quality: {prediction}/8\n"
        f"Category: {category}\n"
        f"Model Confidence: {confidence:.2f}%"
    )

# Website design
custom_css = """
.gradio-container {
    background: #f8f3ed;
}
#main-title {
    text-align: center;
    color: #722f37;
}
#subtitle {
    text-align: center;
    color: #765c55;
}
"""

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="rose",
        secondary_hue="orange"
    ),
    css=custom_css
) as demo:

    gr.Markdown(
        "# 🍷 Wine Quality Prediction System",
        elem_id="main-title"
    )

    gr.Markdown(
        "### Smart Wine Analysis Powered by Machine Learning",
        elem_id="subtitle"
    )

    gr.Markdown(
        "Enter the chemical properties of your wine to estimate its quality."
    )

    with gr.Group():
        gr.Markdown("### 🧪 Wine Chemical Properties")

        with gr.Row():
            fixed_acidity = gr.Number(label="Fixed Acidity", value=7.4)
            volatile_acidity = gr.Number(label="Volatile Acidity", value=0.70)
            citric_acid = gr.Number(label="Citric Acid", value=0.00)

        with gr.Row():
            residual_sugar = gr.Number(label="Residual Sugar", value=1.9)
            chlorides = gr.Number(label="Chlorides", value=0.076)
            free_sulfur_dioxide = gr.Number(label="Free Sulfur Dioxide", value=11)

        with gr.Row():
            total_sulfur_dioxide = gr.Number(label="Total Sulfur Dioxide", value=34)
            density = gr.Number(label="Density", value=0.9978)
            pH = gr.Number(label="pH", value=3.51)

        with gr.Row():
            sulphates = gr.Number(label="Sulphates", value=0.56)
            alcohol = gr.Number(label="Alcohol", value=9.4)

    predict_button = gr.Button(
        "🍷 Predict Wine Quality",
        variant="primary"
    )

    result = gr.Textbox(label="Prediction Result", lines=4)

    predict_button.click(
        fn=predict_wine_quality,
        inputs=[
            fixed_acidity, volatile_acidity, citric_acid,
            residual_sugar, chlorides, free_sulfur_dioxide,
            total_sulfur_dioxide, density, pH, sulphates, alcohol
        ],
        outputs=result
    )

    gr.Markdown("---")
    gr.Markdown(
        "Developed using Python, Random Forest Machine Learning and Gradio."
    )
import os

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000))
)

