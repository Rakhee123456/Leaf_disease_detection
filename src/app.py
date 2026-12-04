"""Web app: upload a leaf photo, get the predicted disease.

Usage:
    python src/app.py            # then open http://127.0.0.1:7860
"""
import argparse

import gradio as gr

from model import load_checkpoint, pretty_label
from predict import predict

ADVICE = {
    "healthy": "The leaf looks healthy. Keep monitoring regularly.",
    "Early_blight": "Remove infected leaves, avoid overhead watering, rotate crops, "
                    "and consider a fungicide recommended by your local agriculture office.",
    "Late_blight": "Spreads fast in cool, wet weather. Remove and destroy infected plants, "
                   "do not compost them, and use a recommended fungicide promptly.",
}


def advice_for(label: str) -> str:
    for key, text in ADVICE.items():
        if key.lower() in label.lower():
            return text
    return "Consult a local agriculture expert to confirm and treat this disease."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/leaf_model.pt")
    ap.add_argument("--share", action="store_true", help="create a public link")
    args = ap.parse_args()

    model, class_names, img_size = load_checkpoint(args.model)

    def classify(image):
        if image is None:
            return {}, ""
        results = predict(model, class_names, img_size, image, top=len(class_names))
        top_name, top_p = results[0]
        note = f"### {pretty_label(top_name)} ({top_p * 100:.1f}%)\n\n{advice_for(top_name)}"
        if top_p < 0.6:
            note += "\n\n⚠️ Low confidence – try a clearer, closer photo of a single leaf."
        return {pretty_label(n): p for n, p in results}, note

    demo = gr.Interface(
        fn=classify,
        inputs=gr.Image(type="pil", label="Leaf photo"),
        outputs=[gr.Label(num_top_classes=3, label="Prediction"), gr.Markdown()],
        title="🌿 Leaf Disease Detection",
        description="Upload a photo of a single leaf on a plain background. "
                    f"The model recognises: {', '.join(pretty_label(c) for c in class_names)}.",
        flagging_mode="never",
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
