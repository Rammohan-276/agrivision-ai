# 🌿 AgriVision AI

**Intelligent crop disease detection and expert advisory system** — upload a photo of a crop leaf and get the likely disease, severity, what to do now, how to prevent it, and example treatment products, in **English and Hindi**.

B.Tech Major Project · Computer Science Engineering (Data Science) · G. L. Bajaj Institute of Technology & Management, Greater Noida

🔗 **Live demo:** `PASTE-YOUR-RENDER-LINK-HERE`
> Hosted on a free plan: if nobody has used it for ~15 minutes it goes to sleep, so the first load can take 30-60 seconds.

---

## What it does

1. **Detect:** a CNN classifies the uploaded leaf image into one of 38 crop-disease classes (14 crops).
2. **Advise:** shows severity, symptoms, immediate actions and prevention tips for the detected disease.
3. **Treat:** suggests example treatment products with a search link and a note on where to find the dose (always follow the product label).
4. **Multilingual:** the whole interface and advice can be switched between **English** and **हिन्दी** for farmers who are more comfortable in Hindi.

If the model's confidence is below 60%, the app asks the user to upload a clearer photo.

## Screenshots

> Add your screenshots here (upload them to the repo and link them), e.g.
>
> `![Home](screenshots/home.png)` · `![Result](screenshots/result.png)` · `![Hindi result](screenshots/result_hindi.png)`

## How it works

```
Leaf photo → resize to 224×224 → MobileNetV2 (TFLite) → disease class + confidence
          → diseases.json lookup → advice, severity, products (English + Hindi)
```

| Part | Technology |
|---|---|
| Model | MobileNetV2 with transfer learning (TensorFlow / Keras), exported to TensorFlow Lite |
| Training | Google Colab (GPU) |
| Backend | Python, Flask, Gunicorn, LiteRT (TFLite) runtime, Pillow, NumPy |
| Frontend | HTML, CSS, JavaScript (single page, no framework) |
| Hosting | Render (free plan), code on GitHub |

## Model and results

- **Dataset:** PlantVillage (about 54,000 leaf images, 38 classes) — Hughes & Salathé, 2015.
- **Split:** 80% training / 20% validation.
- **Approach:** pretrained MobileNetV2 (ImageNet) frozen as a feature extractor + new classification head; data augmentation (flip, rotation, brightness); 5 epochs.
- **Validation accuracy: 95.4%** (training accuracy 94.7%).
- The TFLite version gives the same predictions as the Keras model (max output difference about 1e-7) and is about 9 MB, so it runs on a 512 MB free server.

## Project structure

```
agrivision-ai/
├── app.py              # Flask backend (loads TFLite model, /predict endpoint)
├── diseases.json       # Advice database: 38 classes, English + Hindi
├── requirements.txt
├── model/
│   ├── agrivision.tflite
│   └── class_names.json
└── templates/
    └── index.html      # Web interface with English / Hindi toggle
```

## Run it locally

```bash
git clone https://github.com/YOUR-USERNAME/agrivision-ai.git
cd agrivision-ai
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in your browser.

## Limitations (please read)

- **Dataset bias:** PlantVillage photos are taken in controlled conditions (simple background). Accuracy and confidence are lower on real field photos with clutter, shadows or poor focus.
- **Only 38 classes:** the model cannot say "I don't know" for problems it was never trained on (for example drought stress, nutrient deficiency or non-leaf images). It will still return its closest guess, usually with low confidence.
- **Similar-looking diseases** may need confirmation from an agriculture expert.
- **Advice and products are illustrative.** Advice is a general draft and should be reviewed against ICAR / state agriculture university guidance. Pesticide names are examples, not a prescription. Doses are not hard-coded: always follow the product label and consult a local agriculture officer (KVK).
- The Hindi text is a first translation and should be reviewed by a Hindi-speaking agriculture expert.

## Future work

- Field-photo dataset and fine-tuning for real-world conditions
- More crops and diseases (including Indian crops such as wheat and rice), an "unknown / not a leaf" class
- Mobile app (React Native) and offline mode
- Weather and soil data integration, community forum
- Verified product listings with supplier partnerships

## Author

Built by **Rammohan Chauhan** (model training, backend, frontend, Hindi support and deployment).

Project guide: Mr. Md. Ishfaque

## Disclaimer

AgriVision AI is an academic project. Its output is an AI prediction and can be wrong. It is not a substitute for advice from a qualified agriculture expert.
