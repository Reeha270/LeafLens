# LeafLens — Plant Leaf Disease Detection
## 🌐 Live Demo

Try LeafLens here: https://leaflens-wsv7sma8agvnkun9b8ggm6.streamlit.app/
Windows: use Python 3.12 (64-bit). Open this folder in VS Code and run:

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

First analysis downloads the pretrained model and labels from Hugging Face; later runs use the cached files. Internet is required initially. No API key or training needed. TensorFlow installation can be large.

Model: https://huggingface.co/Nefflymicn/PlantVillage-plant-disease-detection (Apache-2.0). Preprocessing and label order follow the publisher's inference.py and class_names.txt. EfficientNet CNN trained on PlantVillage; 38 outputs, 15 supported classes (10 tomato, 3 potato, 2 pepper). All outputs are considered before rejecting unsupported crops. The app does not retrain the model or claim independently measured accuracy. Confidence is the model's probability score, not a guarantee. Care text is general educational guidance. Non-leaf images may still be classified incorrectly.

For viva: RGB image -> resize to model input -> EfficientNet preprocessing -> CNN inference -> highest probability -> class label -> care lookup. The care lookup is not AI. The CNN is pretrained by the credited publisher.

Verification: source syntax checked; actual TensorFlow inference and browser rendering must be tested locally after model download.

## 🙌 Model Acknowledgement

LeafLens uses a pretrained EfficientNet model.

- Model: PlantVillage Plant Disease Detection
- Source: [Hugging Face Model Repository](https://huggingface.co/Nefflymicn/PlantVillage-plant-disease-detection)
- Dataset: PlantVillage
- Model licence: Apache 2.0

The pretrained model was integrated into LeafLens.
The application interface, image-processing workflow
and result presentation were developed for this project.

Predictions are educational and should not replace
professional agricultural diagnosis.

## 🏗️ Project Architecture

```mermaid
flowchart TD
    A[User] --> B[Upload Leaf Image]
    B --> C[Image Preprocessing]
    C --> D[Pretrained EfficientNet CNN]
    D --> E[Image Classification]
    E --> F[Prediction and Confidence Score]
    F --> G[Disease Description]
    F --> H[Prevention and Care Suggestions]
    G --> I[Streamlit Results Interface]
    H --> I
