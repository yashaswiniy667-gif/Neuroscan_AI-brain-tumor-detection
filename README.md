# Neuroscan_AI-brain-tumor-detection
# 🧠 NeuroScan AI – Brain Tumor Detection Using Deep Learning

**NeuroScan AI** is a deep learning-based brain tumor classification system that analyzes MRI images using **MobileNetV2 and Transfer Learning**. It helps classify brain MRI images into four categories and provides prediction confidence and Grad-CAM visualization.

## 🚀 Project Overview

Brain tumor detection through MRI image analysis is an important application of medical image processing and artificial intelligence.

NeuroScan AI uses a trained deep learning model to analyze uploaded brain MRI images and predict their category.

The system is developed using Python, TensorFlow, Keras, and Streamlit.

## 🎯 Objectives

- Develop an AI-based brain MRI classification system.
- Apply MobileNetV2 for feature extraction.
- Classify MRI images into four categories.
- Display prediction confidence and class probabilities.
- Generate Grad-CAM heatmaps for model explainability.
- Provide a simple and user-friendly interface.

## ✨ Features

- **MRI Image Upload:** Upload brain MRI images for analysis.
- **Image Preprocessing:** Resize images to 224 × 224 pixels and prepare them for model prediction.
- **Image Quality Check:** Perform basic checks on image properties such as brightness, contrast, and sharpness.
- **AI-Based Classification:** Predict one of four brain MRI categories.
- **Prediction Confidence:** Display the model's predicted probabilities.
- **Grad-CAM Visualization:** Generate heatmaps showing image regions that influenced the prediction.
- **Interactive Dashboard:** Use the Streamlit interface to interact with the system.

## 🧬 Classification Categories

The model classifies MRI images into four categories:

1. Glioma
2. Meningioma
3. No Tumor
4. Pituitary

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow | Deep learning framework |
| Keras | Neural network development |
| MobileNetV2 | Feature extraction and classification |
| Streamlit | Web application interface |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Matplotlib | Visualization |
| PIL | Image processing |
| ChromaDB | Vector database component |

## 🧠 AI Model Architecture

NeuroScan AI uses **MobileNetV2 with Transfer Learning**.

### Model Workflow

```text
Input Brain MRI Image
        |
        v
Image Preprocessing
(224 × 224 RGB)
        |
        v
MobileNetV2
(Feature Extraction)
        |
        v
Global Average Pooling
        |
        v
Dropout (0.30)
        |
        v
Dense Layer
        |
        v
Softmax Activation
        |
        v
Four-Class Prediction
        |
        v
Prediction Result
        |
        v
Grad-CAM Visualization
```

### Algorithms and Techniques

- Convolutional Neural Network (CNN)
- Transfer Learning
- MobileNetV2
- Global Average Pooling
- Dropout Regularization
- Softmax Classification
- Grad-CAM Explainability

## 📂 Project Structure

```text
NeuroScan_AI/
│
├── app.py
├── train_model.py
├── vector_database.py
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── Training/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   │
│   └── Testing/
│       ├── glioma/
│       ├── meningioma/
│       ├── notumor/
│       └── pituitary/
│
├── neuroscan_ai_model.keras
├── class_names.json
│
├── uploads/
│
└── chroma_db/
```

*Note: The model file, dataset, uploads folder, and ChromaDB directory may be created or populated during setup and execution. Adjust the structure to match the files in your repository.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/NeuroScan_AI.git
```

### 2. Navigate to the Project Folder

```bash
cd NeuroScan_AI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Prepare the Dataset

Organize the brain MRI dataset into the following folders:

- `dataset/Training`
- `dataset/Testing`

Each folder should contain the four classification categories.

### 7. Train the Model

```bash
python train_model.py
```

Run this step if you need to train or regenerate the model. Use the model filename and configuration expected by your application.

### 8. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## 📊 Model Performance

The recorded evaluation on the test dataset:

| Metric | Result |
|---|---:|
| Test Accuracy | 82.76% |
| Test Images | 1,311 |
| Macro Precision | 83.29% |
| Macro Recall | 81.95% |
| Macro F1-Score | 81.52% |

*Performance values are based on the recorded evaluation of this project. Results may vary with model versions, datasets, and training settings.*

## 🔄 System Workflow

1. User opens the NeuroScan AI application.
2. User uploads a brain MRI image.
3. The system performs basic image validation.
4. The image is preprocessed.
5. MobileNetV2 extracts important image features.
6. The classification layer predicts the MRI category.
7. The system calculates class probabilities.
8. Grad-CAM generates a visualization.
9. The application displays the prediction and visualization.

## 🔮 Future Enhancements

- Improved model accuracy and class-wise performance.
- Larger and more diverse MRI datasets.
- Enhanced MRI image validation.
- User authentication and prediction history.
- Downloadable prediction reports.
- Improved explainability and visualization.

## ⚠️ Disclaimer

NeuroScan AI is an academic project developed for educational and research purposes.

It is an AI-based MRI image classification prototype and is not intended to replace professional medical diagnosis. Predictions and Grad-CAM heatmaps should not be used as the sole basis for medical decisions. Always consult qualified healthcare professionals.

## 👩‍💻 Developed By

**NeuroScan AI – Brain Tumor Detection Using Deep Learning**

Department of Computer Science and Engineering  
GM University, Davangere, Karnataka

---

⭐ If you find this project interesting, consider giving this repository a star!

**Made with ❤️ using Python, TensorFlow and Streamlit.**
