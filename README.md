# MNIST Handwritten Digit Classification using CNN
This project implements a Convolutional Neural Network (CNN) using TensorFlow
to classify handwritten digits from the MNIST dataset. The model achieves
over 99% accuracy on the test dataset.

## 🔑 Key Features

- CNN model built using TensorFlow and Keras
- Trained on MNIST handwritten digit dataset
- Achieved 99%+ test accuracy
- Model evaluation using confusion matrix and classification report
- Clean and well-documented code structure

## 🛠 Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- scikit-learn

## 📁 Project Structure

MNIST-CNN/
│── mnist_cnn.py        # Main CNN training & evaluation script
│── README.md           # Project documentation
│── requirements.txt    # Python dependencies
│── .gitignore          # Ignored files (venv, cache, etc.)
│── venv/               # Virtual environment (not pushed to GitHub)

## ▶️ How to Run

### Step 2: Create & activate virtual environment
python -m venv venv
venv\Scripts\activate

### Step 3: Install dependencies
pip install -r requirements.txt

### Step 4: Run the model
python mnist_cnn.py

## 📊 Dataset

The MNIST dataset contains 70,000 grayscale images of handwritten digits (0–9),
each of size 28×28 pixels. The dataset is automatically downloaded using
TensorFlow/Keras.

## 📈 Results & Evaluation

- Training Accuracy: ~99.5%
- Validation Accuracy: ~99.1%
- Test Accuracy: ~99.3%

The model performs extremely well on unseen test data and shows minimal
misclassification across all digit classes.

Evaluation techniques used:
- Confusion Matrix
- Classification Report (Precision, Recall, F1-score)

## 👤 Author

Himanshu Kumar Roy  


